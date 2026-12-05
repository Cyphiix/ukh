"""
ai_planner.py - multimodal AI calls (attack plans, reading menus/numbers) and
an offline heuristic planner used when the AI is disabled or fails.

Provider: Google Gemini through the `google-genai` SDK, or plain REST via
`requests` when the SDK isn't installed. The API key comes from the env var
named in cfg.ai.api_key_env (GEMINI_API_KEY by default).

Every AI answer is parsed into dataclasses and validated (unknown units
dropped, counts clamped to what is actually available, coordinates clamped),
so a bad answer can never make the bot tap somewhere absurd.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

import armies
from config import AIConfig
from geometry import EDGES, MapGeometry

log = logging.getLogger("ai")

EDGE_NAMES = list(EDGES)
STORAGE_TYPES = ("gold", "elixir", "dark_elixir")


# --------------------------------------------------------------------------- #
# Plan data model
# --------------------------------------------------------------------------- #
@dataclass
class DeployStep:
    unit: str                    # normalised unit key
    kind: str                    # troop / spell / siege / hero
    count: int
    edge: str | None             # one of EDGES, or None for targeted drops (spells)
    edge_position: float = 0.5   # 0..1 left->right along the edge
    spread: float = 0.4          # fraction of the edge covered
    target: tuple[float, float] | None = None   # normalised screen point (spells)
    delay_after_s: float = 1.0
    note: str = ""


@dataclass
class AttackPlan:
    steps: list[DeployStep]
    main_edge: str
    summary: str = ""
    target_storages: list[tuple[str, float, float]] = field(default_factory=list)
    hero_ability_delay_s: float = 9.0
    expected_stars: int | None = None
    bar_slots: list[tuple[str, int, float, float]] = field(default_factory=list)
    source: str = "ai"


@dataclass
class MenuRow:
    name: str
    cost: int
    resource: str                # gold / elixir / dark / gems / other
    y: float                     # normalised screen y of the row centre
    x: float                     # normalised screen x of the row centre


# --------------------------------------------------------------------------- #
# Schemas & prompts
# --------------------------------------------------------------------------- #
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "main_edge": {"type": "string", "enum": EDGE_NAMES},
        "target_storages": {"type": "array", "items": {
            "type": "object",
            "properties": {"type": {"type": "string", "enum": list(STORAGE_TYPES)},
                           "x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["type", "x", "y"]}},
        "steps": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "unit": {"type": "string"},
                "count": {"type": "integer"},
                "edge": {"type": "string", "enum": EDGE_NAMES + ["none"]},
                "edge_position": {"type": "number"},
                "spread": {"type": "number"},
                "target_x": {"type": "number"},
                "target_y": {"type": "number"},
                "delay_after_s": {"type": "number"},
                "note": {"type": "string"}},
            "required": ["unit", "count", "edge"]}},
        "hero_ability_delay_s": {"type": "number"},
        "expected_stars": {"type": "integer"},
        "bar_slots": {"type": "array", "items": {
            "type": "object",
            "properties": {"unit": {"type": "string"}, "count": {"type": "integer"},
                           "x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["unit", "x", "y"]}},
    },
    "required": ["summary", "main_edge", "steps"],
}

PLAN_PROMPT = """You are an expert Clash of Clans attacker planning a LOOT-FARMING attack.

The image is a screenshot of the enemy village during scouting (Town Hall {th} attacker).
The playable area is the diamond outlined in cyan. Its four edges are named
top_left (TL), top_right (TR), bottom_left (BL) and bottom_right (BR). Along every
edge, `edge_position` runs from 0.0 at the end nearer the LEFT of the screen to 1.0
at the end nearer the RIGHT; tick marks are drawn at 0, 0.25, 0.5, 0.75 and 1.
The bottom of the screen shows my troop/spell/hero bar.

My available army (unit key: count):
{army}

GOALS, in order:
1. Take as much loot as possible: prioritise Gold Storages, Elixir Storages and the
   Dark Elixir Storage (and collectors/drills next to them).
2. Go for 3 stars only when it doesn't sacrifice loot.

Return JSON only, following the schema:
- target_storages: every storage you can see, with x,y = its centre on a 0-1000 scale
  of the image width/height.
- main_edge: the edge closest to the richest storage cluster.
- steps: ordered deployment. For troops/heroes/siege use `edge` + `edge_position`
  + `spread` (0..1 fraction of the edge length to spread the units over). Typical
  order: tanks -> wall breakers -> heroes -> damage dealers -> goblins/cleanup.
  Use funnelling troops on the flanks (small counts at edge_position offsets) if useful.
  For spells use edge "none" and give target_x/target_y (0-1000 scale) on the storages
  or defenses the main army will reach. Put spells AFTER the troops they support.
  `delay_after_s` = pause after this step (seconds). Use only unit keys from my army;
  never exceed the listed counts.
- hero_ability_delay_s: seconds after hero deployment to trigger their abilities.
- bar_slots: for each unit you can see in the bottom bar: unit key, remaining count,
  and the centre x,y of its icon (0-1000 scale).
"""

MENU_SCHEMA = {
    "type": "object",
    "properties": {"rows": {"type": "array", "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "cost": {"type": "integer"},
                       "resource": {"type": "string", "enum": ["gold", "elixir", "dark_elixir", "gems", "other"]},
                       "in_progress": {"type": "boolean"},
                       "x": {"type": "number"}, "y": {"type": "number"}},
        "required": ["name", "cost", "resource", "x", "y"]}}},
    "required": ["rows"],
}

MENU_PROMPT = """This image is the Clash of Clans builder menu (the list of suggested upgrades).
List every row that offers an upgrade. For each row return:
- name: the building/hero/wall name exactly as written,
- cost: the upgrade cost as an integer (no separators),
- resource: gold, elixir, dark_elixir, gems (if the price shows a green gem) or other,
- in_progress: true if the row is an upgrade that is already running (shows a timer, no price),
- x, y: the centre of the row on a 0-1000 scale of this image's width/height.
Return JSON only."""


# --------------------------------------------------------------------------- #
# AI client
# --------------------------------------------------------------------------- #
class AIError(Exception):
    pass


def _encode_image(img: np.ndarray, max_width: int = 1600) -> bytes:
    h, w = img.shape[:2]
    if w > max_width:
        img = cv2.resize(img, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise AIError("could not encode image")
    return buf.tobytes()


def extract_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


class AIClient:
    def __init__(self, cfg: AIConfig):
        self.cfg = cfg
        self._sdk_client = None
        if cfg.provider != "gemini":
            raise AIError(f"unsupported AI provider '{cfg.provider}' (only 'gemini' is built in)")

    @property
    def available(self) -> bool:
        return bool(self.cfg.api_key)

    def _sdk(self):
        if self._sdk_client is None:
            from google import genai  # type: ignore
            from google.genai import types  # type: ignore
            self._sdk_client = genai.Client(
                api_key=self.cfg.api_key,
                http_options=types.HttpOptions(timeout=int(self.cfg.timeout_s * 1000)))
        return self._sdk_client

    def generate_json(self, img: np.ndarray, prompt: str, schema: dict) -> dict:
        if not self.available:
            raise AIError(f"no API key: set the {self.cfg.api_key_env} environment variable")
        data = _encode_image(img)
        last: Exception | None = None
        for attempt in range(1, self.cfg.max_retries + 2):
            try:
                text = self._call_sdk(data, prompt, schema)
                return extract_json(text)
            except ImportError:
                try:
                    return extract_json(self._call_rest(data, prompt, schema))
                except Exception as e:  # noqa: BLE001
                    last = e
            except Exception as e:  # noqa: BLE001 - network/API/JSON errors are all retryable
                last = e
            log.warning("AI call failed (attempt %d): %s", attempt, last)
            time.sleep(1.5 * attempt)
        raise AIError(f"AI call failed: {last}")

    def _call_sdk(self, data: bytes, prompt: str, schema: dict) -> str:
        from google.genai import types  # type: ignore  (ImportError -> REST fallback)
        client = self._sdk()
        resp = client.models.generate_content(
            model=self.cfg.model,
            contents=[types.Part.from_bytes(data=data, mime_type="image/jpeg"), prompt],
            config=types.GenerateContentConfig(
                temperature=self.cfg.temperature,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        if not resp.text:
            raise AIError("empty AI response")
        return resp.text

    def _call_rest(self, data: bytes, prompt: str, schema: dict) -> str:
        import requests
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.cfg.model}:generateContent"
        body = {
            "contents": [{"parts": [
                {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(data).decode()}},
                {"text": prompt + "\n\nJSON schema:\n" + json.dumps(schema)},
            ]}],
            "generationConfig": {"temperature": self.cfg.temperature, "responseMimeType": "application/json"},
        }
        r = requests.post(url, json=body, timeout=self.cfg.timeout_s,
                          headers={"x-goog-api-key": self.cfg.api_key or ""})
        if r.status_code != 200:
            raise AIError(f"HTTP {r.status_code}: {r.text[:300]}")
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)


# --------------------------------------------------------------------------- #
# Plan parsing / validation
# --------------------------------------------------------------------------- #
def _clamp(v, lo, hi, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    if v != v:  # NaN
        return default
    return min(hi, max(lo, v))


def parse_plan(data: dict, available: dict[str, int], hero_delay_default: float = 9.0) -> AttackPlan:
    """Turn raw AI JSON into a validated AttackPlan.

    * unit names are normalised; units not in `available` are dropped,
    * cumulative counts never exceed what is available,
    * coordinates are converted from the 0-1000 scale to 0-1 and clamped.
    """
    remaining = dict(available)
    main_edge = data.get("main_edge") if data.get("main_edge") in EDGES else "bottom_right"
    steps: list[DeployStep] = []
    for raw in data.get("steps", []) or []:
        if not isinstance(raw, dict):
            continue
        unit = armies.normalise_unit(str(raw.get("unit", "")))
        if remaining.get(unit, 0) <= 0:
            log.debug("plan step for unavailable unit '%s' dropped", raw.get("unit"))
            continue
        kind = armies.unit_kind(unit)
        try:
            count = int(raw.get("count", 1))
        except (TypeError, ValueError):
            count = 1
        count = max(1, min(count, remaining[unit]))
        remaining[unit] -= count
        edge = raw.get("edge")
        edge = edge if edge in EDGES else None
        tx, ty = raw.get("target_x"), raw.get("target_y")
        target = None
        if _clamp(tx, -1, 1000, -1) >= 0 and _clamp(ty, -1, 1000, -1) >= 0:
            target = (_clamp(tx, 0, 1000, 500) / 1000, _clamp(ty, 0, 1000, 500) / 1000)
        if kind == "spell" and target is None and edge is None:
            edge = main_edge
        if kind != "spell" and edge is None:
            edge = main_edge          # troops must be dropped on an edge
        steps.append(DeployStep(
            unit=unit, kind=kind, count=count, edge=edge if kind != "spell" or target is None else None,
            edge_position=_clamp(raw.get("edge_position"), 0, 1, 0.5),
            spread=_clamp(raw.get("spread"), 0, 1, 0.4),
            target=target,
            delay_after_s=_clamp(raw.get("delay_after_s"), 0, 15, 1.0),
            note=str(raw.get("note", ""))[:200],
        ))
    storages = []
    for s in data.get("target_storages", []) or []:
        if isinstance(s, dict) and s.get("type") in STORAGE_TYPES:
            storages.append((s["type"], _clamp(s.get("x"), 0, 1000, 500) / 1000,
                             _clamp(s.get("y"), 0, 1000, 500) / 1000))
    slots = []
    for s in data.get("bar_slots", []) or []:
        if isinstance(s, dict) and s.get("unit"):
            try:
                cnt = int(s.get("count", -1))
            except (TypeError, ValueError):
                cnt = -1
            slots.append((armies.normalise_unit(str(s["unit"])), cnt,
                          _clamp(s.get("x"), 0, 1000, 500) / 1000, _clamp(s.get("y"), 0, 1000, 500) / 1000))
    stars = data.get("expected_stars")
    return AttackPlan(
        steps=steps, main_edge=main_edge, summary=str(data.get("summary", ""))[:500],
        target_storages=storages,
        hero_ability_delay_s=_clamp(data.get("hero_ability_delay_s"), 1, 60, hero_delay_default),
        expected_stars=int(stars) if isinstance(stars, (int, float)) else None,
        bar_slots=slots, source="ai")


# --------------------------------------------------------------------------- #
# Heuristic planner (no AI)
# --------------------------------------------------------------------------- #
TANKS = ("golem", "ice_golem", "pekka", "giant", "super_giant", "electro_dragon", "dragon",
         "lava_hound", "ice_hound", "yeti", "electro_titan", "root_rider", "dragon_rider",
         "baby_dragon", "balloon", "rocket_balloon", "super_dragon")
BREAKERS = ("wall_breaker", "super_wall_breaker")
CLEANUP = ("goblin", "sneaky_goblin", "barbarian", "archer", "minion", "super_barbarian",
           "super_archer", "super_minion")
SPREAD = {"tank": 0.3, "breaker": 0.12, "dps": 0.45, "cleanup": 0.8, "hero": 0.1, "siege": 0.05}


def heuristic_plan(available: dict[str, int], geometry: MapGeometry,
                   storages: list[tuple[str, float, float]] | None = None,
                   hero_delay: float = 9.0) -> AttackPlan:
    """Simple, robust one-sided attack aimed at the storage cluster (if known)."""
    storages = storages or []
    if storages:
        cx = sum(s[1] for s in storages) / len(storages)
        cy = sum(s[2] for s in storages) / len(storages)
        edge, pos = geometry.nearest_edge((cx, cy))
        spell_target = (cx, cy)
    else:
        edge, pos = "bottom_right", 0.5
        spell_target = geometry.inward_point(edge, pos, 0.35)
    pos = min(0.8, max(0.2, pos))

    def group(u: str) -> str:
        k = armies.unit_kind(u)
        if k in ("hero", "siege", "spell"):
            return k
        if u in TANKS:
            return "tank"
        if u in BREAKERS:
            return "breaker"
        if u in CLEANUP:
            return "cleanup"
        return "dps"

    order = ["tank", "siege", "breaker", "hero", "dps", "spell", "cleanup"]
    steps: list[DeployStep] = []
    for g in order:
        for unit, cnt in available.items():
            if cnt <= 0 or group(unit) != g:
                continue
            if g == "spell":
                # split spells: rage/heal/haste/freeze on the target, others too
                steps.append(DeployStep(unit, "spell", cnt, None, target=spell_target,
                                        delay_after_s=0.8, note="heuristic spell drop"))
                continue
            steps.append(DeployStep(unit, armies.unit_kind(unit), cnt, edge, pos,
                                    SPREAD.get(g, 0.4),
                                    delay_after_s={"tank": 3.0, "breaker": 1.5, "hero": 1.0,
                                                   "siege": 1.0}.get(g, 1.0),
                                    note=f"heuristic {g}"))
    return AttackPlan(steps=steps, main_edge=edge, summary="heuristic one-side attack",
                      target_storages=storages, hero_ability_delay_s=hero_delay, source="heuristic")


# --------------------------------------------------------------------------- #
# High level planner
# --------------------------------------------------------------------------- #
class AIPlanner:
    def __init__(self, cfg: AIConfig, client: AIClient | None = None):
        self.cfg = cfg
        self.client = client or AIClient(cfg)

    @property
    def available(self) -> bool:
        return self.client.available

    def plan_attack(self, img: np.ndarray, available: dict[str, int], town_hall: int,
                    geometry: MapGeometry, annotate: bool = True, hero_delay: float = 9.0) -> AttackPlan:
        army = "\n".join(f"- {u} ({armies.unit_kind(u)}): {n}" for u, n in available.items() if n > 0)
        prompt = PLAN_PROMPT.format(th=town_hall, army=army or "- (unknown)")
        image = geometry.draw(img) if annotate else img
        data = self.client.generate_json(image, prompt, PLAN_SCHEMA)
        plan = parse_plan(data, available, hero_delay)
        if not plan.steps:
            raise AIError("AI plan contained no usable steps")
        return plan

    def read_builder_menu(self, menu_img: np.ndarray, offset: tuple[float, float, float, float]) -> list[MenuRow]:
        """Rows of the builder menu. `offset` is the normalised region the crop came from."""
        data = self.client.generate_json(menu_img, MENU_PROMPT, MENU_SCHEMA)
        x1, y1, x2, y2 = offset
        rows = []
        for r in data.get("rows", []):
            if not isinstance(r, dict) or r.get("in_progress"):
                continue
            res = {"dark_elixir": "dark"}.get(r.get("resource"), r.get("resource", "other"))
            try:
                cost = int(r.get("cost", 0))
            except (TypeError, ValueError):
                continue
            nx = x1 + (x2 - x1) * _clamp(r.get("x"), 0, 1000, 500) / 1000
            ny = y1 + (y2 - y1) * _clamp(r.get("y"), 0, 1000, 500) / 1000
            rows.append(MenuRow(str(r.get("name", "?")), cost, res, ny, nx))
        return rows

    def read_numbers(self, img: np.ndarray, fields: dict[str, str]) -> dict[str, int | None]:
        """Ask the AI to read named integers from an image. Unreadable -> None."""
        schema = {"type": "object", "properties": {k: {"type": "integer"} for k in fields},
                  "required": list(fields)}
        desc = "\n".join(f"- {k}: {v}" for k, v in fields.items())
        prompt = ("Read the following numbers from this Clash of Clans screenshot. "
                  "Return integers without separators; use -1 if a number is not visible.\n" + desc)
        data = self.client.generate_json(img, prompt, schema)
        out: dict[str, int | None] = {}
        for k in fields:
            try:
                v = int(data.get(k, -1))
            except (TypeError, ValueError):
                v = -1
            out[k] = v if v >= 0 else None
        return out
