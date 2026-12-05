"""
vision.py - template matching and screen-state detection.

All positions that come from config/calibration are *normalised* (0..1 of the
screen), so the same calibration keeps working if BlueStacks' window is resized
to a resolution with the same aspect ratio. Templates remember the resolution
they were captured at and are rescaled automatically.

Template files live in templates/ as <name>.png. Extra variants of the same
template can be added as <name>__2.png, <name>__3.png ... (any variant matching
counts as a match). templates/manifest.json stores per-template metadata
(capture resolution, threshold, search region).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("vision")

Region = tuple[float, float, float, float]   # normalised x1, y1, x2, y2


# --------------------------------------------------------------------------- #
# Basic types
# --------------------------------------------------------------------------- #
@dataclass
class Match:
    name: str
    x: int          # top-left, screen pixels
    y: int
    w: int
    h: int
    score: float

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.w // 2, self.y + self.h // 2

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.w, self.y + self.h


class Screen:
    """A screenshot plus coordinate helpers."""

    def __init__(self, img: np.ndarray):
        if img is None or img.ndim != 3:
            raise ValueError("Screen needs a BGR image")
        self.img = img
        self.h, self.w = img.shape[:2]

    def px(self, nx: float, ny: float) -> tuple[int, int]:
        return int(round(nx * self.w)), int(round(ny * self.h))

    def norm(self, x: float, y: float) -> tuple[float, float]:
        return x / self.w, y / self.h

    def region_px(self, region: Region | None) -> tuple[int, int, int, int]:
        if region is None:
            return 0, 0, self.w, self.h
        x1, y1, x2, y2 = region
        X1 = max(0, min(self.w - 1, int(x1 * self.w)))
        Y1 = max(0, min(self.h - 1, int(y1 * self.h)))
        X2 = max(X1 + 1, min(self.w, int(round(x2 * self.w))))
        Y2 = max(Y1 + 1, min(self.h, int(round(y2 * self.h))))
        return X1, Y1, X2, Y2

    def crop(self, region: Region | None) -> tuple[np.ndarray, tuple[int, int]]:
        x1, y1, x2, y2 = self.region_px(region)
        return self.img[y1:y2, x1:x2], (x1, y1)

    def crop_px(self, box: tuple[int, int, int, int]) -> np.ndarray:
        x1, y1, x2, y2 = box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.w, x2), min(self.h, y2)
        return self.img[y1:y2, x1:x2]


def region_around(screen: Screen, box: tuple[int, int, int, int], pad: float = 0.02) -> Region:
    """Normalised region around a pixel box, padded by `pad` of the screen size."""
    x1, y1, x2, y2 = box
    return (max(0.0, x1 / screen.w - pad), max(0.0, y1 / screen.h - pad),
            min(1.0, x2 / screen.w + pad), min(1.0, y2 / screen.h + pad))


def point_in_region(screen: Screen, x: int, y: int, region: Region) -> bool:
    x1, y1, x2, y2 = screen.region_px(region)
    return x1 <= x < x2 and y1 <= y < y2


# --------------------------------------------------------------------------- #
# Template library
# --------------------------------------------------------------------------- #
class TemplateLibrary:
    MANIFEST = "manifest.json"

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple[str, int], list[np.ndarray]] = {}
        self.manifest: dict = {}
        mf = self.dir / self.MANIFEST
        if mf.exists():
            try:
                self.manifest = json.loads(mf.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                log.warning("templates/manifest.json is corrupt - ignoring it")

    def files(self, name: str) -> list[Path]:
        main = self.dir / f"{name}.png"
        out = [main] if main.exists() else []
        out += sorted(self.dir.glob(f"{name}__*.png"))
        return out

    def has(self, name: str) -> bool:
        return bool(self.files(name))

    def names(self) -> list[str]:
        return sorted({p.stem.split("__")[0] for p in self.dir.glob("*.png")})

    def meta(self, name: str) -> dict:
        return self.manifest.get(name, {})

    def images(self, name: str, screen_w: int) -> list[np.ndarray]:
        """All variants of a template, rescaled for a screen of width screen_w."""
        key = (name, screen_w)
        if key in self._cache:
            return self._cache[key]
        cap_w = self.meta(name).get("capture_width") or screen_w
        scale = screen_w / cap_w
        imgs = []
        for f in self.files(name):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is None:
                log.warning("could not read template %s", f)
                continue
            if abs(scale - 1.0) > 0.02:
                img = cv2.resize(img, None, fx=scale, fy=scale,
                                 interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            imgs.append(img)
        self._cache[key] = imgs
        return imgs

    def save(self, name: str, img: np.ndarray, screen_w: int, screen_h: int,
             found_region: Region | None = None, threshold: float | None = None,
             variant: bool = False) -> Path:
        if variant and self.has(name):
            n = 2
            while (self.dir / f"{name}__{n}.png").exists():
                n += 1
            path = self.dir / f"{name}__{n}.png"
        else:
            path = self.dir / f"{name}.png"
        cv2.imwrite(str(path), img)
        entry = self.manifest.setdefault(name, {})
        entry["capture_width"] = screen_w
        entry["capture_height"] = screen_h
        if found_region is not None:
            entry["capture_box"] = [round(v, 4) for v in found_region]
        if threshold is not None:
            entry["threshold"] = threshold
        (self.dir / self.MANIFEST).write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        self._cache = {k: v for k, v in self._cache.items() if k[0] != name}
        return path

    def set_meta(self, name: str, **kw) -> None:
        self.manifest.setdefault(name, {}).update(kw)
        (self.dir / self.MANIFEST).write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
def match_scores(haystack: np.ndarray, needle: np.ndarray) -> np.ndarray | None:
    """TM_CCOEFF_NORMED score map, or None if the needle doesn't fit."""
    if haystack.shape[0] < needle.shape[0] or haystack.shape[1] < needle.shape[1]:
        return None
    res = cv2.matchTemplate(haystack, needle, cv2.TM_CCOEFF_NORMED)
    return np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)


def non_max_suppression(matches: list[Match], overlap: float = 0.3) -> list[Match]:
    kept: list[Match] = []
    for m in sorted(matches, key=lambda m: -m.score):
        ok = True
        for k in kept:
            ix = max(0, min(m.box[2], k.box[2]) - max(m.x, k.x))
            iy = max(0, min(m.box[3], k.box[3]) - max(m.y, k.y))
            inter = ix * iy
            if inter > overlap * min(m.w * m.h, k.w * k.h):
                ok = False
                break
        if ok:
            kept.append(m)
    return kept


class GameState(str, Enum):
    HOME = "home"
    ATTACK_MENU = "attack_menu"
    SCOUTING = "scouting"            # enemy base shown, Next button visible
    BATTLE = "battle"
    RESULTS = "results"
    CONNECTION_LOST = "connection_lost"
    ANYONE_THERE = "anyone_there"
    ANOTHER_DEVICE = "another_device"
    MAINTENANCE = "maintenance"
    WINDOW_OPEN = "window_open"      # some popup with a close X
    UNKNOWN = "unknown"


class Vision:
    DEFAULT_THRESHOLD = 0.80

    def __init__(self, templates: TemplateLibrary, calibration: dict):
        self.templates = templates
        self.calib = calibration

    # -- calibration lookups --------------------------------------------------
    def region(self, name: str) -> Region:
        try:
            return tuple(self.calib["regions"][name])  # type: ignore[return-value]
        except KeyError:
            raise KeyError(f"region '{name}' missing from calibration.json") from None

    def font(self, name: str) -> dict:
        return self.calib.get("fonts", {}).get(name, {"v_min": 185, "s_max": 110})

    # -- template matching ----------------------------------------------------
    def _threshold(self, name: str, threshold: float | None) -> float:
        if threshold is not None:
            return threshold
        return float(self.templates.meta(name).get("threshold", self.DEFAULT_THRESHOLD))

    def _default_region(self, name: str, region: Region | None) -> Region | None:
        if region is not None:
            return region
        r = self.templates.meta(name).get("search_region")
        return tuple(r) if r else None  # type: ignore[return-value]

    def best(self, screen: Screen, name: str, region: Region | None = None) -> Match | None:
        """Best match regardless of threshold (useful for diagnostics)."""
        region = self._default_region(name, region)
        hay, (ox, oy) = screen.crop(region)
        best: Match | None = None
        for tpl in self.templates.images(name, screen.w):
            res = match_scores(hay, tpl)
            if res is None:
                continue
            _, score, _, loc = cv2.minMaxLoc(res)
            if best is None or score > best.score:
                best = Match(name, loc[0] + ox, loc[1] + oy, tpl.shape[1], tpl.shape[0], float(score))
        return best

    def find(self, screen: Screen, name: str, region: Region | None = None,
             threshold: float | None = None) -> Match | None:
        if not self.templates.has(name):
            return None
        m = self.best(screen, name, region)
        if m is not None and m.score >= self._threshold(name, threshold):
            return m
        return None

    def find_any(self, screen: Screen, names: list[str], region: Region | None = None) -> Match | None:
        for n in names:
            m = self.find(screen, n, region)
            if m:
                return m
        return None

    def find_all(self, screen: Screen, name: str, region: Region | None = None,
                 threshold: float | None = None, max_results: int = 30) -> list[Match]:
        if not self.templates.has(name):
            return []
        region = self._default_region(name, region)
        thr = self._threshold(name, threshold)
        hay, (ox, oy) = screen.crop(region)
        found: list[Match] = []
        for tpl in self.templates.images(name, screen.w):
            res = match_scores(hay, tpl)
            if res is None:
                continue
            ys, xs = np.where(res >= thr)
            order = np.argsort(-res[ys, xs])[: max_results * 20]
            for i in order:
                found.append(Match(name, int(xs[i]) + ox, int(ys[i]) + oy,
                                   tpl.shape[1], tpl.shape[0], float(res[ys[i], xs[i]])))
        return non_max_suppression(found)[:max_results]

    # -- state detection ------------------------------------------------------
    # Checked in order; first hit wins. Error screens first: they overlay everything.
    STATE_TEMPLATES: list[tuple[GameState, list[str]]] = [
        (GameState.MAINTENANCE, ["maintenance"]),
        (GameState.ANOTHER_DEVICE, ["another_device"]),
        (GameState.ANYONE_THERE, ["anyone_there"]),
        (GameState.CONNECTION_LOST, ["connection_lost", "try_again", "reload_button"]),
        (GameState.RESULTS, ["return_home"]),
        (GameState.SCOUTING, ["next_button"]),
        (GameState.BATTLE, ["end_battle"]),
        (GameState.ATTACK_MENU, ["find_match"]),
        (GameState.HOME, ["home_attack_button"]),
        (GameState.WINDOW_OPEN, ["close_x"]),
    ]

    def detect_state(self, screen: Screen) -> tuple[GameState, Match | None]:
        for state, names in self.STATE_TEMPLATES:
            m = self.find_any(screen, names)
            if m:
                return state, m
        return GameState.UNKNOWN, None

    # -- debugging ------------------------------------------------------------
    @staticmethod
    def annotate(screen: Screen, matches: list[Match], extra_points: list[tuple[int, int, str]] | None = None,
                 regions: dict[str, Region] | None = None) -> np.ndarray:
        img = screen.img.copy()
        for name, r in (regions or {}).items():
            x1, y1, x2, y2 = screen.region_px(r)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0), 1)
            cv2.putText(img, name, (x1 + 2, y1 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 0), 1)
        for m in matches:
            cv2.rectangle(img, (m.x, m.y), (m.x + m.w, m.y + m.h), (0, 255, 0), 2)
            cv2.putText(img, f"{m.name} {m.score:.2f}", (m.x, max(10, m.y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        for x, y, label in extra_points or []:
            cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), 2)
            if label:
                cv2.putText(img, label, (int(x) + 7, int(y) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        return img
