"""
searcher.py - find an enemy base worth attacking.

Home -> Attack -> Find a Match -> (scouting) read Available Loot ->
qualifies? attack : tap Next ... with a safety cap, gold-reserve protection
and optional threshold relaxing.

Ambiguous digits: see readers.py. With ambiguous_policy="lower_bound" the
base is judged on the smallest value consistent with the ambiguous digits
(so the bot never attacks a base because of a misread); with "skip" any
ambiguous read counts as "not qualifying".
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import armies
from actions import Actions
from config import Config
from control import BotError
from readers import NumberReader, Reading
from vision import GameState, Screen

log = logging.getLogger("search")


@dataclass
class Thresholds:
    min_gold: int
    min_elixir: int
    min_dark: int
    min_total: int

    def relaxed(self, factor: float) -> "Thresholds":
        return Thresholds(int(self.min_gold * factor), int(self.min_elixir * factor),
                          int(self.min_dark * factor), int(self.min_total * factor))


@dataclass
class Loot:
    gold: int | None
    elixir: int | None
    dark: int | None
    ambiguous: bool = False
    sources: str = ""

    def total(self, dark_weight: float) -> int | None:
        if self.gold is None or self.elixir is None:
            return None
        return self.gold + self.elixir + int((self.dark or 0) * dark_weight)

    def __str__(self) -> str:
        f = lambda v: "?" if v is None else f"{v:,}"  # noqa: E731
        return f"gold {f(self.gold)} | elixir {f(self.elixir)} | dark {f(self.dark)}" + \
            (" (ambiguous)" if self.ambiguous else "")


def loot_qualifies(loot: Loot, th: Thresholds, mode: str, dark_weight: float) -> tuple[bool, str]:
    """Decide whether a base meets the loot criteria. Unknown values never qualify."""
    g, e, d = loot.gold, loot.elixir, loot.dark
    if mode == "total":
        total = loot.total(dark_weight)
        if total is None:
            return False, "loot unreadable"
        return total >= th.min_total, f"total {total:,} vs {th.min_total:,}"
    checks = [
        ("gold", g, th.min_gold),
        ("elixir", e, th.min_elixir),
        ("dark", d if d is not None else 0, th.min_dark),
    ]
    results = [(name, v is not None and v >= need) for name, v, need in checks]
    if mode == "each":
        ok = all(r for _, r in results)
        failed = [n for n, r in results if not r]
        return ok, "all minimums met" if ok else f"below minimum: {', '.join(failed)}"
    # mode == "any"
    ok = any(r for _, r in results)
    hit = [n for n, r in results if r]
    return ok, f"meets: {', '.join(hit)}" if ok else "no minimum met"


@dataclass
class SearchOutcome:
    found: bool
    loot: Loot | None
    searches: int
    reason: str
    pause_bot: bool = False


class Searcher:
    def __init__(self, actions: Actions, reader: NumberReader, cfg: Config):
        self.a = actions
        self.v = actions.vision
        self.reader = reader
        self.cfg = cfg
        self.scfg = cfg.search

    # -------------------------------------------------------------- loot
    def _pick(self, r: Reading) -> int | None:
        if r.value is not None:
            return r.value
        if self.scfg.ambiguous_policy == "lower_bound":
            return r.lower_bound
        return None

    def read_loot(self, screen: Screen | None = None) -> Loot:
        screen = screen or self.a.screen()
        vals, amb, src = {}, False, []
        for res in ("gold", "elixir", "dark"):
            r = self.reader.read_value(f"loot_{res}", "loot", screen, label=f"enemy {res}")
            if res == "dark" and r.source == "none":
                vals[res] = 0          # no Dark Elixir row (low Town Hall)
                continue
            vals[res] = self._pick(r)
            amb |= r.ambiguous
            src.append(r.source)
        return Loot(vals["gold"], vals["elixir"], vals["dark"], amb, ",".join(sorted(set(src))))

    # ------------------------------------------------------------ search
    def start_search(self) -> bool:
        """From the home village to the first scouted base."""
        self.a.context = "attack"
        if not self.a.tap_template("home_attack_button", timeout=4):
            raise BotError("Attack button not found on the home screen")
        self.a.pause()
        if not self.a.tap_template("find_match", timeout=6):
            raise BotError("'Find a Match' button not found")
        self.a.pause()
        # Some versions show an extra army-confirm button.
        self.a.tap_template("attack_confirm", timeout=2, required=False)
        return self.wait_for_base()

    def wait_for_base(self) -> bool:
        m = self.a.wait_for(["next_button"], timeout=self.scfg.search_timeout_s, interval=0.8)
        if not m:
            state, _ = self.v.detect_state(self.a.last_screen)
            log.warning("No base appeared within %.0fs (screen: %s)", self.scfg.search_timeout_s, state.value)
            return False
        # Loot numbers fade in a moment after the Next button.
        self.a.sleep(self.a.human.uniform((0.8, 1.4)))
        return True

    def search(self, own_gold: int | None) -> SearchOutcome:
        th = Thresholds(self.scfg.min_gold, self.scfg.min_elixir, self.scfg.min_dark, self.scfg.min_total)
        cost = self.scfg.next_cost_gold or armies.next_cost(self.cfg.army.town_hall)
        budget = None if own_gold is None else own_gold - self.scfg.gold_reserve_for_search
        log.info("Searching: mode=%s thresholds gold>=%s elixir>=%s dark>=%s total>=%s",
                 self.scfg.match_mode, f"{th.min_gold:,}", f"{th.min_elixir:,}",
                 f"{th.min_dark:,}", f"{th.min_total:,}")
        if not self.start_search():
            return SearchOutcome(False, None, 0, "search did not start")

        n = 0
        while True:
            n += 1
            screen = self.a.screen()
            state, _ = self.v.detect_state(screen)
            if state != GameState.SCOUTING:
                return SearchOutcome(False, None, n, f"left scouting screen ({state.value})")
            loot = self.read_loot(screen)
            ok, why = loot_qualifies(loot, th, self.scfg.match_mode, self.scfg.dark_weight)
            if self.scfg.ambiguous_policy == "skip" and loot.ambiguous:
                ok, why = False, "ambiguous digits (policy: skip)"
            log.info("Base #%d: %s -> %s (%s)", n, loot, "ATTACK" if ok else "next", why)
            if ok:
                return SearchOutcome(True, loot, n, why)

            if self.a.stop.graceful:
                return SearchOutcome(False, loot, n, "stop requested")
            if n >= self.scfg.max_searches:
                pause = self.scfg.on_cap == "pause"
                log.warning("Search cap of %d reached", self.scfg.max_searches)
                return SearchOutcome(False, loot, n, "search cap reached", pause_bot=pause)
            if self.scfg.on_cap == "relax" and n % self.scfg.relax_every == 0:
                th = th.relaxed(self.scfg.relax_factor)
                log.info("Relaxed thresholds to total>=%s gold>=%s elixir>=%s dark>=%s",
                         f"{th.min_total:,}", f"{th.min_gold:,}", f"{th.min_elixir:,}", f"{th.min_dark:,}")
            if budget is not None:
                budget -= cost
                if budget < 0:
                    return SearchOutcome(False, loot, n, "gold reserve for searching reached")

            if not self.a.tap_template("next_button", required=False):
                return SearchOutcome(False, loot, n, "Next button vanished")
            self.a.sleep(self.a.human.uniform((1.0, 1.8)))
            if not self.wait_for_base():
                return SearchOutcome(False, loot, n, "next base did not load")

