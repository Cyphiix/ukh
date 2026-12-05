"""
trainer.py - keeps army camps, spells and siege machines topped up.

mode = "quick_train":
    Army -> Quick Train tab -> "Train" on saved army N. Most reliable; save
    your farming army in-game first.
mode = "custom":
    For each tab (troops, spells, siege): read the "a/b" housing counter,
    compute what fits in the free space with the composition's proportions
    (armies.plan_fill) and tap each unit's icon that many times.

Training never spends gems: before the first tap in each tab the gem guard
scans the training grid, and after the taps the screen is checked for a gem
prompt (e.g. "finish training now?").
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import armies
from actions import Actions
from config import Config
from control import BotError, GemSpendBlocked, TemplateMissing
from readers import NumberReader

log = logging.getLogger("train")

TABS = {
    # kind: (tab template, capacity region, composition attribute, filler attribute)
    "troop": ("train_troops_tab", "troop_capacity", "troops", "filler_troop"),
    "spell": ("brew_spells_tab", "spell_capacity", "spells", "filler_spell"),
    "siege": ("siege_tab", "siege_capacity", "siege", None),
}


@dataclass
class TrainResult:
    queued: dict[str, int] = field(default_factory=dict)
    army_fill: float | None = None       # troop camps fill ratio before training
    reason: str = ""


class Trainer:
    def __init__(self, actions: Actions, reader: NumberReader, cfg: Config):
        self.a = actions
        self.v = actions.vision
        self.reader = reader
        self.cfg = cfg
        self.comp = armies.get_composition(cfg.army.town_hall, cfg.army.composition)
        self.capacities: dict[str, int] = {}     # last read capacity per kind

    # ---------------------------------------------------------------- open/close
    def open_army(self) -> None:
        self.a.context = "army"
        if not self.a.tap_template("army_button", timeout=3):
            raise BotError("army button not found")
        self.a.pause()

    def close(self) -> None:
        if not self.a.tap_template("close_x", timeout=2, required=False):
            self.a.ctrl.back()
        self.a.pause()
        self.a.context = "home"

    # -------------------------------------------------------------- fill status
    def army_fill(self) -> float | None:
        """Fill ratio of the army camps (0..1), read inside the army window."""
        self.a.tap_template("train_troops_tab", timeout=2, required=False)
        self.a.sleep(0.6)
        frac = self.reader.read_fraction("troop_capacity", "capacity", label="troop capacity")
        if not frac or frac[1] <= 0:
            return None
        self.capacities["troop"] = frac[1]
        return min(1.0, frac[0] / frac[1])

    # --------------------------------------------------------------------- run
    def run(self) -> TrainResult:
        if not self.v.templates.has("gem_icon") and self.cfg.safety.refuse_without_gem_template:
            return TrainResult(reason="gem_icon template missing - training disabled for safety")
        try:
            self.open_army()
            if self.cfg.army.mode == "quick_train":
                res = self._quick_train()
            else:
                res = self._custom_train()
        except GemSpendBlocked as e:
            log.warning("Training aborted by gem guard: %s", e)
            res = TrainResult(reason="gem guard")
        except (TemplateMissing, BotError) as e:
            log.warning("Training failed: %s", e)
            res = TrainResult(reason=str(e))
        finally:
            try:
                self.close()
            except BotError:
                pass
        if res.queued:
            log.info("Queued: %s", ", ".join(f"{n}x {u}" for u, n in res.queued.items()))
        return res

    def _quick_train(self) -> TrainResult:
        fill = self.army_fill()
        if not self.a.tap_template("quick_train_tab", timeout=3):
            raise BotError("quick train tab not found")
        self.a.pause()
        screen = self.a.screen()
        buttons = sorted(self.v.find_all(screen, "quick_train_button"), key=lambda m: (m.y, m.x))
        idx = self.cfg.army.quick_train_slot - 1
        if idx >= len(buttons):
            raise BotError(f"quick train slot {idx + 1} not found ({len(buttons)} train buttons visible)")
        btn = buttons[idx]
        region = (max(0, btn.x / screen.w - 0.02), max(0, btn.y / screen.h - 0.02),
                  min(1, (btn.x + btn.w) / screen.w + 0.02), min(1, (btn.y + btn.h) / screen.h + 0.02))
        self.a.confirm_tap(*btn.center, region, f"quick_train_{idx + 1}")
        return TrainResult({"saved_army": idx + 1}, fill)

    def _custom_train(self) -> TrainResult:
        queued: dict[str, int] = {}
        fill = None
        grid = self.v.region("train_grid")
        for kind, (tab, cap_region, comp_attr, filler_attr) in TABS.items():
            comp = getattr(self.comp, comp_attr)
            if not comp:
                continue
            if not self.a.tap_template(tab, timeout=3, required=False):
                log.info("%s tab not found - skipping %ss", tab, kind)
                continue
            self.a.pause()
            frac = self.reader.read_fraction(cap_region, "capacity", label=f"{kind} capacity")
            if frac is None:
                log.warning("Cannot read %s capacity - skipping", kind)
                continue
            used, cap = frac
            self.capacities[kind] = cap
            if kind == "troop" and cap > 0:
                fill = used / cap
            free = cap - used
            log.info("%s space: %d/%d (free %d)", kind.capitalize(), used, cap, free)
            plan = armies.plan_fill(free, comp, getattr(self.comp, filler_attr) if filler_attr else None)
            if not plan:
                continue
            screen = self.a.screen()
            self.a.guard.assert_safe(screen, grid, f"train {kind}s")
            for unit, n in plan.items():
                tpl = f"train_{unit}"
                m = self.v.find(screen, tpl, region=grid)
                if not m:
                    log.warning("Icon %s not found (capture template '%s')", unit, tpl)
                    continue
                if self.a.simulate_spend:
                    log.info("[simulate] would tap %s x%d at %s", unit, n, m.center)
                else:
                    for _ in range(n):
                        self.a.tap_match(m, tpl, delay=self.a.human.deploy_delay() + 0.05)
                queued[unit] = queued.get(unit, 0) + n
            after = self.a.screen()
            if self.a.guard.gem_dialog(after):
                self.a.dismiss_popup(after)
                raise GemSpendBlocked("gem prompt appeared while training - dismissed")
        return TrainResult(queued, fill)
