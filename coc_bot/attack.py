"""
attack.py - turns an AttackPlan into taps and sees the battle through.

1. Detect the troop bar: each unit's slot is found with its bar_<unit>
   template; units the templates miss are taken from the AI's `bar_slots`.
2. Plan: AI (screenshot + army context) or the heuristic planner.
3. Execute step by step: select slot -> tap deploy points along the chosen
   edge (or the spell target). Every step checks whether the battle already
   ended. Heroes/siege get their ability triggered after a delay.
4. Leftovers (units the plan didn't use) are dropped on the main edge.
5. Wait for the results screen (or surrender after a timeout), then Return Home.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import armies
from actions import Actions
from ai_planner import AIPlanner, AttackPlan, DeployStep, heuristic_plan
from config import Config
from geometry import MapGeometry
from recovery import Recovery
from vision import Screen

log = logging.getLogger("attack")


@dataclass
class BarSlot:
    unit: str
    x: int
    y: int
    source: str          # template / ai


@dataclass
class AttackReport:
    plan_source: str = ""
    summary: str = ""
    deployed: dict[str, int] = field(default_factory=dict)
    missing_units: list[str] = field(default_factory=list)
    ended_early: bool = False
    surrendered: bool = False
    duration_s: float = 0.0


class AttackExecutor:
    def __init__(self, actions: Actions, planner: AIPlanner | None, recovery: Recovery, cfg: Config):
        self.a = actions
        self.v = actions.vision
        self.planner = planner
        self.recovery = recovery
        self.cfg = cfg
        self.geometry = MapGeometry(self.v.calib["diamond"], cfg.attack.edge_outset)
        self.safe = self.v.region("safe_deploy_area")
        # shrink by the deploy jitter margin so jittered taps stay inside the safe area
        m = 0.012
        self.safe_inner = (self.safe[0] + m, self.safe[1] + m, self.safe[2] - m, self.safe[3] - m)
        self.comp = armies.get_composition(cfg.army.town_hall, cfg.army.composition)
        self.heroes = cfg.army.heroes if cfg.army.heroes is not None else armies.heroes_for_th(cfg.army.town_hall)

    # --------------------------------------------------------------- army
    def expected_army(self, troop_capacity: int | None = None, spell_capacity: int | None = None
                      ) -> dict[str, int]:
        """Units we expect to have, scaled to the known capacities."""
        troops = (armies.plan_fill(troop_capacity, self.comp.troops, self.comp.filler_troop)
                  if troop_capacity else dict(self.comp.troops))
        spells = (armies.plan_fill(spell_capacity, self.comp.spells, self.comp.filler_spell)
                  if spell_capacity else dict(self.comp.spells))
        out = {**troops, **spells, **self.comp.siege}
        for h in self.heroes:
            out[armies.normalise_unit(h)] = 1
        return out

    def detect_bar(self, screen: Screen, units: list[str]) -> dict[str, BarSlot]:
        bar = self.v.region("troop_bar")
        slots: dict[str, BarSlot] = {}
        for u in units:
            m = self.v.find(screen, f"bar_{u}", region=bar)
            if m:
                slots[u] = BarSlot(u, *m.center, "template")
        return slots

    def find_storages(self, screen: Screen) -> list[tuple[str, float, float]]:
        out = []
        for kind, tpl in (("gold", "storage_gold"), ("elixir", "storage_elixir"), ("dark_elixir", "storage_dark")):
            for m in self.v.find_all(screen, tpl, region=self.safe, max_results=6):
                nx, ny = screen.norm(*m.center)
                out.append((kind, nx, ny))
        return out

    # --------------------------------------------------------------- plan
    def make_plan(self, screen: Screen, available: dict[str, int]) -> AttackPlan:
        if self.cfg.attack.planner == "ai" and self.planner is not None and self.planner.available:
            try:
                plan = self.planner.plan_attack(screen.img, available, self.cfg.army.town_hall, self.geometry,
                                                annotate=self.cfg.attack.annotate_ai_image,
                                                hero_delay=self.cfg.attack.hero_ability_delay_s)
                log.info("AI plan (%d steps, main edge %s): %s", len(plan.steps), plan.main_edge, plan.summary)
                return plan
            except Exception as e:  # noqa: BLE001
                log.warning("AI planning failed (%s) - using heuristic plan", e)
        plan = heuristic_plan(available, self.geometry, self.find_storages(screen),
                              self.cfg.attack.hero_ability_delay_s)
        log.info("Heuristic plan (%d steps, main edge %s)", len(plan.steps), plan.main_edge)
        return plan

    # ------------------------------------------------------------- points
    def step_points(self, step: DeployStep, screen_w: int, screen_h: int) -> list[tuple[int, int]]:
        if step.kind == "spell":
            p = step.target or self.geometry.inward_point(step.edge or "bottom_right", step.edge_position, 0.3)
            pts = [p] * step.count
        else:
            n = 1 if step.kind in ("hero", "siege") else step.count
            pts = self.geometry.edge_points(step.edge or "bottom_right", step.edge_position, step.spread, n,
                                            safe=self.safe_inner)
        out = []
        for p in pts:
            q = MapGeometry.clamp(p, self.safe_inner)
            out.append((int(q[0] * screen_w), int(q[1] * screen_h)))
        return out

    def _battle_over(self) -> bool:
        return self.v.find(self.a.screen(), "return_home") is not None

    # ------------------------------------------------------------ execute
    def run(self, scouting_screen: Screen, troop_capacity: int | None = None,
            spell_capacity: int | None = None) -> AttackReport:
        t0 = time.monotonic()
        self.a.context = "battle"
        report = AttackReport()
        expected = self.expected_army(troop_capacity, spell_capacity)
        slots = self.detect_bar(scouting_screen, list(expected))
        plan = self.make_plan(scouting_screen, expected)
        report.plan_source, report.summary = plan.source, plan.summary
        # Fill slots the templates missed from the AI's view of the bar.
        for unit, cnt, nx, ny in plan.bar_slots:
            if unit in expected and unit not in slots:
                x, y = scouting_screen.px(nx, ny)
                bx1, by1, bx2, by2 = scouting_screen.region_px(self.v.region("troop_bar"))
                if bx1 <= x < bx2 and by1 <= y < by2:
                    slots[unit] = BarSlot(unit, x, y, "ai")
            if unit in expected and cnt > 0:
                expected[unit] = cnt
        if self.a.debug_dir and self.cfg.debug_screenshots:
            self.a.save_debug(self.geometry.draw(scouting_screen.img), "attack_plan")

        w, h = scouting_screen.w, scouting_screen.h
        used: dict[str, int] = {}
        hero_times: dict[str, float] = {}
        steps = list(plan.steps)
        if self.cfg.attack.deploy_leftovers:
            planned = {}
            for s in steps:
                planned[s.unit] = planned.get(s.unit, 0) + s.count
            for unit, cnt in expected.items():
                left = cnt - planned.get(unit, 0)
                kind = armies.unit_kind(unit)
                if left > 0 and kind != "unknown":
                    steps.append(DeployStep(unit, kind, left, plan.main_edge if kind != "spell" else None,
                                            0.5, 0.6, note="leftover"))

        for i, step in enumerate(steps):
            self.a.stop.check()
            self._trigger_abilities(hero_times, slots, plan.hero_ability_delay_s)
            slot = slots.get(step.unit)
            if not slot:
                if step.unit not in report.missing_units:
                    log.warning("Unit '%s' not found in the troop bar - skipping", step.unit)
                    report.missing_units.append(step.unit)
                continue
            log.info("Step %d: %s x%d %s%s", i + 1, step.unit, step.count,
                     f"edge {step.edge} @{step.edge_position:.2f} spread {step.spread:.2f}" if step.edge else
                     f"target {step.target}", f" - {step.note}" if step.note else "")
            self.a.tap(slot.x, slot.y, f"select {step.unit}", jitter=4)
            points = self.step_points(step, w, h)
            # Taps per point: cycle through points until `count` units were sent.
            n_taps = step.count if step.kind not in ("hero", "siege") else 1
            for k in range(n_taps):
                x, y = points[k % len(points)]
                self.a.tap(x, y, step.unit, jitter=10 if step.kind != "spell" else 6,
                           delay=self.a.human.deploy_delay())
            used[step.unit] = used.get(step.unit, 0) + n_taps
            if step.kind in ("hero", "siege") and step.unit not in hero_times:
                hero_times[step.unit] = time.monotonic()
            self.a.sleep(step.delay_after_s)
            if i % 3 == 2 and self._battle_over():
                log.info("Battle ended during deployment")
                report.ended_early = True
                break

        report.deployed = used
        if not report.ended_early:
            self._finish_abilities(hero_times, slots, plan.hero_ability_delay_s)
            report.surrendered = not self.wait_for_end()
        self.return_home()
        report.duration_s = time.monotonic() - t0
        return report

    def _trigger_abilities(self, hero_times: dict[str, float], slots: dict[str, BarSlot], delay: float) -> None:
        now = time.monotonic()
        for unit, t in list(hero_times.items()):
            if t > 0 and now - t >= delay and unit in slots:
                log.info("Activating ability: %s", unit)
                self.a.tap(slots[unit].x, slots[unit].y, f"ability {unit}", jitter=3)
                hero_times[unit] = -1.0        # done

    def _finish_abilities(self, hero_times, slots, delay) -> None:
        pending = [t for t in hero_times.values() if t > 0]
        if not pending:
            return
        wait = max(0.0, max(pending) + delay - time.monotonic())
        end = time.monotonic() + wait
        while time.monotonic() < end:
            self._trigger_abilities(hero_times, slots, delay)
            self.a.sleep(0.5)
        self._trigger_abilities(hero_times, slots, delay)

    # ------------------------------------------------------------ the end
    def wait_for_end(self) -> bool:
        """Wait for the results screen. Returns False if we had to surrender."""
        limit = min(self.cfg.attack.max_wait_after_deploy_s, self.cfg.attack.battle_timeout_s)
        m = self.a.wait_for(["return_home"], timeout=limit, interval=2.0)
        if m:
            return True
        log.info("Battle still running after %.0fs - ending it", limit)
        self.recovery.end_battle()
        self.a.wait_for(["return_home"], timeout=15, interval=1.0)
        return False

    def return_home(self) -> None:
        self.a.context = "results"
        m = self.a.wait_for(["return_home"], timeout=20, interval=1.0)
        if m:
            if self.cfg.debug_screenshots:
                self.a.save_debug(self.a.last_screen, "results")
            self.a.pause()
            self.a.tap_match(m, "return_home")
            self.a.sleep(4)
        self.a.context = "home"
