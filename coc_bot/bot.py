"""
bot.py - wires every component together and runs the main loop.

    loop:
      rest if outside active hours / break due / daily cap reached
      make sure we're in the home village (recovery)
      start upgrades if builders are free (every check_every_min)
      top up troops / spells / siege
      if the army is ready: search -> attack -> return home
      else: wait a little
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from dataclasses import dataclass, field

from actions import Actions
from adb_controller import ADBController
from ai_planner import AIPlanner
from attack import AttackExecutor
from config import Config, load_calibration
from control import BotError, GemSpendBlocked, StopRequested, StopToken
from digits import DigitReader
from gem_guard import GemGuard
from human import Humanizer, SessionScheduler
from readers import NumberReader
from recovery import Recovery
from searcher import Searcher
from trainer import Trainer
from upgrader import Upgrader
from vision import TemplateLibrary, Vision

log = logging.getLogger("bot")


@dataclass
class Context:
    """Everything a step/test needs, built once."""
    cfg: Config
    stop: StopToken
    ctrl: object
    vision: Vision
    digits: DigitReader
    guard: GemGuard
    human: Humanizer
    actions: Actions
    planner: AIPlanner | None
    reader: NumberReader
    recovery: Recovery
    upgrader: Upgrader
    trainer: Trainer
    searcher: Searcher
    attacker: AttackExecutor


def build_context(cfg: Config, stop: StopToken | None = None, ctrl=None) -> Context:
    stop = stop or StopToken(cfg.paths.stop_file)
    calib = load_calibration(cfg.paths.calibration_file)
    if not calib.get("_calibrated"):
        log.warning("calibration.json not calibrated yet - using default regions "
                    "(run `python run.py calibrate`)")
    if ctrl is None:
        ctrl = ADBController(cfg.adb.serial, cfg.adb.adb_path, cfg.adb.command_timeout_s,
                             cfg.adb.connect_retries, dry_run=cfg.dry_run)
        ctrl.connect()
    templates = TemplateLibrary(cfg.paths.templates_dir)
    vision = Vision(templates, calib)
    digits = DigitReader(cfg.paths.templates_dir / "digits", calib.get("fonts", {}))
    guard = GemGuard(vision, cfg.safety)
    human = Humanizer(cfg.human)
    debug_dir = cfg.paths.logs_dir / "screens" if cfg.debug_screenshots else None
    actions = Actions(ctrl, vision, human, guard, stop, debug_dir)
    planner = None
    try:
        planner = AIPlanner(cfg.ai)
        if not planner.available:
            log.info("No %s set - AI features off (heuristic planner, local readers)", cfg.ai.api_key_env)
    except Exception as e:  # noqa: BLE001
        log.warning("AI planner unavailable: %s", e)
    reader = NumberReader(actions, digits, planner, cfg.search.use_tesseract,
                          cfg.search.ai_loot_fallback, cfg.search.read_attempts)
    recovery = Recovery(actions, cfg)
    return Context(cfg, stop, ctrl, vision, digits, guard, human, actions, planner, reader, recovery,
                   Upgrader(actions, reader, planner, cfg), Trainer(actions, reader, cfg),
                   Searcher(actions, reader, cfg), AttackExecutor(actions, planner, recovery, cfg))


@dataclass
class Stats:
    started: str = field(default_factory=lambda: dt.datetime.now().isoformat(timespec="seconds"))
    attacks: int = 0
    searches: int = 0
    upgrades: list[str] = field(default_factory=list)
    loot_seen: list[dict] = field(default_factory=list)
    errors: int = 0
    gem_blocks: int = 0
    restarts: int = 0

    def save(self, path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")


class Bot:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.cfg = ctx.cfg
        self.a = ctx.actions
        self.stop = ctx.stop
        self.sched = SessionScheduler(self.cfg.schedule)
        self.stats = Stats()
        self.last_upgrade_check = 0.0
        self.consecutive_errors = 0

    # ------------------------------------------------------------- helpers
    def _rest(self, seconds: float, reason: str) -> None:
        mins = seconds / 60
        log.info("Resting %.0f min (%s). Ctrl+C to stop.", mins, reason)
        self.sched.end_session()
        if self.cfg.schedule.close_game_on_break:
            self.ctx.ctrl.stop_app(self.cfg.adb.package)
        self.stop.sleep(seconds)
        if self.cfg.schedule.close_game_on_break:
            self.ctx.ctrl.start_app(self.cfg.adb.package)
            self.stop.sleep(15)

    def _save_stats(self) -> None:
        try:
            self.cfg.paths.logs_dir.mkdir(parents=True, exist_ok=True)
            self.stats.save(self.cfg.paths.logs_dir / "stats.json")
        except OSError:
            pass

    # --------------------------------------------------------------- steps
    def step_upgrades(self) -> None:
        if not (self.cfg.loop.do_upgrades and self.cfg.upgrade.enabled):
            return
        if time.monotonic() - self.last_upgrade_check < self.cfg.upgrade.check_every_min * 60:
            return
        self.last_upgrade_check = time.monotonic()
        res = self.ctx.upgrader.run()
        self.stats.upgrades += res.started
        if res.reason == "gem guard":
            self.stats.gem_blocks += 1
        log.info("Upgrades: %s (%s)", ", ".join(res.started) or "none", res.reason)
        self.ctx.recovery.ensure_home(60)

    def step_training(self) -> float | None:
        """Returns the army fill ratio if known."""
        if not self.cfg.loop.do_training:
            return None
        res = self.ctx.trainer.run()
        if res.reason == "gem guard":
            self.stats.gem_blocks += 1
        elif res.reason:
            log.info("Training: %s", res.reason)
        self.ctx.recovery.ensure_home(60)
        return res.army_fill

    def army_ready(self, fill_hint: float | None) -> bool:
        if fill_hint is not None:
            fill = fill_hint
        else:
            try:
                self.ctx.trainer.open_army()
                fill = self.ctx.trainer.army_fill()
            except BotError as e:
                log.warning("Could not check the army (%s)", e)
                fill = None
            finally:
                self.ctx.trainer.close()
                self.ctx.recovery.ensure_home(60)
        if fill is None:
            log.info("Army fill unknown - assuming ready")
            return True
        log.info("Army camps %.0f%% full (need %.0f%%)", fill * 100, self.cfg.army.min_army_fill * 100)
        return fill >= self.cfg.army.min_army_fill

    def step_attack(self) -> bool:
        """Search and attack once. Returns False if the bot should pause."""
        own_gold = self.ctx.reader.read_value("home_gold", "home", label="own gold").best_effort
        outcome = self.ctx.searcher.search(own_gold)
        self.stats.searches += outcome.searches
        if not outcome.found:
            log.info("No attack: %s after %d searches", outcome.reason, outcome.searches)
            self.ctx.recovery.ensure_home(90)
            return not outcome.pause_bot
        scouting = self.a.screen()
        caps = self.ctx.trainer.capacities
        report = self.ctx.attacker.run(scouting, caps.get("troop"), caps.get("spell"))
        self.stats.attacks += 1
        if outcome.loot:
            self.stats.loot_seen.append({"gold": outcome.loot.gold, "elixir": outcome.loot.elixir,
                                         "dark": outcome.loot.dark})
        log.info("Attack #%d done in %.0fs (plan: %s, deployed %s%s%s)", self.stats.attacks,
                 report.duration_s, report.plan_source, report.deployed,
                 ", missing " + ",".join(report.missing_units) if report.missing_units else "",
                 ", surrendered" if report.surrendered else "")
        self.ctx.recovery.ensure_home(90)
        return True

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        log.info("Bot started (TH%d, dry_run=%s). Stop: Ctrl+C (twice = now) or `python run.py stop`.",
                 self.cfg.army.town_hall, self.cfg.dry_run)
        self.stop.clear_stop_file()
        try:
            while not self.stop.graceful:
                now = dt.datetime.now()
                must_rest, secs, why = self.sched.rest_needed(now)
                if must_rest:
                    self._rest(secs, why)
                    continue
                if self.sched.session_start is None:
                    self.sched.start_session(now)
                self.sched.tick(now)
                try:
                    self._cycle()
                    self.consecutive_errors = 0
                except GemSpendBlocked as e:
                    self.stats.gem_blocks += 1
                    log.warning("Gem guard: %s", e)
                    self.ctx.recovery.ensure_home(60)
                except BotError as e:
                    self.consecutive_errors += 1
                    self.stats.errors += 1
                    log.error("Error (%d in a row): %s", self.consecutive_errors, e)
                    self.a.save_debug(self.a.last_screen, "error")
                    if self.consecutive_errors >= self.cfg.safety.max_consecutive_errors:
                        self.ctx.recovery.restart_game("too many consecutive errors")
                        self.stats.restarts += 1
                        self.consecutive_errors = 0
                    self.stop.sleep(5)
                self._save_stats()
                if self.cfg.loop.max_attacks and self.stats.attacks >= self.cfg.loop.max_attacks:
                    log.info("Reached max_attacks=%d", self.cfg.loop.max_attacks)
                    break
        except StopRequested:
            log.warning("Stopped immediately.")
        finally:
            self._save_stats()
            log.info("Bot stopped. Attacks: %d, searches: %d, upgrades: %d, gem blocks: %d, errors: %d",
                     self.stats.attacks, self.stats.searches, len(self.stats.upgrades),
                     self.stats.gem_blocks, self.stats.errors)

    def _cycle(self) -> None:
        if not self.ctx.recovery.ensure_home():
            raise BotError("could not reach the home village")
        self.ctx.recovery.reset_restart_counter()
        self.step_upgrades()
        fill = self.step_training()
        if self.stop.graceful:
            return
        if self.cfg.loop.do_attacks and self.cfg.attack.enabled:
            if self.army_ready(fill):
                if not self.step_attack():
                    log.warning("Search cap reached with on_cap='pause' - stopping the bot")
                    self.stop.request_graceful("search cap")
                return
        wait = self.a.human.uniform(self.cfg.loop.idle_check_s)
        log.info("Army not ready - checking again in %.0fs", wait)
        self.stop.sleep(wait)
