"""
recovery.py - gets the game back to the home village from anywhere.

Handles: connection lost / network error ("Try Again" / "Reload"), the
"Anyone there?" idle-timeout prompt, "connected from another device",
maintenance breaks, unfinished battles, the results screen, stray popups,
the app being closed or crashed, and endless loading screens (restart).
"""
from __future__ import annotations

import logging
import time

from actions import Actions
from config import Config
from control import BotError
from vision import GameState

log = logging.getLogger("recovery")


class Recovery:
    def __init__(self, actions: Actions, cfg: Config):
        self.a = actions
        self.cfg = cfg
        self.v = actions.vision
        self.ctrl = actions.ctrl
        self.restarts = 0

    # ------------------------------------------------------------------ app
    def restart_game(self, reason: str) -> None:
        self.restarts += 1
        if self.restarts > self.cfg.safety.max_game_restarts:
            raise BotError(f"game restarted {self.restarts - 1} times - giving up ({reason})")
        log.warning("Restarting Clash of Clans (%s) [%d/%d]", reason, self.restarts,
                    self.cfg.safety.max_game_restarts)
        self.ctrl.stop_app(self.cfg.adb.package)
        self.a.sleep(3 + self.a.human.uniform((0, 3)))
        self.ctrl.start_app(self.cfg.adb.package)
        self.a.sleep(15)

    def ensure_app_running(self) -> None:
        try:
            fg = self.ctrl.foreground_package()
        except BotError:
            return
        if fg and fg != self.cfg.adb.package:
            log.warning("Foreground app is %s - starting Clash of Clans", fg)
            self.ctrl.start_app(self.cfg.adb.package)
            self.a.sleep(15)

    # ----------------------------------------------------------- end battle
    def end_battle(self) -> None:
        """Surrender / end the current battle (never costs anything)."""
        self.a.context = "battle"
        if self.a.tap_template("end_battle", required=False):
            self.a.pause()
            m = self.a.wait_for(["surrender_confirm", "okay_button"], timeout=4)
            if m:
                self.a.tap_match(m)
                self.a.pause()

    # ---------------------------------------------------------- main entry
    def ensure_home(self, timeout: float = 120.0) -> bool:
        """Drive the game to the home village. Returns True when there."""
        self.ensure_app_running()
        end = time.monotonic() + timeout
        unknown_since: float | None = None
        while time.monotonic() < end:
            screen = self.a.screen()
            state, match = self.v.detect_state(screen)
            log.debug("ensure_home: state=%s", state.value)

            if state == GameState.HOME:
                self.a.context = "home"
                return True

            unknown_since = None if state != GameState.UNKNOWN else (unknown_since or time.monotonic())

            if state in (GameState.CONNECTION_LOST, GameState.ANYONE_THERE):
                log.warning("Game shows '%s' - reloading", state.value)
                btn = self.v.find_any(screen, ["reload_button", "try_again"])
                if btn:
                    self.a.tap_match(btn)
                    self.a.sleep(12)
                else:
                    self.restart_game(state.value)
            elif state == GameState.ANOTHER_DEVICE:
                mins = self.cfg.safety.another_device_wait_min
                log.warning("Village opened on another device - waiting %.0f min before reloading", mins)
                self.a.sleep(mins * 60)
                btn = self.v.find(self.a.screen(), "reload_button")
                if btn:
                    self.a.tap_match(btn)
                    self.a.sleep(12)
                else:
                    self.restart_game("another device")
                end = time.monotonic() + timeout
            elif state == GameState.MAINTENANCE:
                mins = self.cfg.safety.maintenance_wait_min
                log.warning("Maintenance break - waiting %.0f min", mins)
                self.ctrl.stop_app(self.cfg.adb.package)
                self.a.sleep(mins * 60)
                self.ctrl.start_app(self.cfg.adb.package)
                self.a.sleep(20)
                end = time.monotonic() + timeout
            elif state == GameState.RESULTS:
                self.a.context = "results"
                self.a.tap_match(match, "return_home")
                self.a.sleep(4)
            elif state in (GameState.SCOUTING, GameState.BATTLE):
                log.info("Leaving %s screen", state.value)
                self.end_battle()
                self.a.sleep(3)
            elif state in (GameState.ATTACK_MENU, GameState.WINDOW_OPEN):
                self.a.dismiss_popup(screen)
                self.a.pause()
            else:  # UNKNOWN: loading screen, animation, or a popup we don't know
                waited = time.monotonic() - (unknown_since or time.monotonic())
                if waited > 45:
                    self.a.save_debug(screen, "unknown_state")
                    self.restart_game("stuck on an unknown screen")
                    unknown_since = None
                elif waited > 20:
                    # Try a harmless dismissal (BACK closes most dialogs).
                    self.ctrl.back()
                    self.a.sleep(3)
                else:
                    self.a.sleep(2.5)
        self.a.save_debug(self.a.screen(), "ensure_home_timeout")
        return False

    def reset_restart_counter(self) -> None:
        self.restarts = 0
