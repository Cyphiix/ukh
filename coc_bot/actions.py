"""
actions.py - the only way the bot touches the game.

Wraps the ADB controller with:
* human-like jitter and delays on every tap,
* a stop checkpoint before every action,
* forbidden regions (e.g. the shop / gem counter on the home screen),
* `confirm_tap()` which runs the gem guard before and after the tap,
* debug screenshots.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from control import GemSpendBlocked, StopToken, TemplateMissing
from gem_guard import GemGuard
from human import Humanizer
from vision import Match, Region, Screen, Vision, point_in_region

log = logging.getLogger("actions")


class Actions:
    def __init__(self, ctrl, vision: Vision, human: Humanizer, guard: GemGuard,
                 stop: StopToken, debug_dir: Path | None = None):
        self.ctrl = ctrl
        self.vision = vision
        self.human = human
        self.guard = guard
        self.stop = stop
        self.debug_dir = debug_dir
        self.context = "home"          # which forbidden-region set applies
        # Test mode: run every check before a spending tap, but don't tap.
        self.simulate_spend = False
        self._last_screen: Screen | None = None

    # ---------------------------------------------------------------- screen
    def screen(self) -> Screen:
        self.stop.check()
        s = Screen(self.ctrl.screenshot())
        self._last_screen = s
        return s

    @property
    def last_screen(self) -> Screen:
        return self._last_screen or self.screen()

    # ---------------------------------------------------------------- timing
    def sleep(self, seconds: float) -> None:
        self.stop.sleep(seconds)

    def pause(self) -> None:
        """Random human pause between logical actions."""
        self.stop.sleep(self.human.action_delay())

    # ------------------------------------------------------------------ taps
    def _forbidden(self, x: int, y: int) -> str | None:
        regions = self.vision.calib.get("forbidden_regions", {}).get(self.context, {})
        if not regions:
            return None
        w, h = self.ctrl.screen_size()
        probe = Screen(np.zeros((h, w, 3), np.uint8)) if self._last_screen is None else self._last_screen
        for name, r in regions.items():
            if point_in_region(probe, x, y, tuple(r)):
                return name
        return None

    def tap(self, x: float, y: float, label: str = "", jitter: int | None = None,
            delay: float | None = None) -> None:
        self.stop.check()
        jx, jy = self.human.jitter(x, y, jitter)
        bad = self._forbidden(jx, jy) or self._forbidden(int(x), int(y))
        if bad:
            raise GemSpendBlocked(f"tap '{label}' at ({jx},{jy}) is inside forbidden region '{bad}'")
        self.ctrl.tap(jx, jy, self.human.tap_duration(), label)
        self.stop.sleep(self.human.tap_delay() if delay is None else delay)

    def tap_norm(self, nx: float, ny: float, label: str = "", **kw) -> None:
        w, h = self.ctrl.screen_size()
        self.tap(nx * w, ny * h, label, **kw)

    def tap_match(self, m: Match, label: str | None = None, **kw) -> None:
        # keep jitter inside the button
        j = max(1, min(self.human.cfg.jitter_px, m.w // 4, m.h // 4))
        self.tap(*m.center, label=label or m.name, jitter=kw.pop("jitter", j), **kw)

    def tap_template(self, name: str, region: Region | None = None, timeout: float = 0.0,
                     required: bool = True) -> bool:
        """Find a template (waiting up to `timeout`) and tap it."""
        if not self.vision.templates.has(name):
            if required:
                raise TemplateMissing(f"template '{name}' not captured (python run.py templates)")
            return False
        m = self.wait_for([name], timeout, region) if timeout > 0 else self.vision.find(self.screen(), name, region)
        if not m:
            if required:
                self.save_debug(self.last_screen, f"missing_{name}")
            return False
        self.tap_match(m)
        return True

    def swipe(self, x1, y1, x2, y2, ms: int = 400, label: str = "") -> None:
        self.stop.check()
        a = self.human.jitter(x1, y1)
        b = self.human.jitter(x2, y2)
        self.ctrl.swipe(*a, *b, ms, label)
        self.stop.sleep(self.human.tap_delay())

    # --------------------------------------------------------------- waiting
    def wait_for(self, names: list[str], timeout: float, region: Region | None = None,
                 interval: float = 0.7) -> Match | None:
        end = time.monotonic() + timeout
        while True:
            m = self.vision.find_any(self.screen(), names, region)
            if m or time.monotonic() >= end:
                return m
            self.stop.sleep(interval)

    def wait_gone(self, name: str, timeout: float, region: Region | None = None) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if not self.vision.find(self.screen(), name, region):
                return True
            self.stop.sleep(0.6)
        return False

    # ------------------------------------------------------------- safe taps
    def confirm_tap(self, x: int, y: int, button_region: Region, label: str,
                    expect_icon: str | None = None) -> None:
        """Tap a button that commits resources, protected by the gem guard.

        `expect_icon`: a resource icon template (icon_gold/icon_elixir/icon_dark)
        that MUST be visible in the button region; otherwise the tap is refused.
        """
        screen = self.screen()
        self.guard.assert_safe(screen, button_region, label)
        if expect_icon:
            if not self.vision.templates.has(expect_icon):
                raise GemSpendBlocked(f"'{label}': cannot verify cost icon - template {expect_icon} missing")
            if not self.vision.find(screen, expect_icon, button_region):
                self.save_debug(screen, f"noicon_{label}")
                raise GemSpendBlocked(f"'{label}': expected {expect_icon} on the button, not found")
        if self.simulate_spend:
            log.info("[simulate] gem guard passed - WOULD tap '%s' at (%d, %d)", label, x, y)
            self.save_debug(Vision.annotate(screen, [], [(x, y, label)]), f"would_{label}")
            return
        self.tap(x, y, label=label, jitter=3)
        self.pause()
        after = self.screen()
        if self.guard.gem_dialog(after) or self.guard.gem_icons(after, button_region):
            self.save_debug(after, f"gemdialog_{label}")
            self.dismiss_popup(after)
            raise GemSpendBlocked(f"'{label}': a gem prompt appeared after tapping - dismissed it")

    def dismiss_popup(self, screen: Screen | None = None) -> None:
        """Close the top window with its X, or Android BACK as a fallback."""
        screen = screen or self.screen()
        m = self.vision.find(screen, "close_x")
        if m:
            self.tap_match(m, "close_x")
        else:
            self.ctrl.back()
            self.stop.sleep(self.human.tap_delay())

    # ----------------------------------------------------------------- debug
    def save_debug(self, screen: Screen | np.ndarray, tag: str) -> Path | None:
        if not self.debug_dir:
            return None
        img = screen.img if isinstance(screen, Screen) else screen
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        path = self.debug_dir / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{tag}.png"
        cv2.imwrite(str(path), img)
        log.debug("saved debug screenshot %s", path.name)
        return path
