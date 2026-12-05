"""
gem_guard.py - the strict No-Gem policy.

Rules enforced here (and used by every "confirm" tap in actions.py):

1. Fail closed: if no `gem_icon` template has been captured, every spending
   action (upgrade confirm, training confirm, any button that could cost
   something) is refused.
2. Before a confirm tap, the button region is scanned for the gem icon (all
   captured variants). Any hit -> the tap is refused.
3. The whole screen is scanned for known gem-spend dialogs (`gem_dialog`
   templates, e.g. "Get missing resources?" / "Finish now?"). Any hit ->
   refused and the dialog is dismissed with its close X / Android BACK
   (never with its confirm button).
4. After a confirm tap, the screen is checked again; if a gem dialog popped
   up it is dismissed and the action reported as blocked.
5. Optional extra heuristic: a cluster of emerald-green pixels in the button
   region is treated as a gem.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from config import SafetyConfig
from control import GemSpendBlocked
from vision import Match, Region, Screen, Vision

log = logging.getLogger("gemguard")

GEM_ICON = "gem_icon"
GEM_DIALOG = "gem_dialog"


class GemGuard:
    def __init__(self, vision: Vision, cfg: SafetyConfig):
        self.vision = vision
        self.cfg = cfg

    @property
    def available(self) -> bool:
        return self.vision.templates.has(GEM_ICON)

    def require(self) -> None:
        if not self.available and self.cfg.refuse_without_gem_template:
            raise GemSpendBlocked(
                "No gem_icon template captured - spending actions are disabled. "
                "Run `python run.py templates` and capture 'gem_icon' first.")

    # ------------------------------------------------------------ detection
    def gem_icons(self, screen: Screen, region: Region | None = None) -> list[Match]:
        return self.vision.find_all(screen, GEM_ICON, region=region, threshold=self.cfg.gem_threshold)

    def gem_dialog(self, screen: Screen) -> Match | None:
        return self.vision.find(screen, GEM_DIALOG, threshold=self.cfg.gem_threshold)

    @staticmethod
    def emerald_fraction(screen: Screen, region: Region | None) -> float:
        crop, _ = screen.crop(region)
        if crop.size == 0:
            return 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        mask = (h >= 50) & (h <= 85) & (s >= 150) & (v >= 120)
        return float(np.count_nonzero(mask)) / mask.size

    def scan(self, screen: Screen, region: Region | None = None) -> list[str]:
        """Return human-readable reasons why this screen/region could spend gems."""
        reasons = []
        icons = self.gem_icons(screen, region)
        if icons:
            reasons.append(f"gem icon in target region (score {icons[0].score:.2f})")
        d = self.gem_dialog(screen)
        if d:
            reasons.append(f"gem-spend dialog on screen (score {d.score:.2f})")
        if self.cfg.gem_color_check and region is not None:
            frac = self.emerald_fraction(screen, region)
            if frac > 0.03:
                reasons.append(f"emerald colour cluster in target region ({frac:.1%})")
        return reasons

    def assert_safe(self, screen: Screen, region: Region | None, purpose: str) -> None:
        """Raise GemSpendBlocked if tapping inside `region` could spend gems."""
        self.require()
        reasons = self.scan(screen, region)
        if reasons:
            msg = f"BLOCKED '{purpose}': " + "; ".join(reasons)
            log.warning(msg)
            raise GemSpendBlocked(msg)
