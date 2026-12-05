"""
readers.py - reading numbers from calibrated screen regions with fallbacks.

Order of attempts for a number:
  1. glyph-template digit reader on the current screenshot,
  2. re-read on fresh screenshots and vote (`attempts`),
  3. pytesseract (if enabled and installed),
  4. the AI (if enabled and an API key is set),
  5. otherwise report the conservative lower bound and flag it as ambiguous.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from actions import Actions
from digits import DigitReader, parse_fraction, tesseract_read
from vision import Screen

log = logging.getLogger("readers")


@dataclass
class Reading:
    value: int | None            # exact value when confidently read
    lower_bound: int | None      # safe under-estimate (== value when exact)
    text: str
    source: str                  # digits / tesseract / ai / none
    ambiguous: bool

    @property
    def best_effort(self) -> int | None:
        return self.value if self.value is not None else self.lower_bound


class NumberReader:
    def __init__(self, actions: Actions, digits: DigitReader, planner=None,
                 use_tesseract: bool = False, use_ai: bool = False, attempts: int = 3):
        self.a = actions
        self.digits = digits
        self.planner = planner
        self.use_tesseract = use_tesseract
        self.use_ai = use_ai
        self.attempts = attempts

    def _grabber(self, region_name: str, first: Screen | None):
        region = self.a.vision.region(region_name)
        state = {"first": first}

        def grab():
            s = state["first"] or self.a.screen()
            state["first"] = None
            return s.crop(region)[0]
        return grab

    def read_value(self, region_name: str, font: str, screen: Screen | None = None,
                   label: str | None = None, attempts: int | None = None) -> Reading:
        label = label or region_name
        grab = self._grabber(region_name, screen)
        r = self.digits.read_stable(grab, font, attempts or self.attempts)
        if r.value is not None:
            return Reading(r.value, r.value, r.text, "digits", False)
        log.debug("%s: digit read '%s' ambiguous (%s)", label, r.text, r.reason)

        crop = self.a.screen().crop(self.a.vision.region(region_name))[0]
        if self.use_tesseract:
            t = tesseract_read(crop, "0123456789")
            if t and t.isdigit():
                return Reading(int(t), int(t), t, "tesseract", False)
        if self.use_ai and self.planner is not None and self.planner.available:
            try:
                v = self.planner.read_numbers(crop, {"value": f"the number shown ({label})"})["value"]
                if v is not None:
                    return Reading(v, v, str(v), "ai", False)
            except Exception as e:  # noqa: BLE001
                log.warning("AI number read failed: %s", e)
        return Reading(None, r.lower_bound, r.text, "digits" if r.chars else "none", True)

    def read_fraction(self, region_name: str, font: str, screen: Screen | None = None,
                      label: str | None = None) -> tuple[int, int] | None:
        """Read an 'a/b' counter (builders, army housing). None if unreadable."""
        grab = self._grabber(region_name, screen)
        r = self.digits.read_stable(grab, font, self.attempts)
        frac = r.fraction
        if frac:
            return frac
        crop = self.a.screen().crop(self.a.vision.region(region_name))[0]
        if self.use_tesseract:
            t = tesseract_read(crop, "0123456789/")
            if t and parse_fraction(t):
                return parse_fraction(t)
        if self.use_ai and self.planner is not None and self.planner.available:
            try:
                d = self.planner.read_numbers(crop, {
                    "a": f"the number left of the slash ({label or region_name})",
                    "b": "the number right of the slash"})
                if d["a"] is not None and d["b"] is not None:
                    return d["a"], d["b"]
            except Exception as e:  # noqa: BLE001
                log.warning("AI fraction read failed: %s", e)
        log.debug("%s: could not read fraction (got '%s')", label or region_name, r.text)
        return None
