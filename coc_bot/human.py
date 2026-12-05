"""
human.py - randomised timing, tap jitter and the break / session scheduler.
"""
from __future__ import annotations

import datetime as dt
import logging
import random
from dataclasses import dataclass, field

from config import HumanConfig, ScheduleConfig

log = logging.getLogger("human")


class Humanizer:
    def __init__(self, cfg: HumanConfig, rng: random.Random | None = None):
        self.cfg = cfg
        self.rng = rng or random.Random()

    def jitter(self, x: float, y: float, px: int | None = None) -> tuple[int, int]:
        """Offset a target by a gaussian amount, clipped to +-px."""
        px = self.cfg.jitter_px if px is None else px
        if px <= 0:
            return int(round(x)), int(round(y))
        dx = max(-px, min(px, self.rng.gauss(0, px / 2)))
        dy = max(-px, min(px, self.rng.gauss(0, px / 2)))
        return int(round(x + dx)), int(round(y + dy))

    def uniform(self, rng: tuple[float, float]) -> float:
        return self.rng.uniform(rng[0], rng[1])

    def tap_duration(self) -> int:
        lo, hi = self.cfg.tap_duration_ms
        return self.rng.randint(int(lo), int(hi))

    def tap_delay(self) -> float:
        return self.uniform(self.cfg.tap_delay_s)

    def deploy_delay(self) -> float:
        return self.uniform(self.cfg.deploy_tap_delay_s)

    def action_delay(self) -> float:
        d = self.uniform(self.cfg.action_delay_s)
        if self.rng.random() < self.cfg.think_pause_chance:
            d += self.uniform(self.cfg.think_pause_s)
        return d


def _parse_window(text: str) -> tuple[dt.time, dt.time]:
    a, b = text.split("-")
    t1 = dt.datetime.strptime(a.strip(), "%H:%M").time()
    t2 = dt.datetime.strptime(b.strip(), "%H:%M").time()
    return t1, t2


def _in_window(t: dt.time, win: tuple[dt.time, dt.time]) -> bool:
    start, end = win
    if start <= end:
        return start <= t < end
    return t >= start or t < end          # window crosses midnight


@dataclass
class SessionScheduler:
    """Decides when the bot may play and when it must rest.

    * active_windows: the bot only plays inside these daily time windows.
    * session_minutes: random length of one play session, after which a
      break of random `break_minutes` length is taken.
    * max_daily_hours: total active time per calendar day.
    """
    cfg: ScheduleConfig
    rng: random.Random = field(default_factory=random.Random)
    session_start: dt.datetime | None = None
    session_len: dt.timedelta | None = None
    active_today: dt.timedelta = dt.timedelta()
    day: dt.date | None = None
    _last_tick: dt.datetime | None = None

    def __post_init__(self) -> None:
        self.windows = [_parse_window(w) for w in self.cfg.active_windows]

    def in_active_window(self, now: dt.datetime) -> bool:
        if not self.windows:
            return True
        return any(_in_window(now.time(), w) for w in self.windows)

    def seconds_until_active(self, now: dt.datetime) -> float:
        """Seconds until the next active window opens (0 if inside one)."""
        if self.in_active_window(now):
            return 0.0
        best = None
        for start, _ in self.windows:
            cand = dt.datetime.combine(now.date(), start)
            if cand <= now:
                cand += dt.timedelta(days=1)
            if best is None or cand < best:
                best = cand
        return (best - now).total_seconds() if best else 0.0

    def tick(self, now: dt.datetime) -> None:
        """Account active time; call regularly while the bot is playing."""
        if self.day != now.date():
            self.day = now.date()
            self.active_today = dt.timedelta()
        if self._last_tick is not None and self.session_start is not None:
            delta = now - self._last_tick
            if dt.timedelta(0) < delta < dt.timedelta(minutes=30):
                self.active_today += delta
        self._last_tick = now

    def start_session(self, now: dt.datetime) -> None:
        self.session_start = now
        self._last_tick = now
        lo, hi = self.cfg.session_minutes
        self.session_len = dt.timedelta(minutes=self.rng.uniform(lo, hi))
        log.info("Play session started; next break in about %d min", self.session_len.total_seconds() // 60)

    def end_session(self) -> None:
        self.session_start = None
        self._last_tick = None

    def daily_cap_reached(self, now: dt.datetime) -> bool:
        if self.day != now.date():
            return False
        return self.active_today >= dt.timedelta(hours=self.cfg.max_daily_hours)

    def rest_needed(self, now: dt.datetime) -> tuple[bool, float, str]:
        """(must_rest, seconds, reason)."""
        if not self.in_active_window(now):
            return True, self.seconds_until_active(now), "outside active hours"
        if self.daily_cap_reached(now):
            tomorrow = dt.datetime.combine(now.date() + dt.timedelta(days=1), dt.time(0, 0))
            wait = (tomorrow - now).total_seconds() + self.seconds_until_active(tomorrow)
            return True, wait, "daily runtime cap reached"
        if self.session_start and self.session_len and now - self.session_start >= self.session_len:
            lo, hi = self.cfg.break_minutes
            return True, self.rng.uniform(lo, hi) * 60, "scheduled break"
        return False, 0.0, ""
