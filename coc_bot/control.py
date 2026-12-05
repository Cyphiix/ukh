"""
control.py - logging setup, shared exceptions and the start/stop machinery.

Stopping the bot
----------------
* Ctrl+C once  -> graceful stop: the bot finishes the action it is doing
                  (e.g. the current battle) and then exits cleanly.
* Ctrl+C twice -> immediate stop: the current action is aborted at the next
                  checkpoint (every sleep/tap is a checkpoint).
* `python run.py stop`        -> writes the STOP file  = graceful stop.
* `python run.py stop --now`  -> STOP file containing "now" = immediate stop.
"""
from __future__ import annotations

import logging
import logging.handlers
import signal
import sys
import threading
import time
from pathlib import Path


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #
class BotError(Exception):
    """Base class for recoverable bot errors."""


class ADBError(BotError):
    """ADB command failed / device not reachable."""


class GemSpendBlocked(BotError):
    """A tap was refused because it could spend gems."""


class TemplateMissing(BotError):
    """A required template image has not been captured yet."""


class UnexpectedScreen(BotError):
    """The game is not on the screen the current step expected."""


class StopRequested(Exception):
    """Raised at a checkpoint when an immediate stop was requested.

    Deliberately NOT a BotError so recovery code never swallows it.
    """


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging(logs_dir: Path, verbose: bool = False) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)-10s %(message)s", "%Y-%m-%d %H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    console.setFormatter(fmt)
    root.addHandler(console)

    fileh = logging.handlers.RotatingFileHandler(
        logs_dir / "bot.log", maxBytes=5_000_000, backupCount=5, encoding="utf-8")
    fileh.setLevel(logging.DEBUG)
    fileh.setFormatter(fmt)
    root.addHandler(fileh)

    for noisy in ("urllib3", "httpx", "httpcore", "google_genai", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger("bot")


# --------------------------------------------------------------------------- #
# Stop token
# --------------------------------------------------------------------------- #
class StopToken:
    """Shared flag checked by every long-running step."""

    def __init__(self, stop_file: Path | None = None):
        self.stop_file = stop_file
        self._graceful = threading.Event()
        self._immediate = threading.Event()
        self._log = logging.getLogger("control")

    # -- requests ------------------------------------------------------------
    def request_graceful(self, reason: str = "") -> None:
        if not self._graceful.is_set():
            self._log.warning("Graceful stop requested%s - finishing the current action...",
                              f" ({reason})" if reason else "")
        self._graceful.set()

    def request_immediate(self, reason: str = "") -> None:
        if not self._immediate.is_set():
            self._log.warning("Immediate stop requested%s.", f" ({reason})" if reason else "")
        self._graceful.set()
        self._immediate.set()

    # -- queries -------------------------------------------------------------
    def _poll_file(self) -> None:
        if self.stop_file and self.stop_file.exists():
            try:
                content = self.stop_file.read_text(encoding="utf-8").strip().lower()
            except OSError:
                content = ""
            if content == "now":
                self.request_immediate("STOP file")
            else:
                self.request_graceful("STOP file")

    @property
    def graceful(self) -> bool:
        self._poll_file()
        return self._graceful.is_set()

    @property
    def immediate(self) -> bool:
        self._poll_file()
        return self._immediate.is_set()

    def check(self) -> None:
        """Checkpoint: raise StopRequested if an immediate stop was requested."""
        if self.immediate:
            raise StopRequested()

    def sleep(self, seconds: float) -> None:
        """Interruptible sleep (wakes up for immediate stops)."""
        end = time.monotonic() + max(0.0, seconds)
        while True:
            self.check()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            self._immediate.wait(min(remaining, 0.5))

    def clear_stop_file(self) -> None:
        if self.stop_file and self.stop_file.exists():
            try:
                self.stop_file.unlink()
            except OSError:
                pass

    # -- signals -------------------------------------------------------------
    def install_signal_handlers(self) -> None:
        def handler(signum, frame):  # noqa: ARG001
            if self._graceful.is_set():
                self.request_immediate("second Ctrl+C")
            else:
                self.request_graceful("Ctrl+C - press again to stop immediately")
        signal.signal(signal.SIGINT, handler)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, lambda s, f: self.request_immediate("SIGTERM"))
