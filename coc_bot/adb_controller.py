"""
adb_controller.py - talks to BlueStacks through Android Debug Bridge.

Responsibilities: find the adb executable, connect to the emulator, take
screenshots (as OpenCV BGR images), send taps/swipes/key events, and start or
stop the game. Nothing in here knows about Clash of Clans screens.

`FakeController` replays image files instead of a device; it powers the
offline tests and `--replay` debugging.
"""
from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from control import ADBError

log = logging.getLogger("adb")

# Places where an adb binary is commonly found (BlueStacks ships its own).
_WINDOWS_ADB_CANDIDATES = [
    r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
    r"C:\Program Files\BlueStacks\HD-Adb.exe",
    r"C:\Program Files (x86)\BlueStacks\HD-Adb.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe"),
    r"C:\platform-tools\adb.exe",
]
_MAC_ADB_CANDIDATES = [
    "/Applications/BlueStacks.app/Contents/MacOS/hd-adb",
    os.path.expanduser("~/Library/Android/sdk/platform-tools/adb"),
    "/opt/homebrew/bin/adb",
    "/usr/local/bin/adb",
]
_LINUX_ADB_CANDIDATES = [
    os.path.expanduser("~/Android/Sdk/platform-tools/adb"),
    "/usr/bin/adb",
]


def find_adb(explicit: str = "") -> str | None:
    """Return the path of a usable adb executable, or None."""
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    found = shutil.which("adb")
    if found:
        return found
    system = platform.system()
    candidates = (_WINDOWS_ADB_CANDIDATES if system == "Windows"
                  else _MAC_ADB_CANDIDATES if system == "Darwin" else _LINUX_ADB_CANDIDATES)
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


@dataclass
class TapRecord:
    x: int
    y: int
    duration_ms: int
    label: str
    t: float = field(default_factory=time.time)


class ADBController:
    """Thin, defensive wrapper around the adb command line."""

    def __init__(self, serial: str, adb_path: str = "", timeout_s: float = 20.0,
                 connect_retries: int = 3, dry_run: bool = False):
        self.serial = serial
        self.timeout_s = timeout_s
        self.connect_retries = connect_retries
        self.dry_run = dry_run
        self.taps: list[TapRecord] = []        # history (always recorded, handy in dry-run)
        adb = find_adb(adb_path)
        if not adb:
            raise ADBError(
                "adb executable not found. Install Android platform-tools or set "
                "cfg.adb.adb_path to BlueStacks' HD-Adb.exe (run `python run.py check-env`).")
        self.adb = adb
        self._size: tuple[int, int] | None = None

    # ------------------------------------------------------------------ raw
    def _run(self, *args: str, binary: bool = False, timeout: float | None = None,
             use_serial: bool = True, check: bool = True):
        cmd = [self.adb]
        if use_serial and self.serial:
            cmd += ["-s", self.serial]
        cmd += list(args)
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=timeout or self.timeout_s)
        except subprocess.TimeoutExpired as e:
            raise ADBError(f"adb timed out: {' '.join(args)}") from e
        except OSError as e:
            raise ADBError(f"could not run adb ({self.adb}): {e}") from e
        if check and res.returncode != 0:
            err = res.stderr.decode(errors="replace").strip()
            raise ADBError(f"adb {' '.join(args)} failed ({res.returncode}): {err}")
        return res.stdout if binary else res.stdout.decode(errors="replace")

    def shell(self, command: str, timeout: float | None = None) -> str:
        return self._run("shell", command, timeout=timeout)

    # ------------------------------------------------------------ connection
    def devices(self) -> list[tuple[str, str]]:
        out = self._run("devices", use_serial=False)
        rows = []
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2:
                rows.append((parts[0], parts[1]))
        return rows

    def is_connected(self) -> bool:
        try:
            return any(s == self.serial and st == "device" for s, st in self.devices())
        except ADBError:
            return False

    def connect(self) -> None:
        """Connect (network serials) and verify the device answers."""
        last = ""
        for attempt in range(1, self.connect_retries + 1):
            if ":" in self.serial:
                try:
                    out = self._run("connect", self.serial, use_serial=False, check=False)
                    last = out.strip()
                    log.debug("adb connect %s -> %s", self.serial, last)
                except ADBError as e:
                    last = str(e)
            if self.is_connected():
                try:
                    self.shell("echo ok", timeout=10)
                    log.info("ADB connected to %s", self.serial)
                    return
                except ADBError as e:
                    last = str(e)
            log.warning("ADB connect attempt %d/%d failed: %s", attempt, self.connect_retries, last)
            if attempt == 2:
                # A stale server is the most common cause; restart it once.
                self._run("kill-server", use_serial=False, check=False)
                self._run("start-server", use_serial=False, check=False)
            time.sleep(2 * attempt)
        raise ADBError(
            f"Cannot reach {self.serial}. Is BlueStacks running with ADB enabled "
            f"(Settings -> Advanced -> Android Debug Bridge)? Last message: {last}")

    def ensure_connected(self) -> None:
        if not self.is_connected():
            self.connect()

    # ----------------------------------------------------------- screenshots
    def screenshot(self) -> np.ndarray:
        """Return the current screen as a BGR numpy array."""
        data = b""
        try:
            data = self._run("exec-out", "screencap", "-p", binary=True)
        except ADBError as e:
            log.debug("exec-out screencap failed (%s); trying file fallback", e)
        img = _decode_png(data)
        if img is None:
            # Fallback for adb builds that mangle binary stdout.
            self.shell("screencap -p /sdcard/__cocbot.png")
            tmp = Path(os.environ.get("TEMP", "/tmp")) / "__cocbot.png"
            self._run("pull", "/sdcard/__cocbot.png", str(tmp))
            img = cv2.imread(str(tmp), cv2.IMREAD_COLOR)
        if img is None:
            raise ADBError("screenshot could not be decoded")
        self._size = (img.shape[1], img.shape[0])
        return img

    def screen_size(self) -> tuple[int, int]:
        if self._size is None:
            self.screenshot()
        assert self._size is not None
        return self._size

    # ----------------------------------------------------------------- input
    def tap(self, x: int, y: int, duration_ms: int = 60, label: str = "") -> None:
        x, y = int(round(x)), int(round(y))
        self.taps.append(TapRecord(x, y, duration_ms, label))
        if self.dry_run:
            log.info("[dry-run] tap %-22s (%d, %d)", label, x, y)
            return
        log.debug("tap %s (%d, %d) %dms", label, x, y, duration_ms)
        # A zero-length swipe with a duration behaves like a finger press of that length.
        self.shell(f"input swipe {x} {y} {x} {y} {int(duration_ms)}")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300, label: str = "") -> None:
        if self.dry_run:
            log.info("[dry-run] swipe %s (%d,%d)->(%d,%d)", label, x1, y1, x2, y2)
            return
        self.shell(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(duration_ms)}")

    def keyevent(self, code: int | str) -> None:
        if self.dry_run:
            log.info("[dry-run] keyevent %s", code)
            return
        self.shell(f"input keyevent {code}")

    def back(self) -> None:
        self.keyevent(4)

    # ------------------------------------------------------------------- app
    def is_app_installed(self, package: str) -> bool:
        return f"package:{package}" in self.shell(f"pm list packages {package}")

    def foreground_package(self) -> str:
        out = self.shell("dumpsys window | grep -E 'mCurrentFocus|mFocusedApp'", timeout=15)
        for token in out.replace("}", " ").split():
            if "/" in token and "." in token:
                return token.split("/")[0]
        return ""

    def start_app(self, package: str) -> None:
        if self.dry_run:
            log.info("[dry-run] start %s", package)
            return
        self.shell(f"monkey -p {package} -c android.intent.category.LAUNCHER 1")

    def stop_app(self, package: str) -> None:
        if self.dry_run:
            log.info("[dry-run] stop %s", package)
            return
        self.shell(f"am force-stop {package}")


def _decode_png(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    # Some Windows adb builds convert \n -> \r\n in binary output.
    for candidate in (data, data.replace(b"\r\n", b"\n")):
        arr = np.frombuffer(candidate, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    return None


class FakeController:
    """Stand-in for ADBController that serves screenshots from files/arrays.

    Every `screenshot()` returns the next image (the last one repeats).
    Taps are recorded, never sent anywhere.
    """

    def __init__(self, images: list, serial: str = "fake"):
        self.serial = serial
        self.dry_run = True
        self.taps: list[TapRecord] = []
        self._images = [cv2.imread(str(i)) if isinstance(i, (str, Path)) else i for i in images]
        if not self._images or any(i is None for i in self._images):
            raise ValueError("FakeController needs readable images")
        self._idx = 0
        self.keys: list = []
        self.app_events: list[str] = []

    def push(self, img: np.ndarray) -> None:
        self._images.append(img)

    def connect(self) -> None: ...
    def ensure_connected(self) -> None: ...
    def is_connected(self) -> bool: return True

    def screenshot(self) -> np.ndarray:
        img = self._images[min(self._idx, len(self._images) - 1)]
        self._idx += 1
        return img.copy()

    def screen_size(self) -> tuple[int, int]:
        h, w = self._images[0].shape[:2]
        return w, h

    def tap(self, x, y, duration_ms=60, label=""):
        self.taps.append(TapRecord(int(x), int(y), duration_ms, label))

    def swipe(self, *a, **k): ...
    def keyevent(self, code): self.keys.append(code)
    def back(self): self.keyevent(4)
    def is_app_installed(self, package): return True
    def foreground_package(self): return "com.supercell.clashofclans"
    def start_app(self, package): self.app_events.append("start")
    def stop_app(self, package): self.app_events.append("stop")
