"""
env_check.py - verifies (and optionally fixes) everything the bot needs.

    python run.py check-env            # report only
    python run.py check-env --install  # also pip-install missing Python packages

Checks: Python >= 3.10, Python packages, BlueStacks installation + its ADB
setting/port (read from bluestacks.conf), an adb executable, the ADB
connection, Clash of Clans being installed, the screen resolution, and the
AI API key environment variable.
"""
from __future__ import annotations

import importlib
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from config import Config

LINKS = {
    "python": "https://www.python.org/downloads/",
    "bluestacks": "https://www.bluestacks.com/download.html",
    "platform-tools": "https://developer.android.com/tools/releases/platform-tools",
    "gemini-key": "https://aistudio.google.com/apikey",
    "tesseract": "https://github.com/UB-Mannheim/tesseract/wiki",
}

# import name -> pip name, required?
PACKAGES = [
    ("cv2", "opencv-python", True),
    ("numpy", "numpy", True),
    ("requests", "requests", True),
    ("google.genai", "google-genai", False),
    ("pytesseract", "pytesseract", False),
    ("pytest", "pytest", False),
]

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"


def _p(tag: str, msg: str) -> None:
    print(f"{tag} {msg}")


# --------------------------------------------------------------------------- #
def check_python() -> bool:
    v = sys.version_info
    if v >= (3, 10):
        _p(OK, f"Python {v.major}.{v.minor}.{v.micro} ({sys.executable})")
        return True
    _p(FAIL, f"Python {v.major}.{v.minor} is too old - install 3.10+ from {LINKS['python']}")
    return False


def check_packages(install: bool, assume_yes: bool) -> bool:
    missing_req, missing_opt = [], []
    for mod, pip_name, required in PACKAGES:
        try:
            importlib.import_module(mod)
            _p(OK, f"package {pip_name}")
        except ImportError:
            (missing_req if required else missing_opt).append(pip_name)
            _p(FAIL if required else WARN, f"package {pip_name} missing{'' if required else ' (optional)'}")
    to_install = missing_req + [p for p in missing_opt if p != "pytesseract"]
    if to_install and install:
        if assume_yes or input(f"Install {', '.join(to_install)} with pip? [Y/n] ").strip().lower() != "n":
            cmd = [sys.executable, "-m", "pip", "install", *to_install]
            print("  $", " ".join(cmd))
            r = subprocess.run(cmd)
            if r.returncode == 0:
                _p(OK, "packages installed - re-run check-env to confirm")
                return True
            _p(FAIL, "pip install failed (see output above)")
            return False
    elif to_install:
        print(f"       -> run: python run.py check-env --install   (or: pip install {' '.join(to_install)})")
    if "pytesseract" in missing_opt:
        print(f"       (pytesseract is optional; it also needs the Tesseract program: {LINKS['tesseract']})")
    return not missing_req


# --------------------------------------------------------------------------- #
def _windows_bluestacks() -> tuple[Path | None, Path | None]:
    install_dir = data_dir = None
    try:
        import winreg  # type: ignore
        for key in (r"SOFTWARE\BlueStacks_nxt", r"SOFTWARE\BlueStacks"):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                    install_dir = Path(winreg.QueryValueEx(k, "InstallDir")[0])
                    try:
                        data_dir = Path(winreg.QueryValueEx(k, "UserDefinedDir")[0])
                    except OSError:
                        pass
                    break
            except OSError:
                continue
    except ImportError:
        pass
    for p in (r"C:\Program Files\BlueStacks_nxt", r"C:\Program Files\BlueStacks"):
        if install_dir is None and Path(p).exists():
            install_dir = Path(p)
    for p in (r"C:\ProgramData\BlueStacks_nxt", r"C:\ProgramData\BlueStacks"):
        if data_dir is None and Path(p).exists():
            data_dir = Path(p)
    return install_dir, data_dir


def find_bluestacks() -> tuple[Path | None, Path | None]:
    """(install dir, bluestacks.conf path)."""
    system = platform.system()
    if system == "Windows":
        inst, data = _windows_bluestacks()
        conf = data / "bluestacks.conf" if data and (data / "bluestacks.conf").exists() else None
        return inst, conf
    if system == "Darwin":
        inst = Path("/Applications/BlueStacks.app")
        confs = [Path("/Users/Shared/Library/Application Support/BlueStacks/bluestacks.conf"),
                 Path.home() / "Library/Application Support/BlueStacks/bluestacks.conf"]
        conf = next((c for c in confs if c.exists()), None)
        return (inst if inst.exists() else None), conf
    return None, None


def parse_bluestacks_conf(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    adb_enabled = re.search(r'bst\.enable_adb_access="(\d)"', text)
    ports = {}
    for inst, port in re.findall(r'bst\.instance\.([^.\s]+)\.(?:status\.)?adb_port="(\d+)"', text):
        ports[inst] = int(port)
    return {"adb_enabled": adb_enabled.group(1) == "1" if adb_enabled else None, "ports": ports}


def check_bluestacks() -> list[int]:
    system = platform.system()
    if system not in ("Windows", "Darwin"):
        _p(WARN, f"BlueStacks is not available for {system}. Run the bot on the Windows/macOS machine "
                 f"that runs BlueStacks (any Android device reachable over adb also works).")
        return []
    inst, conf = find_bluestacks()
    if not inst:
        _p(FAIL, "BlueStacks not found.")
        print(f"""       Install it:
         1. Download BlueStacks 5 (Windows) or BlueStacks Air (Mac) from {LINKS['bluestacks']}
         2. Run the installer, start BlueStacks, sign in to Google Play.
         3. Install Clash of Clans from the Play Store and log in to your village.
         4. Re-run: python run.py check-env""")
        return []
    _p(OK, f"BlueStacks installed at {inst}")
    if not conf:
        _p(WARN, "bluestacks.conf not found - can't read the ADB port automatically")
        return []
    info = parse_bluestacks_conf(conf)
    if info["adb_enabled"] is False:
        _p(FAIL, "ADB is DISABLED in BlueStacks.")
        print("""       Enable it: BlueStacks -> Settings (gear icon) -> Advanced ->
         turn ON 'Android Debug Bridge (ADB)' -> Save changes -> restart BlueStacks.
         The same page shows the address to use, e.g. 127.0.0.1:5555.""")
    elif info["adb_enabled"]:
        _p(OK, "ADB access is enabled in BlueStacks")
    for inst_name, port in info["ports"].items():
        print(f"       instance {inst_name}: adb port {port} -> serial 127.0.0.1:{port}")
    return sorted(set(info["ports"].values()))


def check_adb(cfg: Config, ports: list[int]) -> bool:
    try:
        from adb_controller import ADBController, find_adb
    except ImportError as e:
        _p(FAIL, f"cannot load the ADB helper ({e}) - install the Python packages first "
                 f"(python run.py check-env --install)")
        return False
    adb = find_adb(cfg.adb.adb_path)
    if not adb:
        _p(FAIL, "adb not found.")
        print(f"""       Either:
         a) use BlueStacks' own adb: set cfg.adb.adb_path = r"C:\\Program Files\\BlueStacks_nxt\\HD-Adb.exe"
            in config.py, or
         b) install Android platform-tools from {LINKS['platform-tools']}, unzip it (e.g. C:\\platform-tools)
            and add that folder to your PATH.""")
        return False
    try:
        ver = subprocess.run([adb, "version"], capture_output=True, text=True, timeout=10).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        ver = "?"
    _p(OK, f"adb: {adb} ({ver})")

    serials = [cfg.adb.serial] + [f"127.0.0.1:{p}" for p in ports if f"127.0.0.1:{p}" != cfg.adb.serial]
    for serial in serials:
        try:
            ctrl = ADBController(serial, adb, timeout_s=15, connect_retries=1)
            ctrl.connect()
        except Exception as e:  # noqa: BLE001
            _p(WARN, f"cannot connect to {serial}: {e}")
            continue
        _p(OK, f"connected to {serial}" + ("" if serial == cfg.adb.serial
                                         else f"  -> set cfg.adb.serial = \"{serial}\" in config.py"))
        try:
            devs = ctrl.devices()
            print("       adb devices:", ", ".join(f"{s} ({st})" for s, st in devs))
            if ctrl.is_app_installed(cfg.adb.package):
                _p(OK, "Clash of Clans is installed")
            else:
                _p(FAIL, f"{cfg.adb.package} not installed in this emulator instance")
            img = ctrl.screenshot()
            h, w = img.shape[:2]
            ratio = w / h
            tag = OK if abs(ratio - 16 / 9) < 0.02 and w >= 1280 else WARN
            _p(tag, f"screenshot works: {w}x{h}"
               + ("" if tag == OK else "  (recommended: landscape 16:9, 1600x900 or 1920x1080 - "
                                       "BlueStacks Settings -> Display)"))
        except Exception as e:  # noqa: BLE001
            _p(FAIL, f"device check failed: {e}")
            return False
        return True
    print("""       To connect:
         1. Start BlueStacks and open the instance with Clash of Clans.
         2. Settings -> Advanced -> enable 'Android Debug Bridge (ADB)'; note the address shown.
         3. Run:  adb connect 127.0.0.1:5555   (use your port)  then  adb devices
            You should see '127.0.0.1:5555   device'. If it says 'unauthorized' or 'offline',
            restart BlueStacks and run `adb kill-server` then try again.""")
    return False


def check_ai(cfg: Config) -> None:
    if os.environ.get(cfg.ai.api_key_env):
        _p(OK, f"{cfg.ai.api_key_env} is set (AI planner enabled, model {cfg.ai.model})")
    else:
        _p(WARN, f"{cfg.ai.api_key_env} not set - AI features off, the heuristic planner is used.")
        print(f"""       Get a key at {LINKS['gemini-key']} and set it:
         Windows (PowerShell):  setx {cfg.ai.api_key_env} "your-key"   (then open a NEW terminal)
         macOS/Linux:           export {cfg.ai.api_key_env}="your-key"  (add to ~/.zshrc / ~/.bashrc)""")


def run_checks(cfg: Config, install: bool = False, assume_yes: bool = False) -> bool:
    print(f"\n=== Environment check ({platform.system()} {platform.release()}) ===\n")
    ok = check_python()
    ok &= check_packages(install, assume_yes)
    ports = check_bluestacks()
    ok &= check_adb(cfg, ports)
    check_ai(cfg)
    problems = cfg.validate()
    for p in problems:
        _p(FAIL, f"config.py: {p}")
    ok &= not problems
    print("\nResult:", "ready for `python run.py test adb`" if ok else "fix the [FAIL] items above")
    return ok
