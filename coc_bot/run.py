#!/usr/bin/env python3
"""
run.py - the single entry point.

    python run.py start              start the bot          (Ctrl+C = stop after current action,
                                                             Ctrl+C twice = stop now)
    python run.py stop               ask a running bot to stop after the current action
    python run.py stop --now         ask a running bot to stop immediately

    python run.py check-env [--install]                     verify / install requirements
    python run.py templates [status|capture|verify|digits|grid] ...
    python run.py calibrate [REGION ...|diamond|show]
    python run.py test adb|vision|loot|gem|upgrade|train|attack|loop [options]

Common options: --dry-run (log taps, send none), --verbose, --th N (override town hall)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the bot's modules importable no matter where run.py is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import build_config  # noqa: E402
from control import ADBError, StopToken, setup_logging  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clash of Clans farming bot (BlueStacks + ADB)")
    p.add_argument("--verbose", "-v", action="store_true", help="debug logging on the console")
    p.add_argument("--dry-run", action="store_true", help="never send taps, only log them")
    p.add_argument("--th", type=int, help="override army.town_hall from config.py")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("start", help="start the bot")
    st = sub.add_parser("stop", help="stop a running bot")
    st.add_argument("--now", action="store_true", help="abort the current action")

    ce = sub.add_parser("check-env", help="check BlueStacks, adb, Python packages")
    ce.add_argument("--install", action="store_true", help="pip-install missing packages")
    ce.add_argument("--yes", action="store_true", help="don't ask before installing")

    tp = sub.add_parser("templates", help="capture / verify template images")
    tp.add_argument("action", nargs="?", default="guided",
                    choices=["guided", "status", "capture", "verify", "digits", "grid"])
    tp.add_argument("name", nargs="?", help="template name for `capture`")
    tp.add_argument("--variant", action="store_true", help="save as an additional variant")
    tp.add_argument("--box", help="X,Y,W,H pixel box instead of the GUI")
    tp.add_argument("--font", default="loot", help="digit font for `digits`")

    cal = sub.add_parser("calibrate", help="calibrate screen regions / attack diamond")
    cal.add_argument("what", nargs="*", help="region names, `diamond`, or `show` (default: all regions)")
    cal.add_argument("--corners", help="diamond corners x,y,x,y,x,y,x,y normalised (no GUI)")

    t = sub.add_parser("test", help="step-by-step tests")
    t.add_argument("which", choices=["adb", "vision", "loot", "gem", "upgrade", "train", "attack", "loop"])
    t.add_argument("--image", help="run on a saved screenshot instead of the emulator")
    t.add_argument("--tap", help="adb test: normalised x,y to tap (default 0.5,0.5)")
    t.add_argument("--commit", action="store_true", help="upgrade/train: really spend resources")
    t.add_argument("--execute", action="store_true", help="attack: really deploy troops")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg = build_config()
    if args.dry_run:
        cfg.dry_run = True
    if args.th:
        cfg.army.town_hall = args.th
    log = setup_logging(cfg.paths.logs_dir, args.verbose)

    problems = cfg.validate()
    if problems and args.cmd not in ("stop", "check-env"):
        for pr in problems:
            log.error("config.py: %s", pr)
        return 2

    if args.cmd == "stop":
        cfg.paths.stop_file.write_text("now" if args.now else "graceful", encoding="utf-8")
        print(f"Stop requested ({'immediate' if args.now else 'after the current action'}). "
              f"The bot will exit shortly.")
        return 0

    if args.cmd == "check-env":
        from env_check import run_checks
        return 0 if run_checks(cfg, args.install, args.yes) else 1

    try:
        if args.cmd == "start":
            from bot import Bot, build_context
            stop = StopToken(cfg.paths.stop_file)
            stop.clear_stop_file()
            stop.install_signal_handlers()
            ctx = build_context(cfg, stop)
            Bot(ctx).run()
            return 0

        if args.cmd in ("templates", "calibrate"):
            from adb_controller import ADBController
            from template_helper import TemplateHelper
            ctrl = ADBController(cfg.adb.serial, cfg.adb.adb_path, cfg.adb.command_timeout_s,
                                 cfg.adb.connect_retries, dry_run=True)
            ctrl.connect()
            h = TemplateHelper(cfg, ctrl)
            if args.cmd == "templates":
                if args.action == "status":
                    h.status()
                elif args.action == "capture":
                    if not args.name:
                        print("usage: python run.py templates capture NAME [--variant] [--box X,Y,W,H]")
                        return 2
                    box = tuple(int(v) for v in args.box.split(",")) if args.box else None
                    h.capture(args.name, args.variant, box)  # type: ignore[arg-type]
                elif args.action == "verify":
                    h.verify_all()
                elif args.action == "digits":
                    h.learn_digits(args.font)
                elif args.action == "grid":
                    h.grid()
                else:
                    h.guided()
            else:
                what = args.what
                if what == ["diamond"]:
                    corners = None
                    if args.corners:
                        v = [float(x) for x in args.corners.split(",")]
                        corners = [(v[i], v[i + 1]) for i in range(0, 8, 2)]
                    h.calibrate_diamond(corners)
                elif what == ["show"]:
                    h.show_regions()
                else:
                    h.calibrate_regions(what or None)
            return 0

        if args.cmd == "test":
            import testmodes as tm
            w = args.which
            if w == "adb":
                ok = tm.test_adb(cfg, args.tap)
            elif w in ("vision", "loot"):
                ok = tm.test_vision(cfg, args.image)
            elif w == "gem":
                ok = tm.test_gem(cfg, args.image)
            elif w == "upgrade":
                ok = tm.test_upgrade(cfg, args.commit)
            elif w == "train":
                ok = tm.test_train(cfg, args.commit)
            elif w == "attack":
                ok = tm.test_attack(cfg, args.image, args.execute)
            else:
                ok = tm.test_loop(cfg)
            return 0 if ok else 1
    except ADBError as e:
        log.error("%s\nRun `python run.py check-env` for help.", e)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
