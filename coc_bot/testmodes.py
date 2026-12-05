"""
testmodes.py - verify each part on its own before running the full bot.

    1. python run.py test adb                 screenshot + tap round-trip
    2. python run.py test vision              screen state, template scores, number reading
       python run.py test loot                (alias, best on the scouting screen)
    3. python run.py test gem                 gem guard self-test + scan of the current screen
    4. python run.py test upgrade             upgrade flow, confirm tap SIMULATED (add --commit for real)
       python run.py test train               training flow, taps SIMULATED (add --commit for real)
    5. python run.py test attack              AI/heuristic plan for the scouted base, drawn, no taps
       python run.py test attack --execute    ...and really deploy (you must be scouting a base)
    6. python run.py test loop                one full cycle: train/upgrade -> search -> attack -> home

Add `--image path.png` to tests 2, 3 and 5 to run them on a saved screenshot
instead of the live emulator. Results are written to logs/tests/.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from adb_controller import FakeController
from bot import Bot, Context, build_context
from config import Config
from control import GemSpendBlocked
from geometry import MapGeometry
from searcher import Thresholds, loot_qualifies
from vision import GameState, Screen

log = logging.getLogger("test")

PASS, FAIL, INFO = "PASS", "FAIL", "INFO"


def _out(cfg: Config) -> Path:
    p = cfg.paths.logs_dir / "tests"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _report(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}")


def _ctx(cfg: Config, image: str | None) -> Context:
    ctrl = FakeController([image]) if image else None
    return build_context(cfg, ctrl=ctrl)


# --------------------------------------------------------------------------- #
# 1. ADB
# --------------------------------------------------------------------------- #
def test_adb(cfg: Config, tap: str | None = None) -> bool:
    ctx = build_context(cfg)
    out = _out(cfg)
    times = []
    img = None
    for _ in range(3):
        t = time.perf_counter()
        img = ctx.ctrl.screenshot()
        times.append(time.perf_counter() - t)
    assert img is not None
    cv2.imwrite(str(out / "adb_screen.png"), img)
    h, w = img.shape[:2]
    _report(PASS, f"screenshot {w}x{h}, avg {sum(times) / len(times) * 1000:.0f} ms -> {out / 'adb_screen.png'}")
    if abs(w / h - 16 / 9) > 0.02:
        _report(INFO, "aspect ratio is not 16:9 - default regions assume 16:9; calibrate carefully")

    nx, ny = (0.5, 0.5)
    if tap:
        nx, ny = (float(v) for v in tap.split(","))
    ans = input(f"Tap test: tap at ({nx:.2f}, {ny:.2f}) of the screen (in the home village this just selects "
                f"whatever is there). Proceed? [y/N] ").strip().lower()
    if ans != "y":
        _report(INFO, "tap test skipped")
        return True
    before = ctx.ctrl.screenshot()
    ctx.actions.context = "test"
    ctx.actions.tap_norm(nx, ny, "test tap")
    time.sleep(1.2)
    after = ctx.ctrl.screenshot()
    diff = float(np.mean(cv2.absdiff(before, after)))
    cv2.imwrite(str(out / "adb_after_tap.png"), after)
    if diff > 1.0:
        _report(PASS, f"tap registered (screen changed, mean diff {diff:.1f})")
        return True
    _report(INFO, f"screen barely changed (diff {diff:.2f}) - the tap may have hit nothing; "
                  f"compare adb_screen.png and adb_after_tap.png")
    return True


# --------------------------------------------------------------------------- #
# 2. Vision / loot
# --------------------------------------------------------------------------- #
def _dump_read(ctx: Context, screen: Screen, region: str, font: str, out: Path) -> None:
    crop = screen.crop(ctx.vision.region(region))[0]
    r = ctx.digits.read(crop, font)
    mask = ctx.digits.binarize(crop, font)
    big = lambda im: cv2.resize(im, (im.shape[1] * 3, im.shape[0] * 3), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    cv2.imwrite(str(out / f"read_{region}.png"), np.hstack([big(crop), cv2.cvtColor(big(mask), cv2.COLOR_GRAY2BGR)]))
    detail = " ".join(f"{c.best}({c.score:.2f}{'|' + ''.join(c.alternatives) if c.alternatives else ''})"
                      for c in r.chars)
    tag = PASS if r.chars and not r.ambiguous else (INFO if r.chars else FAIL)
    lb = r.lower_bound
    print(f"[{tag}] {region:<14} font={font:<8} '{r.text}'"
          f"{' AMBIGUOUS lower_bound=' + str(lb) if r.ambiguous and r.chars else ''} {r.reason}")
    if detail:
        print(f"         glyphs: {detail}")


def test_vision(cfg: Config, image: str | None = None) -> bool:
    ctx = _ctx(cfg, image)
    out = _out(cfg)
    screen = ctx.actions.screen()
    state, m = ctx.vision.detect_state(screen)
    _report(INFO, f"screen {screen.w}x{screen.h}, detected state: {state.value}"
                  + (f" (via {m.name} {m.score:.2f})" if m else ""))
    hits = []
    for name in ctx.vision.templates.names():
        b = ctx.vision.best(screen, name)
        if b and b.score >= ctx.vision._threshold(name, None):
            hits.append(b)
    print("         matching templates:", ", ".join(f"{h.name}({h.score:.2f})" for h in hits) or "none")

    if state == GameState.SCOUTING or image:
        for res in ("gold", "elixir", "dark"):
            _dump_read(ctx, screen, f"loot_{res}", "loot", out)
        loot = ctx.searcher.read_loot(screen)
        th = Thresholds(cfg.search.min_gold, cfg.search.min_elixir, cfg.search.min_dark, cfg.search.min_total)
        ok, why = loot_qualifies(loot, th, cfg.search.match_mode, cfg.search.dark_weight)
        _report(INFO, f"loot: {loot} -> {'WOULD ATTACK' if ok else 'would press Next'} ({why})")
    if state == GameState.HOME or image:
        for res in ("gold", "elixir", "dark"):
            _dump_read(ctx, screen, f"home_{res}", "home", out)
        _dump_read(ctx, screen, "builders", "builder", out)
    regions = {k: tuple(v) for k, v in ctx.vision.calib["regions"].items() if k != "builder_row_cost"}
    cv2.imwrite(str(out / "vision.png"), ctx.vision.annotate(screen, hits, regions=regions))
    _report(INFO, f"annotated screenshot + per-number crops/masks in {out}")
    return True


# --------------------------------------------------------------------------- #
# 3. Gem guard
# --------------------------------------------------------------------------- #
def test_gem(cfg: Config, image: str | None = None) -> bool:
    ctx = _ctx(cfg, image)
    ok = True
    guard = ctx.guard
    if not guard.available:
        _report(FAIL, "no gem_icon template - capture it: python run.py templates capture gem_icon")
        return False
    _report(PASS, f"gem_icon template present ({len(ctx.vision.templates.files('gem_icon'))} variant(s))")

    # Self-test: paste the gem template onto a blank image -> must be blocked.
    tpl = ctx.vision.templates.images("gem_icon", ctx.ctrl.screen_size()[0])[0]
    w, h = ctx.ctrl.screen_size()
    canvas = np.full((h, w, 3), 90, np.uint8)
    y0, x0 = h // 2, w // 2
    canvas[y0:y0 + tpl.shape[0], x0:x0 + tpl.shape[1]] = tpl
    synth = Screen(canvas)
    region = (x0 / w - 0.03, y0 / h - 0.03, (x0 + tpl.shape[1]) / w + 0.03, (y0 + tpl.shape[0]) / h + 0.03)
    try:
        guard.assert_safe(synth, region, "self-test gem button")
        _report(FAIL, "synthetic gem button was NOT blocked")
        ok = False
    except GemSpendBlocked:
        _report(PASS, "synthetic gem button is blocked")
    try:
        guard.assert_safe(Screen(np.full((h, w, 3), 90, np.uint8)), region, "self-test plain button")
        _report(PASS, "plain button without gem is allowed")
    except GemSpendBlocked as e:
        _report(FAIL, f"plain button was blocked: {e}")
        ok = False

    # Forbidden regions (home context): taps there must be refused.
    ctx.actions.context = "home"
    ctx.ctrl.dry_run = True
    for name, r in ctx.vision.calib.get("forbidden_regions", {}).get("home", {}).items():
        cx, cy = (r[0] + r[2]) / 2 * w, (r[1] + r[3]) / 2 * h
        try:
            ctx.actions.tap(cx, cy, f"forbidden {name}", jitter=0, delay=0)
            _report(FAIL, f"tap in forbidden region '{name}' was allowed")
            ok = False
        except GemSpendBlocked:
            _report(PASS, f"tap in forbidden region '{name}' refused")

    # Live screen scan.
    screen = ctx.actions.screen()
    icons = guard.gem_icons(screen)
    dialog = guard.gem_dialog(screen)
    _report(INFO, f"current screen: {len(icons)} gem icon(s)"
                  + (f" at {[i.center for i in icons][:6]}" if icons else "")
                  + (", gem dialog visible" if dialog else ""))
    cv2.imwrite(str(_out(cfg) / "gem_scan.png"), ctx.vision.annotate(screen, icons + ([dialog] if dialog else [])))
    if icons:
        ctx.actions.simulate_spend = True
        m = icons[0]
        try:
            ctx.actions.confirm_tap(*m.center, (m.x / w - 0.02, m.y / h - 0.02, (m.x + m.w) / w + 0.02,
                                                (m.y + m.h) / h + 0.02), "live gem button")
            _report(FAIL, "a live gem button passed the guard")
            ok = False
        except GemSpendBlocked:
            _report(PASS, "live gem button on screen is blocked")
    print("\nGem guard", "PASSED" if ok else "FAILED")
    return ok


# --------------------------------------------------------------------------- #
# 4. Upgrade / training
# --------------------------------------------------------------------------- #
def test_upgrade(cfg: Config, commit: bool = False) -> bool:
    cfg.upgrade.max_upgrades_per_cycle = 1
    ctx = build_context(cfg)
    ctx.actions.simulate_spend = not commit
    if not ctx.recovery.ensure_home(60):
        _report(FAIL, "could not reach the home village")
        return False
    res = ctx.upgrader.run()
    _report(PASS if res.started else INFO, f"upgrades: {res.started or 'none'} ({res.reason})")
    ctx.recovery.ensure_home(30)
    return True


def test_train(cfg: Config, commit: bool = False) -> bool:
    ctx = build_context(cfg)
    ctx.actions.simulate_spend = not commit
    if not ctx.recovery.ensure_home(60):
        _report(FAIL, "could not reach the home village")
        return False
    comp = ctx.trainer.comp
    _report(INFO, f"TH{cfg.army.town_hall} composition ({comp.note}): troops {comp.troops}, "
                  f"spells {comp.spells}, siege {comp.siege}, filler {comp.filler_troop}")
    res = ctx.trainer.run()
    _report(INFO, f"queued {res.queued or 'nothing'}; army fill before: "
                  f"{'?' if res.army_fill is None else f'{res.army_fill:.0%}'} {res.reason}")
    ctx.recovery.ensure_home(30)
    return True


# --------------------------------------------------------------------------- #
# 5. Attack planner
# --------------------------------------------------------------------------- #
def test_attack(cfg: Config, image: str | None = None, execute: bool = False) -> bool:
    ctx = _ctx(cfg, image)
    out = _out(cfg)
    screen = ctx.actions.screen()
    state, _ = ctx.vision.detect_state(screen)
    if state != GameState.SCOUTING and not image:
        _report(FAIL, f"open the scouting screen of a base first (current: {state.value})")
        return False
    att = ctx.attacker
    caps = ctx.trainer.capacities
    expected = att.expected_army(caps.get("troop"), caps.get("spell"))
    slots = att.detect_bar(screen, list(expected))
    _report(INFO, f"expected army: {expected}")
    _report(INFO, f"bar slots found by template: {sorted(slots)}; missing: "
                  f"{sorted(set(expected) - set(slots))}")
    t = time.perf_counter()
    plan = att.make_plan(screen, expected)
    _report(PASS, f"{plan.source} plan in {time.perf_counter() - t:.1f}s, main edge {plan.main_edge}: {plan.summary}")
    img = att.geometry.draw(screen.img)
    for i, step in enumerate(plan.steps):
        pts = att.step_points(step, screen.w, screen.h)
        color = (0, 0, 255) if step.kind == "spell" else (0, 255, 0) if step.kind == "troop" else (255, 0, 255)
        for x, y in set(pts):
            cv2.circle(img, (x, y), 5, color, -1)
        x, y = pts[0]
        cv2.putText(img, f"{i + 1}:{step.unit}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        print(f"   {i + 1:>2}. {step.kind:<5} {step.unit:<16} x{step.count:<3} "
              + (f"edge {step.edge} @{step.edge_position:.2f} spread {step.spread:.2f}" if step.edge
                 else f"target {tuple(round(v, 3) for v in step.target) if step.target else '-'}")
              + f" wait {step.delay_after_s:.1f}s {step.note}")
    for kind, x, y in plan.target_storages:
        px, py = screen.px(x, y)
        cv2.drawMarker(img, (px, py), (0, 215, 255), cv2.MARKER_STAR, 18, 2)
    cv2.imwrite(str(out / "attack_plan.png"), img)
    _report(INFO, f"plan drawn on {out / 'attack_plan.png'} (green troops, red spells, purple heroes/siege)")
    if execute and not image:
        if input("Really deploy this attack now? [y/N] ").strip().lower() == "y":
            report = att.run(screen, caps.get("troop"), caps.get("spell"))
            _report(PASS, f"attack done: deployed {report.deployed}, missing {report.missing_units}")
    return True


# --------------------------------------------------------------------------- #
# 6. Full loop
# --------------------------------------------------------------------------- #
def test_loop(cfg: Config) -> bool:
    cfg.loop.max_attacks = 1
    cfg.schedule.active_windows = []
    ctx = build_context(cfg)
    ctx.stop.install_signal_handlers()
    Bot(ctx).run()
    return True


def draw_plan_geometry(cfg: Config, image: str) -> Path:
    """Utility: draw the calibrated diamond on an image."""
    from config import load_calibration
    img = cv2.imread(image)
    calib = load_calibration(cfg.paths.calibration_file)
    out = _out(cfg) / "diamond_check.png"
    cv2.imwrite(str(out), MapGeometry(calib["diamond"]).draw(img))
    return out
