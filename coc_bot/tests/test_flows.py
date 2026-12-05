"""End-to-end flows on synthetic screens with a scripted fake device."""
import pytest

from actions import Actions
from adb_controller import FakeController
from attack import AttackExecutor
from conftest import H, W, background, patch, put, region_px, render_text
from config import load_calibration
from control import StopToken
from digits import DigitReader
from gem_guard import GemGuard
from human import Humanizer
from readers import NumberReader
from recovery import Recovery
from searcher import Searcher
from vision import TemplateLibrary, Vision


class Scripted(FakeController):
    """Screen = screen_fn(number of taps so far)."""

    def __init__(self, screen_fn):
        self.fn = screen_fn
        super().__init__([screen_fn(0)])

    def screenshot(self):
        return self.fn(len(self.taps)).copy()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(StopToken, "sleep", lambda self, s: self.check())


def build(cfg, ctrl):
    calib = load_calibration(cfg.paths.calibration_file)
    lib = TemplateLibrary(cfg.paths.templates_dir)
    vision = Vision(lib, calib)
    actions = Actions(ctrl, vision, Humanizer(cfg.human), GemGuard(vision, cfg.safety), StopToken())
    digits = DigitReader(cfg.paths.templates_dir / "digits", calib["fonts"])
    return lib, vision, actions, digits


BTN = {"home_attack_button": (1, 40, 820), "find_match": (2, 300, 600), "next_button": (3, 1400, 760),
       "return_home": (4, 700, 700), "end_battle": (5, 40, 760)}


def with_button(img, name):
    seed, x, y = BTN[name]
    put(img, patch(seed), x, y)
    return img


def loot_screen(gold, elixir, dark, seed=0):
    img = with_button(background(seed), "next_button")
    img = with_button(img, "end_battle")
    calib = load_calibration.__wrapped__ if hasattr(load_calibration, "__wrapped__") else None  # noqa: F841
    from config import DEFAULT_CALIBRATION
    for key, val in (("loot_gold", gold), ("loot_elixir", elixir), ("loot_dark", dark)):
        x1, y1, _, _ = region_px(DEFAULT_CALIBRATION["regions"][key])
        render_text(img, str(val), x1 + 6, y1 + 30)
    return img


def save_buttons(lib):
    for name, (seed, *_xy) in BTN.items():
        lib.save(name, patch(seed), W, H)


def learn_loot_font(digits, vision):
    from vision import Screen
    for text in ("12345", "67890"):
        s = Screen(loot_screen(int(text), 1, 1))
        crop = s.crop(vision.region("loot_gold"))[0]
        digits.learn(crop, "loot", text)


def test_search_skips_poor_base_and_attacks_rich_one(cfg):
    screens = [with_button(background(), "home_attack_button"),
               with_button(background(), "find_match"),
               loot_screen(100000, 50000, 100, seed=2),
               loot_screen(900000, 800000, 5000, seed=3)]
    ctrl = Scripted(lambda n: screens[min(n, 3)])
    lib, vision, actions, digits = build(cfg, ctrl)
    save_buttons(lib)
    learn_loot_font(digits, vision)
    reader = NumberReader(actions, digits, None, attempts=2)
    cfg.search.match_mode = "total"
    cfg.search.min_total = 600_000
    out = Searcher(actions, reader, cfg).search(own_gold=2_000_000)
    assert out.found, out
    assert out.searches == 2
    assert (out.loot.gold, out.loot.elixir, out.loot.dark) == (900000, 800000, 5000)
    assert [t.label for t in ctrl.taps] == ["home_attack_button", "find_match", "next_button"]


def test_search_cap_and_gold_reserve(cfg):
    screens = [with_button(background(), "home_attack_button"),
               with_button(background(), "find_match")] + [loot_screen(1000, 1000, 0, seed=i) for i in range(4)]
    ctrl = Scripted(lambda n: screens[min(n, len(screens) - 1)])
    lib, vision, actions, digits = build(cfg, ctrl)
    save_buttons(lib)
    learn_loot_font(digits, vision)
    reader = NumberReader(actions, digits, None, attempts=1)
    cfg.search.max_searches = 3
    cfg.search.on_cap = "pause"
    out = Searcher(actions, reader, cfg).search(own_gold=None)
    assert not out.found and out.searches == 3 and out.pause_bot
    # gold reserve: only 1000 gold above the reserve and Next costs 580 (TH9) -> stops after 2 bases
    ctrl2 = Scripted(lambda n: screens[min(n, len(screens) - 1)])
    _, _, actions2, _ = build(cfg, ctrl2)
    cfg.search.max_searches = 50
    out = Searcher(actions2, NumberReader(actions2, digits, None, attempts=1), cfg).search(
        own_gold=cfg.search.gold_reserve_for_search + 1000)
    assert not out.found and "gold reserve" in out.reason and out.searches == 2


def test_attack_heuristic_deploys_and_returns_home(cfg):
    cfg.army.town_hall = 3          # barbarian/archer/giant, no heroes
    cfg.attack.planner = "heuristic"
    bar = {"giant": 10, "archer": 11}                     # barbarian icon missing on purpose

    def scout(n):
        img = with_button(background(), "end_battle")
        for i, (unit, seed) in enumerate(bar.items()):
            put(img, patch(seed, 60, 60), 200 + i * 90, 800)
        if n >= 30:
            img = with_button(background(9), "return_home")
        return img

    ctrl = Scripted(scout)
    lib, vision, actions, _ = build(cfg, ctrl)
    save_buttons(lib)
    for unit, seed in bar.items():
        lib.save(f"bar_{unit}", patch(seed, 60, 60), W, H)
    rec = Recovery(actions, cfg)
    ex = AttackExecutor(actions, None, rec, cfg)
    from vision import Screen
    report = ex.run(Screen(scout(0)))
    assert report.plan_source == "heuristic"
    assert "barbarian" in report.missing_units
    assert report.deployed == {"giant": 2, "archer": 35}
    assert ctrl.taps[-1].label == "return_home"
    safe = vision.region("safe_deploy_area")
    for t in ctrl.taps:
        if t.label in ("giant", "archer"):
            assert safe[0] * W - 1 <= t.x <= safe[2] * W + 1 and safe[1] * H - 1 <= t.y <= safe[3] * H + 1


def test_bot_loop_cycle_and_graceful_stop(cfg, monkeypatch):
    from bot import Bot, build_context
    cfg.schedule.active_windows = []
    cfg.loop.do_upgrades = cfg.loop.do_training = cfg.loop.do_attacks = False
    home = with_button(background(), "home_attack_button")
    ctrl = Scripted(lambda n: home)
    lib = TemplateLibrary(cfg.paths.templates_dir)
    save_buttons(lib)
    ctx = build_context(cfg, ctrl=ctrl)
    calls = {"n": 0}

    def fake_sleep(self, s):
        calls["n"] += 1
        self.request_graceful("test")        # stop after the first idle wait
    monkeypatch.setattr(StopToken, "sleep", fake_sleep)
    Bot(ctx).run()
    assert calls["n"] >= 1
    assert (cfg.paths.logs_dir / "stats.json").exists()
    assert ctrl.taps == []                   # nothing to do -> no taps
