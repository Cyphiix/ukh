import json

import numpy as np
import pytest

from actions import Actions
from adb_controller import FakeController
from conftest import H, W, background, gem_icon, patch, put
from config import load_calibration
from control import GemSpendBlocked, StopToken
from gem_guard import GemGuard
from human import Humanizer
from vision import Screen, TemplateLibrary, Vision


def make(cfg, images):
    lib = TemplateLibrary(cfg.paths.templates_dir)
    vision = Vision(lib, load_calibration(cfg.paths.calibration_file))
    guard = GemGuard(vision, cfg.safety)
    ctrl = FakeController(images)
    actions = Actions(ctrl, vision, Humanizer(cfg.human), guard, StopToken())
    return lib, vision, guard, ctrl, actions


BUTTON = (0.55, 0.78, 0.75, 0.90)   # normalised region of a fake confirm button


def screen_with(gem: bool, icon: bool = True, seed: int = 0) -> np.ndarray:
    img = background(seed)
    x1, y1 = int(BUTTON[0] * W) + 20, int(BUTTON[1] * H) + 20
    if icon:
        put(img, patch(7, 30, 30), x1, y1)          # "gold icon"
    if gem:
        put(img, gem_icon(), x1 + 60, y1)
    return img


def test_fail_closed_without_template(cfg):
    _, _, guard, _, _ = make(cfg, [background()])
    with pytest.raises(GemSpendBlocked):
        guard.require()


def test_blocks_gem_in_button(cfg):
    lib, _, guard, _, _ = make(cfg, [background()])
    lib.save("gem_icon", gem_icon(), W, H)
    with pytest.raises(GemSpendBlocked):
        guard.assert_safe(Screen(screen_with(gem=True)), BUTTON, "upgrade")
    guard.assert_safe(Screen(screen_with(gem=False)), BUTTON, "upgrade")   # no raise


def test_confirm_tap_never_taps_gem_button(cfg):
    lib, _, _, ctrl, actions = make(cfg, [screen_with(gem=True)])
    lib.save("gem_icon", gem_icon(), W, H)
    lib.save("icon_gold", patch(7, 30, 30), W, H)
    with pytest.raises(GemSpendBlocked):
        actions.confirm_tap(1000, 750, BUTTON, "upgrade_confirm", expect_icon="icon_gold")
    assert ctrl.taps == []


def test_confirm_tap_requires_expected_icon(cfg):
    lib, _, _, ctrl, actions = make(cfg, [screen_with(gem=False, icon=False)])
    lib.save("gem_icon", gem_icon(), W, H)
    lib.save("icon_gold", patch(7, 30, 30), W, H)
    with pytest.raises(GemSpendBlocked):
        actions.confirm_tap(1000, 750, BUTTON, "upgrade_confirm", expect_icon="icon_gold")
    assert ctrl.taps == []


def test_confirm_tap_ok_then_gem_dialog_dismissed(cfg):
    dialog = patch(42, 200, 60)
    after = background(1)
    put(after, dialog, 700, 300)
    lib, _, _, ctrl, actions = make(cfg, [screen_with(gem=False), after])
    lib.save("gem_icon", gem_icon(), W, H)
    lib.save("icon_gold", patch(7, 30, 30), W, H)
    lib.save("gem_dialog", dialog, W, H)
    with pytest.raises(GemSpendBlocked):
        actions.confirm_tap(1000, 750, BUTTON, "upgrade_confirm", expect_icon="icon_gold")
    assert len(ctrl.taps) == 1          # the confirm itself
    assert ctrl.keys == [4]             # dialog dismissed with BACK (no close_x template)


def test_confirm_tap_success(cfg):
    lib, _, _, ctrl, actions = make(cfg, [screen_with(gem=False), background(2)])
    lib.save("gem_icon", gem_icon(), W, H)
    lib.save("icon_gold", patch(7, 30, 30), W, H)
    actions.confirm_tap(1000, 750, BUTTON, "upgrade_confirm", expect_icon="icon_gold")
    assert len(ctrl.taps) == 1


def test_forbidden_region_refused(cfg):
    _, vision, _, ctrl, actions = make(cfg, [background()])
    r = vision.calib["forbidden_regions"]["home"]["shop"]
    actions.context = "home"
    with pytest.raises(GemSpendBlocked):
        actions.tap((r[0] + r[2]) / 2 * W, (r[1] + r[3]) / 2 * H, "shop")
    actions.context = "battle"
    actions.tap((r[0] + r[2]) / 2 * W, (r[1] + r[3]) / 2 * H, "bar slot")
    assert len(ctrl.taps) == 1


def test_simulate_spend_does_not_tap(cfg):
    lib, _, _, ctrl, actions = make(cfg, [screen_with(gem=False)])
    lib.save("gem_icon", gem_icon(), W, H)
    lib.save("icon_gold", patch(7, 30, 30), W, H)
    actions.simulate_spend = True
    actions.confirm_tap(1000, 750, BUTTON, "upgrade_confirm", expect_icon="icon_gold")
    assert ctrl.taps == []
