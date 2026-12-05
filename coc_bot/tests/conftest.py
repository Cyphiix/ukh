"""Shared fixtures: synthetic screens, templates and a config pointing at tmp dirs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DEFAULT_CALIBRATION, Config  # noqa: E402

W, H = 1600, 900


def background(seed: int = 0) -> np.ndarray:
    """Grass-green noisy background (high saturation -> ignored by digit masks)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (40, 140, 60)
    noise = rng.integers(-15, 15, (H, W, 3))
    return np.clip(img.astype(int) + noise, 0, 255).astype(np.uint8)


def patch(seed: int, w: int = 90, h: int = 40) -> np.ndarray:
    """A distinctive random block pattern used as a fake button."""
    rng = np.random.default_rng(1000 + seed)
    small = rng.integers(0, 255, (h // 8 + 1, w // 8 + 1, 3)).astype(np.uint8)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def gem_icon() -> np.ndarray:
    img = np.full((28, 28, 3), (60, 60, 60), np.uint8)
    pts = np.array([[14, 2], [25, 12], [14, 26], [3, 12]], np.int32)
    cv2.fillPoly(img, [pts], (80, 220, 40))     # emerald green (BGR)
    cv2.line(img, (8, 12), (20, 12), (200, 255, 200), 2)
    return img


def put(img: np.ndarray, tile: np.ndarray, x: int, y: int) -> None:
    img[y:y + tile.shape[0], x:x + tile.shape[1]] = tile


def render_text(img: np.ndarray, text: str, x: int, y: int, scale: float = 1.0) -> None:
    """White glyphs with a black outline, like CoC numbers. (x, y) = baseline-left."""
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 6, cv2.LINE_8)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_8)


def region_px(region) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = region
    return int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config()
    c.paths.templates_dir = tmp_path / "templates"
    c.paths.logs_dir = tmp_path / "logs"
    c.paths.calibration_file = tmp_path / "calibration.json"
    c.paths.stop_file = tmp_path / "STOP"
    c.paths.templates_dir.mkdir()
    calib = json.loads(json.dumps(DEFAULT_CALIBRATION))
    calib["_calibrated"] = True
    c.paths.calibration_file.write_text(json.dumps(calib))
    # fast, deterministic timing for tests
    c.human.tap_delay_s = (0, 0)
    c.human.action_delay_s = (0, 0)
    c.human.think_pause_chance = 0
    c.human.deploy_tap_delay_s = (0, 0)
    c.human.jitter_px = 0
    c.debug_screenshots = False
    return c
