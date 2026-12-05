import cv2
import numpy as np

from conftest import background, render_text
from digits import CharRead, DigitReader, ReadResult, parse_fraction

FONTS = {"loot": {"v_min": 200, "s_max": 60}}


def number_crop(text: str, seed: int = 0) -> np.ndarray:
    img = background(seed)[:60, :400].copy()
    render_text(img, text, 10, 42)
    return img


def test_learn_and_read(tmp_path):
    r = DigitReader(tmp_path, FONTS)
    assert r.learn(number_crop("1234567890"), "loot", "1234567890") == 10
    assert r.learn(number_crop("3/5"), "loot", "3/5") == 3
    for text in ("908172", "45", "100000", "7363"):
        res = r.read(number_crop(text, seed=3), "loot")
        assert res.text == text and not res.ambiguous, (text, res)
        assert res.value == int(text)
    frac = r.read(number_crop("12/40", seed=5), "loot")
    assert frac.fraction == (12, 40)


def test_learn_count_mismatch_raises(tmp_path):
    r = DigitReader(tmp_path, FONTS)
    try:
        r.learn(number_crop("123"), "loot", "1234")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_no_glyph_templates(tmp_path):
    r = DigitReader(tmp_path, FONTS)
    res = r.read(number_crop("12"), "loot")
    assert res.value is None and "no glyph templates" in res.reason


def test_lower_bound_takes_smallest_candidate():
    res = ReadResult("38", [CharRead("3", 0.9), CharRead("8", 0.6, ["6", "9"])])
    assert res.ambiguous and res.value is None
    assert res.lower_bound == 36
    unknown = ReadResult("5?", [CharRead("5", 0.9), CharRead("?", 0.1)])
    assert unknown.lower_bound == 50


def test_read_stable_votes(tmp_path):
    r = DigitReader(tmp_path, FONTS)
    r.learn(number_crop("1234567890"), "loot", "1234567890")
    crops = iter([number_crop("4521", s) for s in range(5)])
    res = r.read_stable(lambda: next(crops), "loot", attempts=3)
    assert res.value == 4521


def test_parse_fraction():
    assert parse_fraction("2/5") == (2, 5)
    assert parse_fraction("25") is None
    assert parse_fraction("2//5") is None
