"""
digits.py - reads numbers (loot, resources, "x/y" counters) from the screen.

How it works
------------
1. The number region is binarised: CoC draws numbers as bright, low-saturation
   glyphs with a dark outline, so `V >= v_min and S <= s_max` (HSV) isolates
   the glyph bodies. Thresholds are per "font" in calibration.json.
2. Connected components = individual glyphs (sorted left to right).
3. Each glyph is compared against labelled glyph templates captured from YOUR
   screen (templates/digits/<font>/<char>_<n>.png) with normalised correlation.

You create the glyph templates with `python run.py templates digits`: you
select a number on screen, type what it says, and the helper cuts and labels
every glyph automatically.

Ambiguity handling (see ReadResult)
-----------------------------------
For every glyph we keep the best score and every other character whose score
is within `margin` of it. A glyph is *ambiguous* when its best score is below
`min_score` or when another character is within the margin. Callers can then:
* re-read from fresh screenshots and vote (`read_stable`),
* fall back to tesseract / the AI (searcher.py),
* or use `lower_bound`: the value obtained by taking the smallest candidate
  for every ambiguous digit - a safe under-estimate for loot thresholds.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger("digits")

GLYPH_W, GLYPH_H = 16, 24
CHARSET = "0123456789/"


def _label_to_char(label: str) -> str:
    return "/" if label == "slash" else label


def _char_to_label(ch: str) -> str:
    return "slash" if ch == "/" else ch


@dataclass
class CharRead:
    best: str
    score: float
    alternatives: list[str] = field(default_factory=list)   # other chars within margin

    @property
    def ambiguous(self) -> bool:
        return bool(self.alternatives) or self.best == "?"


@dataclass
class ReadResult:
    text: str
    chars: list[CharRead]
    reason: str = ""

    @property
    def ambiguous(self) -> bool:
        return not self.chars or any(c.ambiguous for c in self.chars)

    @property
    def value(self) -> int | None:
        """Integer value when unambiguous and purely numeric, else None."""
        if self.ambiguous or not self.text.isdigit():
            return None
        return int(self.text)

    @property
    def fraction(self) -> tuple[int, int] | None:
        """(a, b) for 'a/b' counters when unambiguous."""
        if self.ambiguous:
            return None
        return parse_fraction(self.text)

    @property
    def lower_bound(self) -> int | None:
        """Smallest value consistent with the candidates (None if no digits)."""
        digits = []
        for c in self.chars:
            cands = [x for x in [c.best, *c.alternatives] if x.isdigit()]
            if not cands:
                if c.best == "/":
                    return None
                cands = ["0"]
            digits.append(min(cands))
        if not digits:
            return None
        return int("".join(digits))


def parse_fraction(text: str) -> tuple[int, int] | None:
    if text.count("/") != 1:
        return None
    a, b = text.split("/")
    if a.isdigit() and b.isdigit():
        return int(a), int(b)
    return None


class DigitReader:
    def __init__(self, digits_dir: Path, fonts: dict, min_score: float = 0.55, margin: float = 0.06):
        self.dir = Path(digits_dir)
        self.fonts = fonts
        self.min_score = min_score
        self.margin = margin
        self._glyphs: dict[str, list[tuple[str, np.ndarray, float]]] = {}

    # ----------------------------------------------------------- templates
    def font_dir(self, font: str) -> Path:
        return self.dir / font

    def glyphs(self, font: str) -> list[tuple[str, np.ndarray, float]]:
        """[(char, normalised glyph, aspect ratio)] for a font."""
        if font not in self._glyphs:
            out = []
            d = self.font_dir(font)
            for f in sorted(d.glob("*.png")) if d.exists() else []:
                label = f.stem.rsplit("_", 1)[0]
                ch = _label_to_char(label)
                if ch not in CHARSET:
                    continue
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                mask = (img > 127).astype(np.uint8) * 255
                out.append((ch, _normalise(mask), mask.shape[1] / max(1, mask.shape[0])))
            self._glyphs[font] = out
        return self._glyphs[font]

    def has_font(self, font: str) -> bool:
        return bool(self.glyphs(font))

    def known_chars(self, font: str) -> set[str]:
        return {g[0] for g in self.glyphs(font)}

    # ------------------------------------------------------------ pipeline
    def binarize(self, img_bgr: np.ndarray, font: str) -> np.ndarray:
        f = self.fonts.get(font, {})
        v_min, s_max = int(f.get("v_min", 185)), int(f.get("s_max", 110))
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask = ((hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max)).astype(np.uint8) * 255
        return mask

    @staticmethod
    def segment(mask: np.ndarray, min_height_frac: float = 0.55) -> list[tuple[int, int, int, int]]:
        """Bounding boxes (x, y, w, h) of glyph-sized components, left to right."""
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < 4 or h < 4:
                continue
            boxes.append([int(x), int(y), int(w), int(h)])
        if not boxes:
            return []
        tallest = max(b[3] for b in boxes)
        boxes = [b for b in boxes if b[3] >= min_height_frac * tallest]
        boxes.sort(key=lambda b: b[0])
        # Merge pieces of one glyph that overlap horizontally (broken strokes).
        merged: list[list[int]] = []
        for b in boxes:
            if merged:
                m = merged[-1]
                overlap = min(m[0] + m[2], b[0] + b[2]) - max(m[0], b[0])
                if overlap > 0.5 * min(m[2], b[2]):
                    x1, y1 = min(m[0], b[0]), min(m[1], b[1])
                    x2, y2 = max(m[0] + m[2], b[0] + b[2]), max(m[1] + m[3], b[1] + b[3])
                    merged[-1] = [x1, y1, x2 - x1, y2 - y1]
                    continue
            merged.append(b)
        return [tuple(b) for b in merged]  # type: ignore[misc]

    def classify(self, glyph_mask: np.ndarray, font: str) -> CharRead:
        glyphs = self.glyphs(font)
        if not glyphs:
            return CharRead("?", 0.0)
        g = _normalise(glyph_mask)
        aspect = glyph_mask.shape[1] / max(1, glyph_mask.shape[0])
        best_per_char: dict[str, float] = {}
        for ch, tpl, t_aspect in glyphs:
            score = _ncc(g, tpl) - 0.35 * abs(np.log((aspect + 1e-3) / (t_aspect + 1e-3)))
            if score > best_per_char.get(ch, -9):
                best_per_char[ch] = score
        ranked = sorted(best_per_char.items(), key=lambda kv: -kv[1])
        best_ch, best_score = ranked[0]
        alts = [ch for ch, s in ranked[1:] if best_score - s < self.margin]
        if best_score < self.min_score:
            # Weak match: every reasonably close char is a candidate.
            alts = [ch for ch, s in ranked[1:] if best_score - s < 3 * self.margin]
            if not alts:
                alts = ["?"]
        return CharRead(best_ch, float(best_score), alts)

    def read(self, img_bgr: np.ndarray, font: str) -> ReadResult:
        if not self.has_font(font):
            return ReadResult("", [], reason=f"no glyph templates for font '{font}'")
        mask = self.binarize(img_bgr, font)
        boxes = self.segment(mask)
        if not boxes:
            return ReadResult("", [], reason="no glyphs found (check v_min/s_max)")
        chars = [self.classify(mask[y:y + h, x:x + w], font) for x, y, w, h in boxes]
        text = "".join(c.best for c in chars)
        return ReadResult(text, chars)

    def read_stable(self, grab: Callable[[], np.ndarray], font: str, attempts: int = 3) -> ReadResult:
        """Read up to `attempts` fresh crops; return the first unambiguous read that
        repeats, the majority unambiguous read, or the read with the best scores."""
        reads: list[ReadResult] = []
        for i in range(max(1, attempts)):
            r = self.read(grab(), font)
            reads.append(r)
            clean = [x.text for x in reads if not x.ambiguous]
            if clean:
                text, n = Counter(clean).most_common(1)[0]
                # Accept a clean read immediately if it's the only attempt allowed
                # or it has been confirmed once.
                if n >= 2 or attempts == 1:
                    return next(x for x in reads if x.text == text and not x.ambiguous)
        clean = [x for x in reads if not x.ambiguous]
        if clean:
            text = Counter(x.text for x in clean).most_common(1)[0][0]
            return next(x for x in clean if x.text == text)
        # Everything ambiguous: merge alternatives per position across reads of equal length.
        best = max(reads, key=lambda r: (len(r.chars) > 0, sum(c.score for c in r.chars)))
        same_len = [r for r in reads if len(r.chars) == len(best.chars)]
        merged = []
        for pos, c in enumerate(best.chars):
            alts = set(c.alternatives)
            for r in same_len:
                rc = r.chars[pos]
                if rc.best != c.best:
                    alts.add(rc.best)
            merged.append(CharRead(c.best, c.score, sorted(alts - {c.best})))
        return ReadResult(best.text, merged, reason="ambiguous after re-reads")

    # ------------------------------------------------------------- learning
    def learn(self, img_bgr: np.ndarray, font: str, truth: str) -> int:
        """Cut glyphs out of a number crop whose true text is `truth` and save them.

        Returns the number of glyphs saved. Raises ValueError when the glyph count
        doesn't match (adjust the font thresholds or the crop, then retry).
        """
        truth = "".join(ch for ch in truth if ch in CHARSET)
        mask = self.binarize(img_bgr, font)
        boxes = self.segment(mask)
        if len(boxes) != len(truth):
            raise ValueError(f"found {len(boxes)} glyphs but '{truth}' has {len(truth)} characters")
        d = self.font_dir(font)
        d.mkdir(parents=True, exist_ok=True)
        saved = 0
        for (x, y, w, h), ch in zip(boxes, truth):
            label = _char_to_label(ch)
            n = len(list(d.glob(f"{label}_*.png")))
            cv2.imwrite(str(d / f"{label}_{n}.png"), mask[y:y + h, x:x + w])
            saved += 1
        self._glyphs.pop(font, None)
        return saved


def _normalise(mask: np.ndarray) -> np.ndarray:
    return cv2.resize(mask, (GLYPH_W, GLYPH_H), interpolation=cv2.INTER_AREA).astype(np.float32)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if den < 1e-6:
        return 0.0
    return float((a * b).sum() / den)


def tesseract_read(img_bgr: np.ndarray, allow: str = "0123456789/") -> str | None:
    """Optional fallback using pytesseract (if installed)."""
    try:
        import pytesseract  # type: ignore
    except ImportError:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    try:
        txt = pytesseract.image_to_string(
            th, config=f"--psm 7 -c tessedit_char_whitelist={allow}")
    except Exception as e:  # tesseract binary missing etc.
        log.debug("tesseract failed: %s", e)
        return None
    txt = "".join(ch for ch in txt if ch in allow)
    return txt or None
