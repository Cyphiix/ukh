"""
geometry.py - the attack map diamond and deploy-point maths.

The playable village is a diamond on screen. Its four corners (left, top,
right, bottom) are calibrated in normalised screen coordinates. Each of the
four edges is addressed by a parameter t in [0, 1] that always runs from the
end nearer the LEFT of the screen to the end nearer the RIGHT:

    top_left     : left corner   -> top corner
    top_right    : top corner    -> right corner
    bottom_left  : left corner   -> bottom corner
    bottom_right : bottom corner -> right corner

Deploy points are pushed slightly outward from the diamond (`outset`) so they
land outside the red no-deploy line.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

EDGES = {
    "top_left": ("left", "top"),
    "top_right": ("top", "right"),
    "bottom_left": ("left", "bottom"),
    "bottom_right": ("bottom", "right"),
}
EDGE_SHORT = {"top_left": "TL", "top_right": "TR", "bottom_left": "BL", "bottom_right": "BR"}

Point = tuple[float, float]


class MapGeometry:
    def __init__(self, diamond: dict, outset: float = 0.015):
        self.corners: dict[str, Point] = {k: (float(v[0]), float(v[1])) for k, v in diamond.items()}
        missing = {"left", "top", "right", "bottom"} - set(self.corners)
        if missing:
            raise ValueError(f"diamond calibration missing corners: {missing}")
        self.outset = outset
        xs = [p[0] for p in self.corners.values()]
        ys = [p[1] for p in self.corners.values()]
        self.center: Point = (sum(xs) / 4, sum(ys) / 4)

    # ------------------------------------------------------------ edges
    def edge_point(self, edge: str, t: float, outset: float | None = None) -> Point:
        a, b = (self.corners[c] for c in EDGES[edge])
        t = min(1.0, max(0.0, t))
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t
        o = self.outset if outset is None else outset
        if o:
            # outward normal of the edge (pointing away from the centre)
            ex, ey = b[0] - a[0], b[1] - a[1]
            nx, ny = -ey, ex
            if (x - self.center[0]) * nx + (y - self.center[1]) * ny < 0:
                nx, ny = -nx, -ny
            n = math.hypot(nx, ny) or 1.0
            x += nx / n * o
            y += ny / n * o
        return x, y

    def visible_range(self, edge: str, safe: tuple[float, float, float, float] | None,
                      outset: float | None = None) -> tuple[float, float] | None:
        """The [t_min, t_max] part of an edge whose deploy points lie inside `safe`."""
        if safe is None:
            return 0.04, 0.96
        x1, y1, x2, y2 = safe
        ts = [i / 100 for i in range(4, 97)]
        ok = [t for t in ts if x1 <= (p := self.edge_point(edge, t, outset))[0] <= x2 and y1 <= p[1] <= y2]
        return (min(ok), max(ok)) if ok else None

    def edge_points(self, edge: str, position: float, spread: float, n: int,
                    outset: float | None = None,
                    safe: tuple[float, float, float, float] | None = None) -> list[Point]:
        """n points centred on `position`, covering `spread` of the edge length.

        With `safe`, points are kept on the part of the edge that is inside the
        safe screen area (e.g. not hidden behind the troop bar): the requested
        span is shifted/shrunk along the edge instead of being squashed.
        """
        if n <= 0:
            return []
        spread = min(1.0, max(0.0, spread))
        vr = self.visible_range(edge, safe, outset) or (0.04, 0.96)
        tmin, tmax = vr
        width = min(spread, tmax - tmin)
        centre = min(tmax - width / 2, max(tmin + width / 2, position))
        lo, hi = centre - width / 2, centre + width / 2
        if n == 1:
            return [self.edge_point(edge, (lo + hi) / 2, outset)]
        return [self.edge_point(edge, lo + (hi - lo) * i / (n - 1), outset) for i in range(n)]

    def inward_point(self, edge: str, position: float, depth: float) -> Point:
        """A point `depth` (0 = edge, 1 = centre) of the way from the edge towards the centre."""
        ex, ey = self.edge_point(edge, position, outset=0.0)
        return ex + (self.center[0] - ex) * depth, ey + (self.center[1] - ey) * depth

    def nearest_edge(self, p: Point) -> tuple[str, float]:
        """Edge closest to a point and the point's projection parameter on it."""
        best = ("bottom_right", 0.5, 9e9)
        for edge, (ca, cb) in EDGES.items():
            a, b = self.corners[ca], self.corners[cb]
            ex, ey = b[0] - a[0], b[1] - a[1]
            L2 = ex * ex + ey * ey or 1e-9
            t = ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / L2
            t = min(1.0, max(0.0, t))
            qx, qy = a[0] + ex * t, a[1] + ey * t
            d = math.hypot(p[0] - qx, p[1] - qy)
            if d < best[2]:
                best = (edge, t, d)
        return best[0], best[1]

    def contains(self, p: Point) -> bool:
        poly = np.array([self.corners[c] for c in ("left", "top", "right", "bottom")], np.float32)
        return cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0

    @staticmethod
    def clamp(p: Point, safe: tuple[float, float, float, float]) -> Point:
        x1, y1, x2, y2 = safe
        return min(x2, max(x1, p[0])), min(y2, max(y1, p[1]))

    # ---------------------------------------------------------- drawing
    def draw(self, img: np.ndarray) -> np.ndarray:
        """Overlay the diamond, edge names and tick marks (for the AI and for debugging)."""
        out = img.copy()
        h, w = out.shape[:2]

        def P(p: Point) -> tuple[int, int]:
            return int(p[0] * w), int(p[1] * h)

        color = (255, 255, 0)
        for edge, (ca, cb) in EDGES.items():
            cv2.line(out, P(self.corners[ca]), P(self.corners[cb]), color, 1, cv2.LINE_AA)
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                q = self.edge_point(edge, t, outset=0.0)
                cv2.circle(out, P(q), 3, color, -1)
                if t in (0.25, 0.5, 0.75):
                    lx, ly = P(self.edge_point(edge, t, outset=0.03))
                    cv2.putText(out, f"{EDGE_SHORT[edge]}{t:g}", (lx - 18, ly + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(out, f"{EDGE_SHORT[edge]}{t:g}", (lx - 18, ly + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        return out
