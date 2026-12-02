"""Small 2-D geometry helpers shared by the planners."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    """Axis-aligned rectangle in the ENU plane (m)."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float

    @property
    def center(self) -> tuple[float, float]:
        return 0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax)

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def diagonal(self) -> float:
        return math.hypot(self.width, self.height)

    def contains(self, x: float | np.ndarray, y: float | np.ndarray, margin: float = 0.0) -> bool | np.ndarray:
        inside_x = (x >= self.xmin + margin) & (x <= self.xmax - margin)
        return inside_x & (y >= self.ymin + margin) & (y <= self.ymax - margin)

    def inset(self, margin: float) -> Box:
        return Box(self.xmin + margin, self.xmax - margin, self.ymin + margin, self.ymax - margin)

    def grow(self, margin: float) -> Box:
        return self.inset(-margin)

    def clamp(self, x: float, y: float, margin: float = 0.0) -> tuple[float, float]:
        return (
            min(max(x, self.xmin + margin), self.xmax - margin),
            min(max(y, self.ymin + margin), self.ymax - margin),
        )

    def corners(self) -> np.ndarray:
        return np.array(
            [[self.xmin, self.ymin], [self.xmax, self.ymin], [self.xmax, self.ymax], [self.xmin, self.ymax]]
        )

    def perimeter_point(self, u: float) -> tuple[float, float]:
        """Point on the boundary at fraction ``u`` in [0, 1) of the perimeter (counter-clockwise)."""
        w, h = self.width, self.height
        s = (u % 1.0) * 2.0 * (w + h)
        if s < w:
            return self.xmin + s, self.ymin
        s -= w
        if s < h:
            return self.xmax, self.ymin + s
        s -= h
        if s < w:
            return self.xmax - s, self.ymax
        return self.xmin, self.ymax - (s - w)


def clip_line_to_box(
    p0: tuple[float, float], direction: tuple[float, float], box: Box
) -> tuple[float, float] | None:
    """Parameter interval ``[t0, t1]`` where ``p0 + t * direction`` lies in ``box`` (Liang-Barsky)."""
    t0, t1 = -math.inf, math.inf
    for p, d, lo, hi in ((p0[0], direction[0], box.xmin, box.xmax), (p0[1], direction[1], box.ymin, box.ymax)):
        if abs(d) < 1e-12:
            if p < lo or p > hi:
                return None
            continue
        a, b = (lo - p) / d, (hi - p) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
    if t0 > t1:
        return None
    return t0, t1


def wind_axes(toward_rad: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit downwind vector and unit crosswind (left) vector."""
    w = np.array([math.cos(toward_rad), math.sin(toward_rad)])
    return w, np.array([-w[1], w[0]])
