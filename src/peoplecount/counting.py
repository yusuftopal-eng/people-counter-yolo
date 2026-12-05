"""Line crossing (in/out) and zone occupancy, computed from where each tracked person stands."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Point = tuple[float, float]


@dataclass(frozen=True)
class Crossing:
    frame: int
    seconds: float
    track_id: int
    line: str
    direction: str  # "in" | "out"


@dataclass
class LineCounter:
    """
    Counts tracks crossing a segment. "in" is crossing towards the side the arrow on the video points to: for a
    line drawn left to right that is moving up the image, for a line drawn top to bottom it is moving right.
    Swap p1 and p2 to flip it. A dead band of `margin` pixels around the line absorbs box jitter, so a person
    standing on the line is not counted again and again.
    """

    name: str
    p1: Point
    p2: Point
    margin: float = 6.0
    counts: dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})
    _side: dict[int, int] = field(default_factory=dict)

    def _signed_distance(self, p: Point) -> float:
        (x1, y1), (x2, y2) = self.p1, self.p2
        dx, dy = x2 - x1, y2 - y1
        length = np.hypot(dx, dy) or 1.0
        return ((p[0] - x1) * dy - (p[1] - y1) * dx) / length

    def _within_segment(self, p: Point) -> bool:
        (x1, y1), (x2, y2) = self.p1, self.p2
        dx, dy = x2 - x1, y2 - y1
        t = ((p[0] - x1) * dx + (p[1] - y1) * dy) / (dx * dx + dy * dy or 1.0)
        return -0.05 <= t <= 1.05

    def update(self, track_id: int, foot: Point, frame: int, fps: float) -> Crossing | None:
        d = self._signed_distance(foot)
        if abs(d) < self.margin:
            return None  # inside the dead band: keep the previous side
        side = 1 if d > 0 else -1
        previous = self._side.get(track_id)
        self._side[track_id] = side
        if previous is None or previous == side or not self._within_segment(foot):
            return None
        direction = "in" if side > 0 else "out"
        self.counts[direction] += 1
        return Crossing(frame, round(frame / fps, 2), track_id, self.name, direction)

    def forget(self, alive: set[int]) -> None:
        for tid in list(self._side):
            if tid not in alive:
                del self._side[tid]


def point_in_polygon(p: Point, poly: list[Point]) -> bool:
    x, y = p
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


@dataclass
class Zone:
    """How many people stand in an area right now, the peak, and how long each one stayed."""

    name: str
    polygon: list[Point]
    occupancy: int = 0
    peak: int = 0
    _entered: dict[int, int] = field(default_factory=dict)
    dwell_frames: list[int] = field(default_factory=list)

    def update(self, feet: dict[int, Point], frame: int) -> int:
        inside = {tid for tid, p in feet.items() if point_in_polygon(p, self.polygon)}
        for tid in inside - set(self._entered):
            self._entered[tid] = frame
        for tid in set(self._entered) - inside:
            self.dwell_frames.append(frame - self._entered.pop(tid))
        self.occupancy = len(inside)
        self.peak = max(self.peak, self.occupancy)
        return self.occupancy

    def close(self, frame: int) -> None:
        for tid in list(self._entered):
            self.dwell_frames.append(frame - self._entered.pop(tid))


def parse_points(spec: str, width: int, height: int) -> list[Point]:
    """'x1,y1,x2,y2,...' in pixels, or as fractions of the frame when every value is between 0 and 1."""
    values = [float(v) for v in spec.replace(";", ",").split(",") if v.strip()]
    if len(values) < 4 or len(values) % 2:
        raise ValueError(f"expected pairs of coordinates, got {spec!r}")
    relative = all(0 <= v <= 1 for v in values)
    return [(x * width, y * height) if relative else (x, y) for x, y in zip(values[::2], values[1::2], strict=True)]
