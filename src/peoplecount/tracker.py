"""
Multi-object tracking in the style of ByteTrack (Zhang et al., 2022).

The key idea: most trackers throw away low-confidence detections, but a person half hidden behind another
often *is* detected, just with a low score. ByteTrack first matches tracks to confident detections, then gives the
still-unmatched tracks a second chance with the low-score ones — which keeps identities through occlusions
without creating new tracks from noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detections
from .kalman import KalmanBox


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(tracks: list[Track], boxes: np.ndarray, min_iou: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian assignment on IoU; returns (pairs, unmatched track idx, unmatched box idx)."""
    if not tracks or len(boxes) == 0:
        return [], list(range(len(tracks))), list(range(len(boxes)))
    iou = iou_matrix(np.array([t.kf.box for t in tracks]), boxes)
    rows, cols = linear_sum_assignment(-iou)
    pairs = [(r, c) for r, c in zip(rows, cols, strict=True) if iou[r, c] >= min_iou]
    matched_r = {r for r, _ in pairs}
    matched_c = {c for _, c in pairs}
    return (
        pairs,
        [i for i in range(len(tracks)) if i not in matched_r],
        [j for j in range(len(boxes)) if j not in matched_c],
    )


@dataclass
class Track:
    id: int
    kf: KalmanBox
    score: float
    hits: int = 1
    missed: int = 0  # frames since the last matched detection
    confirmed: bool = False
    trail: list[tuple[float, float]] = field(default_factory=list)

    @property
    def box(self) -> np.ndarray:
        return self.kf.box

    @property
    def foot(self) -> tuple[float, float]:
        """Bottom-centre of the box: where the person stands. Counting lines are drawn on the floor."""
        x1, _, x2, y2 = self.kf.box
        return float((x1 + x2) / 2), float(y2)


class ByteTracker:
    def __init__(
        self,
        high: float = 0.5,
        low: float = 0.1,
        new_track: float = 0.6,
        min_hits: int = 3,
        max_missed: int = 30,
        second_stage: bool = True,
        min_iou: float = 0.3,
    ) -> None:
        self.high, self.low, self.new_track = high, low, new_track
        self.min_hits, self.max_missed = min_hits, max_missed
        self.min_iou = min_iou
        self.second_stage = second_stage  # False turns this into a plain SORT-style IoU tracker (for comparison)
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, dets: Detections) -> list[Track]:
        """Feed one frame's detections; returns the confirmed tracks seen in this frame."""
        for t in self.tracks:
            t.kf.predict()
        self._hit_ids: set[int] = set()

        high_mask = dets.scores >= self.high
        low_mask = (dets.scores >= self.low) & ~high_mask
        high_boxes, high_scores = dets.boxes[high_mask], dets.scores[high_mask]
        low_boxes, low_scores = dets.boxes[low_mask], dets.scores[low_mask]

        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]

        # 1) confirmed (including temporarily lost) tracks <- confident detections
        pairs, rest, free_high = match(confirmed, high_boxes, min_iou=self.min_iou)
        for i, j in pairs:
            self._hit(confirmed[i], high_boxes[j], high_scores[j])

        # 2) still-unmatched tracks that were visible last frame <- low-score detections (the ByteTrack step)
        rest_tracks = [confirmed[i] for i in rest]
        if self.second_stage:
            recent = [t for t in rest_tracks if t.missed == 0]
            pairs2, _, _ = match(recent, low_boxes, min_iou=0.5)
            for i, j in pairs2:
                self._hit(recent[i], low_boxes[j], low_scores[j])

        # 3) tentative tracks <- remaining confident detections
        remaining = high_boxes[free_high]
        remaining_scores = high_scores[free_high]
        pairs3, _, free = match(tentative, remaining, min_iou=0.3)
        for i, j in pairs3:
            self._hit(tentative[i], remaining[j], remaining_scores[j])

        # 4) new tracks from confident leftovers
        for j in free:
            if remaining_scores[j] >= self.new_track:
                track = Track(self._next_id, KalmanBox(remaining[j]), float(remaining_scores[j]))
                track.trail.append(track.foot)
                self.tracks.append(track)
                self._hit_ids.add(track.id)
                self._next_id += 1

        # Age everything not matched this frame. Confirmed tracks survive misses (occlusion) for a while;
        # tentative ones must be seen in consecutive frames or they are dropped as noise.
        for t in self.tracks:
            if t.id not in self._hit_ids:
                t.missed += 1
        self.tracks = [
            t
            for t in self.tracks
            if (t.confirmed and t.missed <= self.max_missed) or (not t.confirmed and t.missed == 0)
        ]
        return [t for t in self.tracks if t.confirmed and t.missed == 0]

    def _hit(self, t: Track, box: np.ndarray, score: float) -> None:
        t.kf.update(box)
        t.score = float(score)
        t.hits += 1
        t.missed = 0
        self._hit_ids.add(t.id)
        if t.hits >= self.min_hits:
            t.confirmed = True
        t.trail.append(t.foot)
        del t.trail[:-40]
