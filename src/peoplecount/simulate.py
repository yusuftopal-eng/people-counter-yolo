"""
A synthetic street for testing the tracker and counter without video or a model.

People walk across the frame; boxes grow towards the camera; a detector is imitated with box noise, missed
detections, low scores while a person is partly hidden behind someone closer, and occasional false positives.
Ground truth is known exactly, so identity switches and counting errors can be measured.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .counting import LineCounter
from .detector import Detections
from .tracker import ByteTracker, iou_matrix

W, H = 768, 576


@dataclass
class Scenario:
    boxes: list[np.ndarray]  # per frame, (n_visible, 4) true boxes
    ids: list[np.ndarray]  # per frame, true person ids of those boxes
    detections: list[Detections]


def person_box(x: float, y: float) -> np.ndarray:
    h = 40 + 0.25 * y  # perspective: lower in the frame = closer = taller
    w = 0.4 * h
    return np.array([x - w / 2, y - h, x + w / 2, y])


def make(seed: int = 0, people: int = 30, frames: int = 600, miss: float = 0.08, noise: float = 3.0) -> Scenario:
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, frames - 150, people)
    speed = rng.uniform(2.0, 5.0, people) * rng.choice([-1, 1], people)
    y0 = rng.uniform(200, 560, people)
    slope = rng.uniform(-0.25, 0.25, people)
    boxes, ids, dets = [], [], []
    for f in range(frames):
        cur, cur_ids = [], []
        for p in range(people):
            t = f - starts[p]
            if t < 0:
                continue
            x = (-30 + speed[p] * t) if speed[p] > 0 else (W + 30 + speed[p] * t)
            y = y0[p] + slope[p] * speed[p] * t
            if -40 < x < W + 40 and 60 < y < H:
                cur.append(person_box(x, y))
                cur_ids.append(p)
        b = np.array(cur).reshape(-1, 4)
        boxes.append(b)
        ids.append(np.array(cur_ids, dtype=int))

        # imitate the detector
        scores = rng.uniform(0.6, 0.95, len(b))
        if len(b) > 1:
            overlap = iou_matrix(b, b)
            np.fill_diagonal(overlap, 0)
            for i in range(len(b)):
                hidden_by = [j for j in np.nonzero(overlap[i] > 0.25)[0] if b[j, 3] > b[i, 3]]  # someone closer
                if hidden_by:
                    scores[i] = rng.uniform(0.15, 0.45)
        keep = rng.random(len(b)) > miss
        det_b = b[keep] + rng.normal(0, noise, (int(keep.sum()), 4))
        det_s = scores[keep]
        n_fp = rng.poisson(0.3)
        if n_fp:
            fp = np.array([person_box(rng.uniform(0, W), rng.uniform(150, H)) for _ in range(n_fp)])
            det_b = np.vstack([det_b, fp])
            det_s = np.concatenate([det_s, rng.uniform(0.1, 0.55, n_fp)])
        dets.append(Detections(det_b.astype(np.float32), det_s.astype(np.float32)))
    return Scenario(boxes, ids, dets)


@dataclass
class Score:
    id_switches: int
    count_error: int
    true_crossings: int
    tracks_created: int


def evaluate(scn: Scenario, tracker: ByteTracker, line_x: float = W / 2) -> Score:
    line = LineCounter("gt", (line_x, 0), (line_x, H))
    for f, (b, ids) in enumerate(zip(scn.boxes, scn.ids, strict=True)):
        for box, pid in zip(b, ids, strict=True):
            line.update(int(pid), (float((box[0] + box[2]) / 2), float(box[3])), f, 10)
    truth = dict(line.counts)

    counter = LineCounter("pred", (line_x, 0), (line_x, H))
    assigned: dict[int, int] = {}
    switches = 0
    for f, (b, ids, d) in enumerate(zip(scn.boxes, scn.ids, scn.detections, strict=True)):
        tracks = tracker.update(d)
        for t in tracks:
            counter.update(t.id, t.foot, f, 10)
        if tracks and len(b):
            # one-to-one matching per frame, as in the CLEAR-MOT metrics
            iou = iou_matrix(b, np.array([t.box for t in tracks]))
            for i, j in zip(*linear_sum_assignment(-iou), strict=True):
                if iou[i, j] < 0.5:
                    continue
                pid = int(ids[i])
                if pid in assigned and assigned[pid] != tracks[j].id:
                    switches += 1
                assigned[pid] = tracks[j].id
    error = abs(counter.counts["in"] - truth["in"]) + abs(counter.counts["out"] - truth["out"])
    return Score(switches, error, truth["in"] + truth["out"], tracker._next_id - 1)
