"""Constant-velocity Kalman filter over (cx, cy, aspect, height), as in SORT/DeepSORT/ByteTrack."""

from __future__ import annotations

import numpy as np

_F = np.eye(8)
_F[:4, 4:] = np.eye(4)  # position += velocity each frame
_H = np.eye(4, 8)

# Noise scales relative to box height: a person far away moves fewer pixels than one close to the camera.
STD_POS = 1 / 20
STD_VEL = 1 / 160


def to_xyah(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, max(y2 - y1, 1e-6)
    return np.array([x1 + w / 2, y1 + h / 2, w / h, h])


def to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, a, h = state[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class KalmanBox:
    def __init__(self, box: np.ndarray) -> None:
        z = to_xyah(box)
        self.x = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [
            2 * STD_POS * h,
            2 * STD_POS * h,
            1e-2,
            2 * STD_POS * h,
            10 * STD_VEL * h,
            10 * STD_VEL * h,
            1e-5,
            10 * STD_VEL * h,
        ]
        self.P = np.diag(np.square(std))

    def predict(self) -> None:
        h = self.x[3]
        q = [STD_POS * h, STD_POS * h, 1e-2, STD_POS * h, STD_VEL * h, STD_VEL * h, 1e-5, STD_VEL * h]
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + np.diag(np.square(q))

    def update(self, box: np.ndarray) -> None:
        h = self.x[3]
        r = np.diag(np.square([STD_POS * h, STD_POS * h, 1e-1, STD_POS * h]))
        s = _H @ self.P @ _H.T + r
        k = np.linalg.solve(s, (self.P @ _H.T).T).T
        self.x = self.x + k @ (to_xyah(box) - _H @ self.x)
        self.P = (np.eye(8) - k @ _H) @ self.P

    @property
    def box(self) -> np.ndarray:
        return to_xyxy(self.x)
