"""
Person detection with YOLOX (Apache-2.0) through ONNX Runtime — no PyTorch, runs on CPU.

YOLOX's exported ONNX returns raw grid outputs; boxes are decoded here exactly as in the YOLOX reference demo:
center = (offset + grid cell) * stride, size = exp(log-size) * stride, score = objectness * class probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PERSON = 0  # COCO class id


@dataclass(frozen=True)
class Detections:
    boxes: np.ndarray  # (N, 4) x1, y1, x2, y2 in frame pixels
    scores: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.scores)


def letterbox(frame: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """Resize keeping aspect ratio and pad to size x size with gray (114), as YOLOX was trained."""
    h, w = frame.shape[:2]
    ratio = min(size / h, size / w)
    resized = cv2.resize(frame, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, ratio


def decode(raw: np.ndarray, size: int, strides: tuple[int, ...] = (8, 16, 32)) -> np.ndarray:
    """(N, 85) raw outputs -> boxes as cx, cy, w, h in letterboxed pixels, plus scores."""
    grids, expanded = [], []
    for stride in strides:
        n = size // stride
        xv, yv = np.meshgrid(np.arange(n), np.arange(n))
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        expanded.append(np.full((n * n, 1), stride))
    grid = np.concatenate(grids)
    stride = np.concatenate(expanded)
    out = raw.copy()
    out[:, :2] = (out[:, :2] + grid) * stride
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    order = scores.argsort()[::-1]
    keep = []
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return np.array(keep, dtype=int)


class YoloxDetector:
    def __init__(self, model: Path | str, threads: int = 0, min_score: float = 0.1, nms_iou: float = 0.5) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2])  # 416 for nano/tiny, 640 for s/m/l/x
        self.min_score = min_score  # low on purpose: the tracker uses low-score boxes to keep occluded people
        self.nms_iou = nms_iou

    def __call__(self, frame: np.ndarray) -> Detections:
        img, ratio = letterbox(frame, self.size)
        blob = img.transpose(2, 0, 1)[None].astype(np.float32)  # BGR, 0-255, no normalisation (YOLOX >= 0.1.1)
        raw = self.session.run(None, {self.input_name: blob})[0][0]
        out = decode(raw, self.size)
        scores = out[:, 4] * out[:, 5 + PERSON]
        mask = scores >= self.min_score
        if not mask.any():
            return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        cx, cy, w, h = (out[mask, i] for i in range(4))
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) / ratio
        scores = scores[mask]
        keep = nms(boxes, scores, self.nms_iou)
        fh, fw = frame.shape[:2]
        boxes = boxes[keep]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, fw)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, fh)
        return Detections(boxes.astype(np.float32), scores[keep].astype(np.float32))
