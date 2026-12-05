from pathlib import Path

import cv2
import numpy as np
import pytest

from peoplecount.detector import Detections, decode, letterbox, nms

MODEL = Path.home() / ".cache" / "peoplecount" / "yolox_nano.onnx"


def test_letterbox_keeps_aspect_ratio_and_pads_gray():
    frame = np.zeros((300, 600, 3), np.uint8)
    img, ratio = letterbox(frame, 416)
    assert img.shape == (416, 416, 3)
    assert ratio == pytest.approx(416 / 600)
    assert (img[300:, :] == 114).all()  # padding below the resized 208-pixel-high image


def test_decode_uses_grid_and_stride():
    size = 64  # grids of 8x8, 4x4, 2x2 -> 84 anchors
    raw = np.zeros((84, 85), np.float32)
    raw[9, :4] = [0.5, 0.5, np.log(2), np.log(3)]  # anchor 9 = cell (1, 1) of the stride-8 grid
    out = decode(raw, size)
    assert out[9, :4] == pytest.approx([(0.5 + 1) * 8, (0.5 + 1) * 8, 16, 24])
    assert out[64, :2] == pytest.approx([0, 0])  # first anchor of the stride-16 grid


def test_nms_suppresses_overlaps_and_keeps_separate_boxes():
    boxes = np.array([[0, 0, 10, 20], [1, 1, 11, 21], [50, 50, 60, 70]], np.float32)
    scores = np.array([0.6, 0.9, 0.5], np.float32)
    assert list(nms(boxes, scores, 0.5)) == [1, 2]


def test_detections_len():
    assert len(Detections(np.zeros((3, 4)), np.zeros(3))) == 3


@pytest.mark.skipif(not MODEL.exists(), reason="YOLOX nano not downloaded (peoplecount downloads it on first use)")
def test_real_model_finds_a_drawn_person_free_frame_empty():
    from peoplecount.detector import YoloxDetector

    det = YoloxDetector(MODEL)
    empty = np.full((480, 640, 3), 200, np.uint8)
    cv2.rectangle(empty, (100, 100), (200, 200), (30, 30, 30), -1)
    assert (det(empty).scores > 0.5).sum() == 0
