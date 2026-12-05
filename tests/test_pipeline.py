import csv
import json

import cv2
import numpy as np

from peoplecount.counting import LineCounter, Zone
from peoplecount.detector import Detections
from peoplecount.pipeline import run, save


def make_video(path, frames=40, w=320, h=240):
    """A dark square walking left to right; the fake detector below finds it by thresholding."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for f in range(frames):
        img = np.full((h, w, 3), 220, np.uint8)
        x = 10 + f * 7
        cv2.rectangle(img, (x, 80), (x + 30, 180), (20, 20, 20), -1)
        out.write(img)
    out.release()


def dark_blob(frame):
    ys, xs = np.nonzero(frame[:, :, 0] < 100)
    if not len(xs):
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
    return Detections(np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], np.float32), np.array([0.9], np.float32))


def test_end_to_end_with_a_fake_detector(tmp_path):
    video = tmp_path / "walk.avi"
    make_video(video)
    line = LineCounter("mid", (160, 0), (160, 240))
    zone = Zone("right", [(200, 0), (320, 0), (320, 240), (200, 240)])
    result = run(str(video), dark_blob, [line], [zone], out_video=tmp_path / "out" / "annotated.mp4")

    assert result.frames == 40 and result.unique_people == 1
    assert result.lines == {"mid": {"in": 1, "out": 0}}  # moving right across a top-to-bottom line
    assert result.zones["right"]["peak"] == 1 and result.zones["right"]["visits"] == 1
    assert (tmp_path / "out" / "annotated.mp4").stat().st_size > 1000

    save(result, tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["lines"]["mid"]["in"] == 1
    rows = list(csv.DictReader((tmp_path / "out" / "crossings.csv").open()))
    assert rows[0]["direction"] == "in" and rows[0]["line"] == "mid"
    assert (tmp_path / "out" / "occupancy.csv").exists()


def test_cli_reports_a_missing_video_without_a_traceback(capsys):
    import pytest

    from peoplecount.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(["missing.mp4", "--line", "0,0.5,1,0.5"])
    assert exit_info.value.code == 2
    assert "cannot open video source" in capsys.readouterr().err
