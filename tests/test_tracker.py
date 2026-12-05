import numpy as np

from peoplecount.detector import Detections
from peoplecount.kalman import KalmanBox
from peoplecount.simulate import evaluate, make
from peoplecount.tracker import ByteTracker, iou_matrix


def dets(*items):
    boxes = np.array([b for b, _ in items], np.float32).reshape(-1, 4)
    return Detections(boxes, np.array([s for _, s in items], np.float32))


def walker(x, y=300.0, w=40.0, h=100.0):
    return [x, y - h, x + w, y]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b)[0], [1, 1 / 3, 0])


def test_kalman_learns_velocity():
    kf = KalmanBox(np.array(walker(0)))
    for i in range(1, 15):
        kf.predict()
        kf.update(np.array(walker(5 * i)))
    kf.predict()
    assert abs(kf.box[0] - 75) < 2  # predicts where the next step will be


def test_track_is_confirmed_after_min_hits_and_keeps_its_id():
    tr = ByteTracker(min_hits=3)
    out = [tr.update(dets((walker(10 + 4 * i), 0.9))) for i in range(10)]
    assert out[0] == [] and out[1] == []  # tentative
    assert {t.id for frame in out[2:] for t in frame} == {1}


def test_noise_does_not_start_tracks():
    tr = ByteTracker()
    for i in range(20):
        tr.update(dets((walker(100 + 37 * (i % 5), 400), 0.3)))  # low score, jumping around
    assert tr.tracks == []


def test_identity_survives_a_short_gap():
    tr = ByteTracker()
    for i in range(10):
        tr.update(dets((walker(10 + 4 * i), 0.9)))
    for _ in range(10, 18):  # 8 frames without any detection (fully hidden)
        assert tr.update(dets()) == []
    back = tr.update(dets((walker(10 + 4 * 18), 0.9)))
    assert [t.id for t in back] == [1]


def test_low_score_detection_keeps_a_partly_hidden_person():
    byte, plain = ByteTracker(), ByteTracker(second_stage=False)
    for i in range(10):
        for tr in (byte, plain):
            tr.update(dets((walker(10 + 4 * i), 0.9)))
    hidden = dets((walker(10 + 4 * 10), 0.3))  # still detected, but with a low score
    assert [t.id for t in byte.update(hidden)] == [1]
    assert plain.update(hidden) == []  # plain IoU tracking drops the box and coasts


def test_lost_tracks_are_eventually_removed():
    tr = ByteTracker(max_missed=5)
    for i in range(5):
        tr.update(dets((walker(10 + 4 * i), 0.9)))
    for _ in range(7):
        tr.update(dets())
    assert tr.tracks == []


def test_simulated_street_counts_almost_every_crossing():
    score = evaluate(make(seed=3), ByteTracker())
    assert score.true_crossings > 20
    assert score.count_error <= 3
