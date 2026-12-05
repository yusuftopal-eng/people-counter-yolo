import pytest

from peoplecount.counting import LineCounter, Zone, parse_points, point_in_polygon


def walk(counter, track_id, xs, y=100.0):
    return [c for f, x in enumerate(xs) if (c := counter.update(track_id, (x, y), f, 10))]


def walk_y(counter, track_id, ys, x=100.0):
    return [c for f, y in enumerate(ys) if (c := counter.update(track_id, (x, y), f, 10))]


def test_crossing_directions():
    line = LineCounter("door", (50, 0), (50, 200))  # drawn top to bottom: "in" is moving right
    assert [c.direction for c in walk(line, 1, [20, 40, 60, 80])] == ["in"]
    assert [c.direction for c in walk(line, 2, [80, 60, 40, 20])] == ["out"]
    up = LineCounter("hall", (0, 50), (200, 50))  # drawn left to right: "in" is moving up
    assert [c.direction for c in walk_y(up, 3, [90, 70, 30, 10])] == ["in"]
    assert line.counts == {"in": 1, "out": 1}


def test_jitter_on_the_line_is_not_counted():
    line = LineCounter("door", (50, 0), (50, 200), margin=6)
    events = walk(line, 1, [70, 52, 48, 53, 47, 51, 49, 30])  # wobbling inside the dead band, then crossing once
    assert len(events) == 1 and line.counts["out"] == 1


def test_walking_past_the_end_of_the_segment_is_not_a_crossing():
    line = LineCounter("door", (50, 0), (50, 100))
    assert walk(line, 1, [80, 20], y=300) == []


def test_crossing_back_counts_both_ways():
    line = LineCounter("door", (50, 0), (50, 200))
    walk(line, 1, [80, 20, 80])
    assert line.counts == {"in": 1, "out": 1}


def test_forgotten_tracks_start_fresh():
    line = LineCounter("door", (50, 0), (50, 200))
    walk(line, 1, [80])
    line.forget(alive=set())
    assert walk(line, 1, [20]) == []  # no previous side -> no crossing


def test_zone_occupancy_peak_and_dwell():
    zone = Zone("kasa", [(0, 0), (100, 0), (100, 100), (0, 100)])
    zone.update({1: (50, 50), 2: (200, 50)}, 0)
    zone.update({1: (50, 50), 2: (60, 60)}, 10)
    assert (zone.occupancy, zone.peak) == (2, 2)
    zone.update({2: (60, 60)}, 30)  # person 1 left after 30 frames
    zone.close(40)
    assert sorted(zone.dwell_frames) == [30, 30]


def test_point_in_concave_polygon():
    poly = [(0, 0), (10, 0), (10, 10), (5, 5), (0, 10)]
    assert point_in_polygon((2, 2), poly)
    assert not point_in_polygon((5, 8), poly)


def test_parse_points_relative_and_pixels():
    assert parse_points("0.5,0,0.5,1", 800, 600) == [(400, 0), (400, 600)]
    assert parse_points("10,20,30,40", 800, 600) == [(10, 20), (30, 40)]
    with pytest.raises(ValueError):
        parse_points("1,2,3", 800, 600)
