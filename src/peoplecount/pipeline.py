"""Video in -> detections -> tracks -> counts -> annotated video, events and a summary."""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .counting import Crossing, LineCounter, Zone
from .detector import Detections
from .draw import annotate
from .tracker import ByteTracker
from .video import Writer, frames


@dataclass
class Result:
    frames: int
    seconds: float
    processing_fps: float
    unique_people: int
    lines: dict[str, dict[str, int]]
    zones: dict[str, dict[str, float]]
    crossings: list[Crossing] = field(default_factory=list)
    occupancy: list[dict[str, float]] = field(default_factory=list)  # one row per second

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("crossings")
        d.pop("occupancy")
        return d


def run(
    source: str,
    detector: Callable[[np.ndarray], Detections],
    lines: list[LineCounter],
    zones: list[Zone],
    out_video: Path | None = None,
    tracker: ByteTracker | None = None,
    max_frames: int | None = None,
    on_frame: Callable[[int, int, np.ndarray], None] | None = None,
) -> Result:
    it, fps, width, height, total = frames(source)
    tracker = tracker or ByteTracker()
    writer = Writer(out_video, fps, width, height) if out_video else None
    crossings: list[Crossing] = []
    occupancy: list[dict[str, float]] = []
    seen: set[int] = set()
    n = 0
    started = time.perf_counter()
    window: list[float] = []
    try:
        for n, frame in enumerate(it, start=1):
            if max_frames and n > max_frames:
                n -= 1
                break
            t0 = time.perf_counter()
            tracks = tracker.update(detector(frame))
            feet = {t.id: t.foot for t in tracks}
            seen.update(feet)
            for t in tracks:
                for ln in lines:
                    if (c := ln.update(t.id, t.foot, n, fps)) is not None:
                        crossings.append(c)
            alive = {t.id for t in tracker.tracks}
            for ln in lines:
                ln.forget(alive)
            for z in zones:
                z.update(feet, n)
            if n % max(1, round(fps)) == 0:
                occupancy.append(
                    {"seconds": round(n / fps, 1), "people": len(tracks), **{z.name: z.occupancy for z in zones}}
                )
            window = [*window[-29:], time.perf_counter() - t0]
            if writer or on_frame:
                img = annotate(frame, tracks, lines, zones, 1 / (sum(window) / len(window)))
                if writer:
                    writer.write(img)
                if on_frame:
                    on_frame(n, total, img)
    finally:
        if writer:
            writer.close()
    for z in zones:
        z.close(n)
    elapsed = time.perf_counter() - started
    return Result(
        frames=n,
        seconds=round(n / fps, 2),
        processing_fps=round(n / elapsed, 1) if elapsed else 0.0,
        unique_people=len(seen),
        lines={ln.name: dict(ln.counts) for ln in lines},
        zones={
            z.name: {
                "peak": z.peak,
                "average_dwell_seconds": round(float(np.mean(z.dwell_frames)) / fps, 1) if z.dwell_frames else 0.0,
                "visits": len(z.dwell_frames),
            }
            for z in zones
        },
        crossings=crossings,
        occupancy=occupancy,
    )


def save(result: Result, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(result.summary(), indent=2), encoding="utf-8")
    with (directory / "crossings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "seconds", "track_id", "line", "direction"])
        w.writerows([c.frame, c.seconds, c.track_id, c.line, c.direction] for c in result.crossings)
    if result.occupancy:
        with (directory / "occupancy.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(result.occupancy[0]))
            w.writeheader()
            w.writerows(result.occupancy)
