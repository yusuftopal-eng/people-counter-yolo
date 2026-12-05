"""peoplecount VIDEO --line ... [--zone ...]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .counting import LineCounter, Zone, parse_points
from .detector import YoloxDetector
from .models import MODELS, model_path
from .pipeline import run, save
from .tracker import ByteTracker
from .video import frames


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="peoplecount", description="Count people crossing lines and standing in zones.")
    ap.add_argument("source", help="video file, stream URL (rtsp://, http://) or camera index (0)")
    ap.add_argument("--line", action="append", default=[], metavar="[NAME=]x1,y1,x2,y2",
                    help="counting line; fractions of the frame (0-1) or pixels. Repeatable.")  # fmt: skip
    ap.add_argument("--zone", action="append", default=[], metavar="[NAME=]x1,y1,x2,y2,x3,y3,...",
                    help="polygon to measure occupancy and dwell time. Repeatable.")  # fmt: skip
    ap.add_argument("--model", default="s", help=f"{', '.join(MODELS)} or a path to a YOLOX .onnx (default: s)")
    ap.add_argument("--out", type=Path, default=Path("output"), help="folder for video, CSVs and summary")
    ap.add_argument("--no-video", action="store_true", help="skip writing the annotated video (faster)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument(
        "--plain-iou", action="store_true", help="disable ByteTrack's low-score association (for comparison)"
    )
    args = ap.parse_args(argv)

    if not args.line and not args.zone:
        ap.error("give at least one --line or --zone")
    try:
        return _run(ap, args)
    except (FileNotFoundError, ValueError, RuntimeError) as e:  # bad path, model name, download problem
        ap.exit(2, f"peoplecount: error: {e}\n")


def _run(ap: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    _, _, width, height, _ = frames(args.source)

    def named(spec: str, prefix: str, i: int) -> tuple[str, str]:
        return spec.split("=", 1) if "=" in spec else (f"{prefix}{i + 1}", spec)  # type: ignore[return-value]

    lines = []
    for i, spec in enumerate(args.line):
        name, coords = named(spec, "line", i)
        pts = parse_points(coords, width, height)
        if len(pts) != 2:
            ap.error(f"--line needs exactly two points: {spec}")
        lines.append(LineCounter(name, pts[0], pts[1]))
    zones = []
    for i, spec in enumerate(args.zone):
        name, coords = named(spec, "zone", i)
        pts = parse_points(coords, width, height)
        if len(pts) < 3:
            ap.error(f"--zone needs at least three points: {spec}")
        zones.append(Zone(name, pts))

    detector = YoloxDetector(model_path(args.model), threads=args.threads)

    def progress(n: int, total: int, _img) -> None:
        if n % 25 == 0:
            print(f"\r{n}/{total or '?'} frames", end="", file=sys.stderr, flush=True)

    result = run(
        args.source, detector, lines, zones,
        out_video=None if args.no_video else args.out / "annotated.mp4",
        tracker=ByteTracker(second_stage=not args.plain_iou),
        max_frames=args.max_frames,
        on_frame=progress,
    )  # fmt: skip
    print(file=sys.stderr)
    save(result, args.out)
    print(json.dumps(result.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
