"""Annotated output frames."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from .counting import LineCounter, Zone
from .tracker import Track


def color(track_id: int) -> tuple[int, int, int]:
    """Stable, well-separated colour per id (golden-ratio hue steps), BGR."""
    r, g, b = colorsys.hsv_to_rgb((track_id * 0.618034) % 1, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def label(img: np.ndarray, text: str, org: tuple[int, int], fg=(255, 255, 255), bg=(20, 20, 20), scale=0.5) -> None:
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - h - base - 2), (x + w + 6, y + 2), bg, -1)
    cv2.putText(img, text, (x + 3, y - base + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)


def annotate(
    frame: np.ndarray, tracks: list[Track], lines: list[LineCounter], zones: list[Zone], fps: float | None
) -> np.ndarray:
    img = frame.copy()
    if zones:
        overlay = img.copy()
        for z in zones:
            pts = np.array(z.polygon, np.int32)
            cv2.fillPoly(overlay, [pts], (255, 180, 60))
        img = cv2.addWeighted(overlay, 0.18, img, 0.82, 0)
        for z in zones:
            pts = np.array(z.polygon, np.int32)
            cv2.polylines(img, [pts], True, (255, 180, 60), 2, cv2.LINE_AA)
            label(
                img,
                f"{z.name}: {z.occupancy}",
                (int(pts[:, 0].min()) + 4, int(pts[:, 1].min()) + 20),
                bg=(160, 100, 20),
            )

    for t in tracks:
        c = color(t.id)
        x1, y1, x2, y2 = (int(v) for v in t.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
        if len(t.trail) > 1:
            cv2.polylines(img, [np.array(t.trail, np.int32)], False, c, 2, cv2.LINE_AA)
        label(img, f"#{t.id}", (x1, y1), bg=c, fg=(0, 0, 0))

    for ln in lines:
        p1 = tuple(int(v) for v in ln.p1)
        p2 = tuple(int(v) for v in ln.p2)
        cv2.line(img, p1, p2, (60, 220, 255), 3, cv2.LINE_AA)
        # arrow towards the "in" side: the normal (dy, -dx), the side where LineCounter's signed distance is positive
        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        n = np.hypot(dx, dy) or 1
        tip = (int(mx + dy / n * 28), int(my - dx / n * 28))
        cv2.arrowedLine(img, (mx, my), tip, (60, 220, 255), 2, cv2.LINE_AA, tipLength=0.35)

    y = 24
    for ln in lines:
        label(img, f"{ln.name}  in {ln.counts['in']}  out {ln.counts['out']}", (10, y), scale=0.6)
        y += 26
    hud = f"people {len(tracks)}" + (f"  {fps:.0f} fps" if fps else "")
    label(img, hud, (10, y), scale=0.6)
    return img
