# people-counter-yolo

[![CI](https://github.com/yusuftopal-eng/people-counter-yolo/actions/workflows/ci.yml/badge.svg)](https://github.com/yusuftopal-eng/people-counter-yolo/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED)
![License](https://img.shields.io/badge/license-MIT-green)

Counts people in video: how many **crossed a line in each direction**, how many **stand in a zone** right now and how
long they stayed. YOLOX detects people, a ByteTrack-style tracker follows them, and everything runs on a CPU through
ONNX Runtime — no PyTorch, no GPU, no AGPL dependencies. Works on files, RTSP/HTTP streams and webcams.

![Annotated output](docs/demo.gif)

```console
$ peoplecount samples/vtest.avi --line "crossing=0.45,0.30,0.62,0.78" --zone "junction=0.55,0.30,0.98,0.18,1.0,0.42,0.68,0.55"
{
  "frames": 795,
  "processing_fps": 6.8,
  "unique_people": 36,
  "lines": { "crossing": { "in": 13, "out": 14 } },
  "zones": { "junction": { "peak": 4, "average_dwell_seconds": 3.8, "visits": 32 } }
}
```

Outputs in `output/`: `annotated.mp4` (H.264, plays in browsers), `crossings.csv` (every crossing with time, track
and direction), `occupancy.csv` (people per second, per zone) and `summary.json`.

## How it works

```mermaid
flowchart LR
  V[video / stream / camera] --> D[YOLOX<br/>person boxes + scores]
  D --> T[tracker<br/>Kalman + Hungarian,<br/>two-stage association]
  T --> L[line counter<br/>in / out]
  T --> Z[zones<br/>occupancy, dwell]
  L --> O[annotated video, CSV, JSON]
  Z --> O
```

- **Detection — YOLOX via ONNX Runtime.** The official YOLOX ONNX exports return raw grid outputs; boxes are decoded
  here (cell offset + grid × stride, exp(size) × stride, objectness × class score), then non-maximum suppression.
  Weights are downloaded once from the YOLOX release and checked against pinned SHA-256 hashes.
- **Tracking — ByteTrack-style.** A constant-velocity Kalman filter predicts each person's box; the Hungarian
  algorithm matches predictions to detections by IoU. Following ByteTrack, tracks first get the confident detections
  and then the still-unmatched ones get a second chance with **low-score** boxes — a person half hidden behind someone
  else is often detected, just with a low score. New tracks need 3 consecutive hits, so a single false detection never
  becomes a "person"; a confirmed track survives 30 missed frames of full occlusion.
- **Counting — on the feet.** Lines and zones are evaluated at the bottom-centre of each box, where the person
  stands, so a line drawn on the floor works regardless of height and perspective. A ±6 px dead band around the line
  absorbs box jitter (no double counts from someone standing on the line); walking past the end of the segment is not
  a crossing; tracks that disappear are forgotten.

## Speed

On the 768×576 sample, 2 CPU threads, without writing video:

| Model | Input | Size | Speed | Crossings counted (in / out) |
|---|---|---|---|---|
| YOLOX-nano | 416 | 3.7 MB | **58 fps** | 13 / 13 |
| YOLOX-tiny | 416 | 20 MB | 21 fps | 13 / 13 |
| YOLOX-s (default) | 640 | 36 MB | 7 fps | 13 / 14 |

All three agree on this scene, but that is agreement, not accuracy: there is no hand-labelled ground truth for this
video. `nano` is the choice for live streams on a laptop; `s` is more reliable for small or distant people.

## Tracker evaluation

Without labelled video, the tracker and counter are tested on a **synthetic street** ([`simulate.py`](src/peoplecount/simulate.py)):
people walk across the frame with perspective, the fake detector adds box noise, misses 8% of detections, gives
partly hidden people low scores and produces occasional false positives. Ground truth is exact, so errors can be
counted. `uv run python scripts/benchmark_tracker.py`:

| Tracker (20 scenes, 600 people, 566 true crossings) | Counting error | ID switches | Track IDs created |
|---|---|---|---|
| ByteTrack-style (default) | **31** (5.5%) | 515 | **767** |
| Plain IoU (`--plain-iou`) | 37 (6.5%) | **318** | 800 |

The low-score second pass did what it is for — fewer broken tracks and fewer counting errors — but it **also caused
more identity swaps** between people who overlap: when one box is shared, the second pass can hand the hidden
person's low-score box to the wrong track. For counting, the default is the better trade; for re-identifying
individuals it is not, and fixing it needs appearance features (as in DeepSORT/BoT-SORT), which this project leaves
out to stay fast on CPU. Note too that a simulation only tests what it models.

## Usage

```bash
uv sync
bash scripts/sample_video.sh                       # pedestrian sample from the OpenCV repository
uv run peoplecount samples/vtest.avi --line 0.45,0.30,0.62,0.78
uv run peoplecount rtsp://camera/stream --model nano --line "kapi=120,400,520,380" --no-video
uv run peoplecount 0 --zone 0.1,0.1,0.5,0.1,0.5,0.9,0.1,0.9   # webcam
```

| Option | |
|---|---|
| `--line [NAME=]x1,y1,x2,y2` | counting line; fractions of the frame (0–1) or pixels; repeatable |
| `--zone [NAME=]x1,y1,…` | polygon for occupancy and dwell time; repeatable |
| `--model nano\|tiny\|s\|path.onnx` | detector (default `s`) |
| `--no-video`, `--max-frames N`, `--threads N`, `--out DIR` | |
| `--plain-iou` | turn off the low-score association (for comparison) |

**Direction:** "in" is the side the arrow on the video points to. For a line drawn left to right that is moving up
the image; drawn top to bottom, moving right. Swap the two points to flip it.

As a library:

```python
from peoplecount.counting import LineCounter
from peoplecount.detector import YoloxDetector
from peoplecount.models import model_path
from peoplecount.pipeline import run

result = run("shop.mp4", YoloxDetector(model_path("nano")), [LineCounter("door", (100, 400), (500, 400))], [])
print(result.lines, len(result.crossings))
```

## Tests

`uv run pytest` — 23 tests: box decoding against the YOLOX grid/stride layout, letterboxing and NMS; the Kalman filter
learning velocity; tracks confirmed after 3 hits, noise never becoming a track, identity kept through an 8-frame gap,
the low-score association keeping a partly hidden person that plain IoU drops; line directions, the jitter dead band,
segment ends, zones and concave polygons; an end-to-end run on a generated video with a fake detector; and the real
YOLOX-nano model (CI downloads it).

## Limitations

- No appearance model: people who overlap closely can swap IDs (see above). Counts are more robust than identities.
- A fixed camera is assumed; the line and zones are in image coordinates.
- Very crowded scenes (people heavily overlapping for long) are where IoU-based tracking breaks down.
- Privacy: this counts people; it does not identify them. Check local law (KVKK/GDPR) before pointing a camera at a
  public space, and prefer `--no-video` so no footage is stored.

## Credits and licenses

Code: MIT. [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) by Megvii (Apache-2.0) — model weights are
downloaded from its releases, not included. Tracking approach after [ByteTrack](https://arxiv.org/abs/2110.06864)
(Zhang et al., ECCV 2022). Demo footage: `vtest.avi` from the OpenCV samples (PETS 2009 benchmark data), not included.

## Türkçe özet

Videoda insan sayan bir araç: bir çizgiyi hangi yönde kaç kişinin geçtiğini, bir bölgede şu an kaç kişi olduğunu ve
ne kadar kaldıklarını ölçüyor. İnsanları YOLOX (Apache-2.0) tespit ediyor, ByteTrack tarzı bir takipçi (Kalman
filtresi + Macar algoritması + düşük skorlu tespitlerle ikinci eşleştirme) izliyor; her şey ONNX Runtime ile
CPU'da çalışıyor, PyTorch ve GPU gerekmiyor. Ultralytics yerine YOLOX seçildi çünkü Ultralytics AGPL lisanslı.
Sayım ayak hizasında (kutunun alt ortası) yapılıyor, çizgi etrafındaki ölü bölge titremeden kaynaklanan çift
sayımı önlüyor. Sentetik bir sokak simülasyonunda düşük skorlu ikinci eşleştirme sayım hatasını ve kopan izleri
azalttı ama üst üste binen kişilerde kimlik karışmasını artırdı; README bunu açıkça raporluyor. nano model 2
çekirdekte saniyede 58 kare işliyor.
