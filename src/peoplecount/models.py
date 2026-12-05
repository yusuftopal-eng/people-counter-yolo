"""YOLOX ONNX weights from the official Megvii release (Apache-2.0), downloaded once and checksum-verified."""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
MODELS = {
    # name: (sha256, MB, input size)
    "nano": ("c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d", 3.7, 416),
    "tiny": ("427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7", 20, 416),
    "s": ("c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063", 36, 640),
}
DEFAULT_DIR = Path.home() / ".cache" / "peoplecount"


def model_path(name: str, directory: Path = DEFAULT_DIR) -> Path:
    if Path(name).suffix == ".onnx":
        return Path(name)  # a local model file
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose {', '.join(MODELS)} or pass a .onnx path")
    path = directory / f"yolox_{name}.onnx"
    if path.exists():
        return path
    directory.mkdir(parents=True, exist_ok=True)
    url = f"{RELEASE}/yolox_{name}.onnx"
    print(f"downloading {url} ({MODELS[name][1]} MB)", file=sys.stderr)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != MODELS[name][0]:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {url}")
    tmp.replace(path)
    return path
