#!/usr/bin/env bash
# Downloads the pedestrian sample used in the README (OpenCV's samples/data/vtest.avi, from the PETS 2009 benchmark).
set -euo pipefail
mkdir -p samples
curl -fsSL -o samples/vtest.avi https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
echo "samples/vtest.avi"
