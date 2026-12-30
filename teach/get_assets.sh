#!/bin/sh
set -eu
D="${TEACH:-/tmp/teach}"
mkdir -p "$D/src"
curl -fL --retry 3 https://huggingface.co/unileon-robotics/YOLO8-ONNX/resolve/main/yolov8n-seg.onnx -o "$D/u.onnx"
for k in MOT17 MOT20;do
  curl -fL --retry 3 "https://motchallenge.net/data/${k}Labels.zip" -o "$D/${k}labels.zip"
done
for k in MOT17-02 MOT17-04 MOT17-05 MOT17-10 MOT17-13 MOT20-01 MOT20-02 MOT20-03 MOT20-05;do
  curl -fL --retry 3 "https://motchallenge.net/sequenceVideos/${k}-raw.webm" -o "$D/src/${k}.webm"
done
