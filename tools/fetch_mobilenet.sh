#!/bin/sh
# Download the MobileNetV2 ONNX model and the grace_hopper raw input used by
# tests/tmobilenet.nim (and the example) into tests/data/.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/tests/data"
mkdir -p "$DATA"

MODEL_PATH="$DATA/mobilenetv2-7.onnx"
INPUT_PATH="$DATA/grace_hopper_3_224_224.f32.raw"
MODEL_URL="${TRACT_MOBILENET_URL:-https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx}"
INPUT_URL="${TRACT_HOPPER_URL:-https://github.com/sonos/tract/raw/main/api/tests/grace_hopper_3_224_224.f32.raw}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "Downloading MobileNetV2 model..."
  curl -L --fail --retry 3 -o "$MODEL_PATH.part" "$MODEL_URL"
  mv "$MODEL_PATH.part" "$MODEL_PATH"
else
  echo "Model already present: $MODEL_PATH"
fi

if [ ! -f "$INPUT_PATH" ]; then
  echo "Downloading grace_hopper input..."
  curl -L --fail --retry 3 -o "$INPUT_PATH.part" "$INPUT_URL"
  mv "$INPUT_PATH.part" "$INPUT_PATH"
else
  echo "Input already present: $INPUT_PATH"
fi

echo "Ready:"
ls -l "$MODEL_PATH" "$INPUT_PATH"
