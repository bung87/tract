#!/bin/sh
# Build and run the Nim test suite. Used by `nimble test`.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p .nimcache/test-bin
NIM="${NIM:-nim}"
for t in tests/tcore.nim tests/tfixtures.nim tests/tmobilenet.nim tests/tkokoro_ops.nim tests/tfusion.nim tests/tkernels.nim; do
  name="$(basename "$t" .nim)"
  echo "=== $t ==="
  "$NIM" c -r --hints:off --warnings:off --path:src \
    --nimcache:.nimcache/test-"$name" -o:.nimcache/test-bin/"$name" "$t"
done
