# Changelog

## Unreleased

- Performance: major CPU convolution speedup.
  - On macOS, float32 group-1 1x1 convolutions and im2col GEMMs use Accelerate
    AMX `cblas_sgemm` (`src/tract/amx.nim`) with outer `parallelFor` band
    splitting, thread-local single-threaded BLAS (`BLASSetThreading`, macOS 15+,
    dynamically resolved with main-thread fallback) and per-band fused
    bias/activation/residual epilogue; `-d:tractNoAmx` opts out to pure Nim.
  - Fixed worker spin hang at pool shutdown when a worker skipped a closed job
    generation without updating `seenGen`.
  - Vector-FMA (NEON) 4x16 tiled 1x1 convolution kernel, K-unrolled, with
    compile-time specialized activation/residual epilogues.
  - im2col + GEMM path for group-1 convolutions with other kernels, strides,
    dilations or padding; branch-free pad-1 kernel for depthwise 3x3.
  - Parallel execution via a persistent worker pool (`src/tract/parallel.nim`):
    spatial-tile / output-channel / depthwise-plane splitting, lock-free hot
    dispatch/join path (packed generation/count gate atomic, bounded spinning
    before condition-variable fallback, cached thread-count resolution),
    performance-core default thread count on Apple Silicon, and
    `--threads N` / `TRACT_THREADS` overrides.
  - Additional platform-independent kernels and runtime improvements:
    stride-2 pad-1 depthwise 3x3 kernel vectorized with constant stride 2
    (`ld2` interleaved loads), K-vectorized GEMV path for 1x1 convolutions on
    1x1 spatial maps, vectorized global average pooling, `ChunkMult` default
    reduced to 4, and flat slot table with last-use release of intermediate
    tensors in `runModel`.
  - Optimizer fuses Conv + Relu/Clip and Conv + residual Add into the conv
    epilogue; release-build runtime checks disabled inside kernel modules.
- Added `newTensorRaw` for kernels that overwrite every output element.

## 0.1.0 - 2026-12-21

Initial public release.

- Pure-Nim, dependency-free port of Sonos' tract inference engine focused on
  ONNX CPU inference.
- Hand-written ONNX protobuf parser and importer supporting ~90 operators,
  legacy and modern opset forms, initializers and external tensor data.
- Typed `Model`/`Node`/`Edge` graph, symbolic `Dim`/`Fact` shape inference,
  and tract-style `onnx().load(...)` -> `analyse` -> `intoRunnable` -> `run` API.
- Optimizer: constant folding, identity and inference-mode Dropout elimination,
  BatchNorm->Conv folding (shared-initializer safe), dead code elimination.
- CPU runtime kernels, `.npy` and raw f32 I/O, and the `tract` CLI
  (`info`, `dump`, `run`, `bench`).
- Test suite: core API tests, 25 ONNX fixture models / 189 outputs compared
  against onnxruntime golden outputs, and MobileNetV2 on `grace_hopper`
  (argmax 652).
