# Changelog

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
