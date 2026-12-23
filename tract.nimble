# Package
version       = "0.2.0"
author        = "bung87"
description   = "Nim port of tract: a tiny, no-nonsense, self-contained neural network inference engine (ONNX)"
license       = "MIT or Apache-2.0"
srcDir        = "src"
bin           = @["tract"]
skipDirs      = @["tests", "examples", "tools", ".github", ".workbuddy", ".nimcache"]

# Dependencies
requires "nim >= 2.0.0"

task test, "Run the test suite (core, ONNX fixtures, optional MobileNetV2)":
  exec "sh tools/run_tests.sh"

task testModels, "Regenerate ONNX fixtures and golden outputs (needs python + onnx + onnxruntime + numpy)":
  exec "python3 tools/gen_fixtures.py"

task mobilenet, "Download MobileNetV2 test model and grace_hopper input":
  exec "sh tools/fetch_mobilenet.sh"
