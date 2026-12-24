# tract (Nim port)

[![CI](https://github.com/bung87/tract/actions/workflows/ci.yml/badge.svg)](https://github.com/bung87/tract/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)

A tiny, no-nonsense, self-contained neural network inference engine for Nim,
ported from Sonos' [tract](https://github.com/sonos/tract) (Rust).

It loads ONNX models with a hand-written protobuf reader, builds a typed
compute graph with symbolic shapes, runs graph optimizations (constant folding,
identity elimination, BatchNorm→Conv folding, dead code elimination) and
executes the result on a portable CPU runtime. It has **no external Nim
dependencies** — only the Nim standard library.

> This is an independent, partial port focused on CPU inference of ONNX
> models. It mirrors tract's pipeline and API style (`onnx().load(...)`,
> `set_input_fact`, `analyse`, `into_model`, `into_runnable`, `spawn_state`,
> `run`) rather than being a line-by-line translation of the Rust crates.

## Requirements

- Nim >= 2.0 (tested with Nim 2.2.12, macOS arm64; portable to Linux)
- Nimble (for `nimble build` / `nimble test`)

## Install / use as a Nimble package

Install straight from GitHub (requires Nim >= 2.0 and Nimble):

```sh
nimble install https://github.com/bung87/tract@#head
```

From a checkout:

```sh
nimble build          # builds the `tract` CLI
nimble test           # runs the test suite
```

To use it from another project, either `nimble develop` inside this directory
or add it as a dependency in your `.nimble` file:

```nim
requires "https://github.com/bung87/tract@#head"
```

Once the package is listed in the [Nimble package directory](https://github.com/nim-lang/packages),
`requires "tract >= 0.1.0"` will work as usual.

## Quick start

```nim
import tract

# Load an ONNX model
let im = onnx().load("mobilenetv2-7.onnx")
echo im.inputCount()               # 1
echo im.inputName(0)              # "data"
echo im.inputFact(0)              # "1,3,224,224,f32"

# Optionally override input facts (symbolic or concrete)
# im.setInputFact("data", parseFact("N,3,224,224,f32"))

im.analyse()                       # shape/dtype inference + output checks
echo im.outputFact(0)              # "1,1000,f32"

let runnable = im.intoRunnable()   # optimize: fold constants, fold BatchNorm...
let state = spawnState(runnable)
let outputs = state.run(@[inputTensor])   # seq[Tensor]
```

`loadOnnx(path)` is shorthand for `onnx().load(path)`, and
`loadOnnxBuffer(data, name)` parses a serialized model held in memory.
`runtimeForName("default")` returns a CPU `Runtime` supporting
`prepare(model)`.

### Core types

- `Tensor` — row-major raw bytes with a `DType` and `shape`; helpers include
  `tensor(shape, data)`, `fromSlice[T]`, `fromRawBytes`, `zeros`, `ones`,
  `full`, `scalar`, `toSeq[T]`, `toFloats`, `convertTo`, `reshape`, `flatten`,
  `allClose`, `at[T]`.
- `DType` — `bool`, `u8/u16/u32/u64`, `i8/i16/i32/i64`, `f16/bf16/f32/f64`,
  with `parseDType("float32")`, `promoteDTypes`, `dtypeSize`.
- `Fact` — a `DType` plus `seq[Dim]`; parses/renders the tract format
  `"1,3,224,224,f32"` and symbolic `"N,3,H,W,f32"` via `parseFact`.
- `Dim` — symbolic dimensions with arithmetic (`+ - * div max min`),
  `evalDim(env)`, `dimConst`, `dimSym`, `dimUnknown`.
- `npy.nim` — `loadNpy(path)` / `saveNpy(t, path)` (v1/v2/v3 headers, numeric
  dtypes, bool, scalar and Fortran-order reading).
- `model.nim` — `Model`, `Node`, `Edge`; build graphs programmatically with
  `newModel()`, `addInput`, `addConst`, `addNode`, `addOutput`,
  `inferModelFacts`, `runModel`. Multi-output ops use output slots on edges.
- `op.nim` / `infer.nim` / `eval*.nim` — typed operator descriptors, shape and
  dtype inference, and CPU kernels.
- `onnx_proto.nim` / `onnx.nim` — protobuf reader and ONNX → `Model` importer
  with an `InferenceModel` wrapper.
- `optim.nim` — constant folding, identity / inference-mode Dropout removal,
  BatchNorm folding into the preceding Conv (fresh weight/bias constants, safe
  when initializers are shared), Conv activation / residual epilogue fusion,
  `MatMul` + bias `Add` fusion into `Gemm`, exact (erf) GELU subgraph recognition,
  `Gemm` + exact GELU epilogue fusion (BiasGelu), residual `Add` +
  `LayerNormalization` fusion (SkipLayerNorm), and dead code elimination
  (shared intermediate nodes are kept whenever other consumers or graph
  outputs still reference them).
- `runtime.nim` — `Runnable`, `State`, `Runtime`.
- `src/tract.nim` — library entry point (re-exports the modules) and the
  `tract` CLI.

### Supported ONNX operators

Element-wise: `Add`, `Sub`, `Mul`, `Div`, `Pow`, `Max`, `Min`, `Mod`, `PRelu`,
`Sum`, `Mean`, `Neg`, `Abs`, `Reciprocal`, `Sqrt`, `Exp`, `Log`, `Ceil`,
`Floor`, `Round`, `Sign`, `Sin`, `Cos`, `Tan`, `Asin`, `Acos`, `Atan`, `Sinh`,
`Cosh`, `Sigmoid`, `Tanh`, `Relu`, `LeakyRelu`, `Elu`, `Selu`, `HardSigmoid`,
`HardSwish`, `Softplus`, `Softsign`, `Gelu`, `Mish`, `Silu`/`Swish`, `Erf`,
`Clip`.

Comparisons/logic: `Equal`, `Greater`, `GreaterOrEqual`, `Less`,
`LessOrEqual`, `And`, `Or`, `Xor`, `Not`, `Where`.

Neural net: `Softmax` (legacy and opset 13+ semantics), `LogSoftmax`,
`MatMul`, `Gemm`, `Conv` (1D convolutions lowered to height-1 2D kernels;
groups, depthwise, dilation, pads, `auto_pad`), `ConvTranspose`,
`MaxPool` (dilations, ceil mode, optional indices output),
`AveragePool` (`count_include_pad`, ceil mode), `GlobalAveragePool`,
`GlobalMaxPool`, `BatchNormalization`, `LayerNormalization`,
`InstanceNormalization`, `LSTM` (`forward`/`reverse`/`bidirectional`,
default Sigmoid/Tanh gates).

Shape/array: `Reshape` (0/-1/allowzero), `Flatten`, `Squeeze`, `Unsqueeze`,
`Transpose`, `Concat`, `Split`, `Slice` (negative indices, steps), `Gather`,
`Pad` (constant/reflect/edge), `Tile`, `Expand`, `Shape` (start/end),
`ConstantOfShape`, `Range`, `Cast`, `Identity`, `Dropout` (inference mode),
`Resize`/`Upsample` (nearest/linear, common coordinate transformation and
nearest modes), `Constant`.

Reductions/indexing: `ReduceSum`, `ReduceMean`, `ReduceMax`, `ReduceMin`,
`ReduceProd`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`,
`ReduceSumSquare`, `ArgMax`, `ArgMin`, `CumSum`, `TopK`,
`ScatterND` (reduction `none`), `ScatterElements` (reduction `none`),
`QuantizeLinear`, `DequantizeLinear`.

Control flow & random: `If` (`then_branch`/`else_branch` subgraphs, outer
tensor scope captured explicitly; output facts follow `then_branch`),
`Loop` (loop-carried values with dynamic `cond`; scan outputs not supported).
`SequenceEmpty`, `SplitToSequence`, `SequenceAt`, `SequenceInsert` (append,
1D elements) and `ConcatFromSequence` (`axis=0`) are lowered to plain tensor
ops for append-only accumulation patterns. `RandomNormalLike` and
`RandomUniformLike` sample from a local deterministic PRNG seeded by `seed`.

Both legacy attribute-based forms (for example opset 7/9/11 `Slice`, `Pad`,
`Clip`, `Squeeze`, `Unsqueeze`, `Split`, `ReduceSum`, `TopK`) and newer
input-based forms are handled by the importer.

### CLI

```sh
nimble build
./tract info  tests/data/mobilenetv2-7.onnx
./tract dump  tests/data/mobilenetv2-7.onnx [--optimize]
./tract run   tests/data/mobilenetv2-7.onnx tests/data/grace_hopper_3_224_224.f32.raw \
              --raw --fact 1,3,224,224,f32 --top 5 --output logits.npy
./tract run   model.onnx input.npy -o output.npy
./tract bench model.onnx input.npy --runs 20 --warmup 2
```

`run` and `bench` accept `.npy` inputs by default; `--raw` reads raw
little-endian bytes whose shape/dtype come from the model input fact or
`--fact`. Multiple inputs can be given with repeated `--input name=file.npy`.

Global option `--threads N` selects the number of worker threads for any
command (also configurable via the `TRACT_THREADS` environment variable or
`setThreadCount` from Nim). By default the worker pool uses the performance
cores on Apple Silicon (and all detected processors elsewhere).

### Performance

`float32` `MatMul`/`Gemm` automatically use system BLAS `cblas_sgemm` on POSIX
platforms when OpenBLAS/BLAS/Accelerate is available at runtime (resolved via
`dlopen`, no compile-time external dependency; `OPENBLAS_NUM_THREADS` controls
BLAS threads), falling back to row-major parallel FMA kernels otherwise.
`-d:tractNoBlas` disables runtime BLAS; `-d:tractNoAmx` skips the macOS AMX
specialization to exercise the BLAS / pure-Nim fallback paths.


The CPU runtime is tuned for convolution-heavy vision models (build with
`nimble build -d:release`):

- 1x1 convolutions use a 4x16 register-blocked tile kernel that compiles to
  NEON FMA instructions, K-unrolled 4x, with compile-time specialized epilogues
  for none / ReLU / Clip and optional fused residual Add.
- On macOS (arm64), float32 group-1 1x1 convolutions and im2col patch GEMMs
  use Apple Accelerate's AMX-backed `cblas_sgemm` (`src/tract/amx.nim`), linking
  the OS-bundled `Accelerate.framework` (no external package dependency).
  Outer parallelization runs on our lock-free worker pool with thread-local
  single-threaded BLAS (`BLASSetThreading`, dynamically resolved on macOS 15+;
  falls back to main-thread `cblas_sgemm` on older macOS or small jobs). Large
  spatial maps split along columns (`HW`), small maps along output rows (`OC`),
  with bias / activation / residual epilogue applied per worker band. Build
  with `-d:tractNoAmx` to force the pure-Nim kernels on macOS.
- 1x1 convolutions on 1x1 feature maps (fully-connected / classifier heads)
  outside the AMX path use a K-vectorized GEMV path with four 4-lane accumulators.
- Group-1 convolutions with other kernel sizes, strides, dilations or padding
  are lowered to im2col + the same 1x1 GEMM kernel; depthwise 3x3 convolutions
  use branch-free pad-1 vector kernels for both stride 1 and stride 2.
- The optimizer fuses Conv + Relu/Clip and Conv + Add (residual) into the
  convolution epilogue, removing most pointwise passes from MobileNetV2-style
  graphs.
- Convolutions are parallelized across spatial tiles, output channels or
  depthwise planes through a persistent worker pool whose hot dispatch and
  join path is lock-free (packed generation/count atomic + bounded spinning
  with condition-variable fallback when idle or on long jobs).
- The graph executor releases intermediate tensors as soon as their last
  consumer finishes and reuses a flat slot table; global average pooling
  uses independent vector accumulators.

Cross-engine end-to-end comparison on MobileNetV2 (`mobilenetv2-7.onnx`,
f32, full graph optimizations enabled, Apple M1, measured back-to-back in
one session):

| Engine / configuration | min (ms) | median (ms) | Speedup vs ORT 1-thread median |
|---|---:|---:|---:|
| **tract (Nim, AMX), 4 performance threads (default)** | **3.34** | **3.48** | **4.37×** |
| **tract (Nim, AMX), 1 thread (`--threads 1`)** | **4.90** | **4.97** | **3.06×** |
| tract (Nim, pure-Nim kernels `-d:tractNoAmx`), 4 threads | 3.83 | 4.17 | 3.65× |
| tract (Nim, pure-Nim kernels `-d:tractNoAmx`), 1 thread | 11.86 | 11.95 | 1.27× |
| ONNX Runtime 1.32 (`CPUExecutionProvider`), 4 threads | 5.14 | 5.27 | 2.89× |
| ONNX Runtime 1.32, default threads (`intra_op = 0`) | 5.13 | 5.49 | 2.77× |
| ONNX Runtime 1.32, 1 thread | 15.04 | 15.22 | 1.00× |
| Rust tract 0.23.12 `-O` (single thread, see notes) | — | 15.91 (mean/run) | 0.96× |

Measurement notes:

- tract: `tract bench --runs 50 --warmup 10` (release build; AMX is enabled by
  default on macOS). The default worker count uses performance cores only.
- ONNX Runtime: `GraphOptimizationLevel.ORT_ENABLE_ALL`, 10 warmup + 50 timed
  runs, `intra_op_num_threads = inter_op_num_threads = N` (0 = library default,
  which spreads across efficiency cores and is slightly slower than 4 threads).
- Rust tract: `tract -O <model> bench -R --max-time 2000` (126 runs). The
  crates.io binary used here was built without multithread support, so only a
  single-thread result is listed; it reports per-iteration mean time over
  random inputs (dense f32 convolution cost is input-value independent).

### Operator and fusion microbenchmarks

`tools/bench_ops.nim` benchmarks Softmax, Transpose, GELU/Erf, LayerNorm and
linear-layer `MatMul`/`Gemm` shapes (including ViT attention shapes) plus fused
graph patterns (`MatMul+Bias`, exact GELU subgraph, `MatMul+Bias+GELU`,
`Residual Add+LayerNorm`), reporting median/min latency, compute node counts,
estimated intermediate tensor allocation and error against the unfused graph:

```sh
mkdir -p /tmp/tract-bench
nim c -d:release --path:src -o:/tmp/tract-bench/bench_ops tools/bench_ops.nim
/tmp/tract-bench/bench_ops --save-ref /tmp/tract-bench/ref --out /tmp/tract-bench/run.json
# After further edits, verify kernels and graphs against the saved golden outputs:
/tmp/tract-bench/bench_ops --check-ref /tmp/tract-bench/ref --out /tmp/tract-bench/run2.json
```

Fused `Gemm` uses `Op.fusedAct = 3` (exact GELU epilogue on Gemm's optional bias
input) and fused `LayerNormalization` uses `Op.fusedAdd` (4th input residual);
both flags are set by the optimizer and validated by explicit runtime checks.

### Cross-engine ViT inference check (`Falconsai/nsfw_image_detection`)

Measured on Apple M1 (macOS arm64, f32, `-d:release`, ONNX opset 17 exported via
`torch.onnx.export`, `[1,3,224,224]` input, back-to-back sequential runs):

| Engine / build | min (ms) | median (ms) |
|---|---:|---:|
| tract before fusion/kernel work (709 optimized nodes) | 247.5 | 249.6 |
| tract with fusion + kernel optimizations (540 nodes) | 103.8 | 110.8 |
| ONNX Runtime (`CPUExecutionProvider`, 4 threads) | 116.3 | 118.0 |

Max logit difference vs ORT across four test inputs is `< 1.5e-6`; MobileNetV2
median is unchanged (3.51 ms vs 3.52 ms). Non-AMX fallback (`-d:tractNoAmx`) is
covered by the same test suite.

## Testing

```sh
nimble test
```

This runs:

1. `tests/tcore.nim` — facts/dims/tensors/npy, symbolic model building,
   runtime checks, error handling, optimizer and API behavior.
2. `tests/tfixtures.nim` — runs 25 generated ONNX fixture models (189 outputs
   covering all supported op families, including legacy opsets) and compares
   them against golden `.npy` outputs produced by `onnxruntime`.
3. `tests/tmobilenet.nim` — MobileNetV2 on `grace_hopper`: checks that
   BatchNormalization is folded away, argmax is `652`, and top-5 indices/values
   and the first five logits match upstream tract/onnxruntime references
   within `1e-3`. It skips with instructions when the model/input are absent.
4. `tests/tfusion.nim` — graph rewrite correctness tests (positive and negative
   fusion cases, dtype/shape mismatches, shared consumers, multi-batch and
   broadcast bias, BiasGelu and SkipLayerNorm fusion).
5. `tests/tkernels.nim` — numerical tests for Softmax/LogSoftmax (including NaN,
   Inf, extreme inputs and non-last axes), Transpose, GELU, Erf, LayerNorm and
   Gemm (alpha/beta/transpose/broadcast bias), fused epilogues and explicit
   errors on invalid fused flags.

### Fixtures and test data

```sh
nimble mobilenet     # downloads tests/data/mobilenetv2-7.onnx and grace_hopper input
nimble testModels    # regenerates fixtures/golden outputs
```

`tools/gen_fixtures.py` needs Python 3 with `numpy`, `onnx` and
`onnxruntime` (install them in a virtualenv; e.g.
`python3 -m venv .venv && .venv/bin/pip install numpy onnx onnxruntime`, then
run `.venv/bin/python tools/gen_fixtures.py`). The generated ONNX models and
golden `.npy` files are small and already included under `tests/data/`.

Continuous integration runs the full test suite on Linux and macOS, plus
MobileNetV2 with downloaded test data, via
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Limitations / differences from upstream tract

- CPU runtime only (no GPU/Metal/CUDA backends); no NNEF/TF/other format
  loaders besides ONNX, no model serialization.
- Operator coverage is broad but not exhaustive: `Scan`, recurrent ops other
  than `LSTM` (`GRU`/`RNN`), `Einsum`, `GridSample`, `NonMaxSuppression`,
  `OneHot`, `Cubic` Resize mode, sparse tensors, external functions and the
  `ai.onnx.ml` domain are not supported and fail with an explicit error.
  Remaining limits on supported new ops: `LSTM` rejects `input_forget=1` and
  `clip` and uses default Sigmoid/Tanh activations; `Loop` does not support
  scan outputs; sequence lowering only covers `SequenceAt` on 1-element
  `SplitToSequence` chunks and append-only `SequenceInsert` into an
  accumulated `ConcatFromSequence(axis=0)`; `ScatterND`/`ScatterElements` only
  support reduction `none`.
- For dynamic-shape graphs where symbolic shape approximations make static
  output ranks differ from the declared ranks (e.g. rank-changing `Squeeze`
  guarded by an `If` on tensor shape), `analyse(checkRanks = false)` runs full
  shape/dtype inference and dtype checks while skipping the static output
  rank assertion; runtime evaluation still computes concrete shapes dynamically.
- No fused int8/quantized convolution kernels; `QuantizeLinear` /
  `DequantizeLinear` are implemented as element-wise ops.
- `f16`/`bf16` tensors are converted to `f32` for computation in most kernels.
- `inferModelFacts` keeps the declared rank/dtype checks on graph outputs but
  trusts inferred concrete dimensions, so input facts can be overridden (for
  example a dynamic batch size) without conflicting with hard-coded exports.

## License and credits

This port is based on the architecture and API of
[sonos/tract](https://github.com/sonos/tract), Copyright Sonos, Inc., and is
distributed under the same dual license: MIT or Apache-2.0. See `LICENSE`,
`LICENSE-MIT` and `LICENSE-APACHE`.
