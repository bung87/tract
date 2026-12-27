# Changelog

## Unreleased

## 0.8.0 - 2026-12-28

- Operator profiling: new `profile.nim` exports `profile`, `profileModel`,
  `summarizeOps` and `formatProfile`, and `tools/tract_cli.nim` `bench` accepts
  `--profile` (`--top N`) to print per-operator and per-node mean latencies,
  shares and output shapes.
- Static execution plans and buffer reuse for `State` (`execplan.nim`):
  `State.run` caches slot layout, use counts and concrete output shapes per
  input shape/dtype signature (up to 8 signatures, with stateless fallback for
  `If`/`Loop` and shape-stream overflow) and recycles exclusive last-use
  intermediate tensors through a per-`State` pool. Model inputs, model outputs,
  constants and buffers shared with views are never pooled or overwritten.
  `state.lastPlanStats(inputs)` exposes pool/in-place statistics. Opt-in in-place
  unary/binary execution is available via `state.planCache.inPlace = true`
  (default off: measured faster to keep out-of-place row kernels local).
- Zero-copy graph views: `newTensorView(t, shape)` shares tensor byte storage
  (holding the owner alive), and graph-level `Reshape`, `Flatten`, `Squeeze` and
  `Unsqueeze` now return views instead of copying element data. `Tensor.data`
  is now an inline var accessor backed by internal storage, keeping existing
  `t.data` read/write/indexing code source-compatible; `Tensor.reshape` still
  copies.
- Output-buffer (`dst`) reuse in `evalOp` and kernels for unary, binary, `Clip`,
  `Softmax`/`LogSoftmax`, `Conv`, `MatMul`, `Gemm`, average/global pooling,
  `BatchNorm` and `LayerNorm` (LayerNorm no longer zero-fills output buffers
  before overwriting them).
- SIMD pointwise/broadcast improvements: dedicated scalar-broadcast loops and
  last-axis contiguous/stride-0 row loops for `Add`/`Sub`/`Mul`/`Div` (parallel
  across rows for large shapes); runtime-dispatched AVX2+FMA target variants
  for float32 depthwise 3x3, float32 unary activations, binary arithmetic and
  scalar broadcast on GCC/clang x86 (`__builtin_cpu_supports`, disabled by
  `-d:tractNoAvx2`). Cross-compiled x86-64 disassembly confirms `vfmadd*`,
  `vmulps`/`vaddps`/`vsubps`/`vdivps` in these target functions; x86-64 baseline
  execution verified under Rosetta (local Rosetta reports no AVX2, so AVX2
  paths still need runtime timing on a physical AVX2 host).
- Local Apple M1 (`-d:release`) microbenchmarks against pre-change HEAD:
  60-reshape 4 MB graph median ~6.7 ms -> ~0.014 ms; scalar `Mul` broadcast
  `[1,64,56,56]` ~0.43 ms -> ~0.013 ms; 90-op broadcast Add/Mul/ReLU chain
  ~4.5 ms -> ~0.41 ms; MobileNetV2 2-thread latency unchanged (~3.8 ms median,
  Conv is 99.7% of operator time). `bench_ops` adds Conv1x1/Conv3x3, Depthwise3x3
  stride 1/2 and scalar-broadcast cases. Added regression tests for zero-copy
  views, pool/in-place lifetimes, held outputs, protected view outputs,
  dynamic batch plans, >16-input nodes and broadcast kernels (1 and 4 threads).
- PReLU optimization: scalar-slope and single-axis channel-broadcast fast
  paths, with a branchless float32 sign-bit-select inner loop dispatched to
  runtime AVX2+FMA targets (Base fallback elsewhere). Eliminates branch
  misprediction and non-vectorized scalar loops on mixed-sign activations.
- 2D MaxPool fast path (without indices) precomputing valid kernel-tap ranges
  per output row/column, and constant-mode Pad fast path doing contiguous
  block fills/copies instead of per-element coordinate decoding (supports
  negative pads and multi-axis padding). On i7-12700F a face-landmarks model
  cut MaxPool from ~7.6 ms to ~0.35 ms and Pad from ~4.0 ms to <0.05 ms; with
  OpenBLAS loaded and branchless PReLU, 2-thread end-to-end median dropped
  from ~11.1 ms to ~5.1 ms.

## 0.7.0 - 2026-12-27

- Add compile-time `-d:tractDefaultThreads=N` option setting the default thread
  count when neither `setThreadCount` nor `TRACT_THREADS` is set (runtime
  `setThreadCount` and `TRACT_THREADS` env var still take precedence; default
  behavior unchanged when the flag is not passed).

## 0.6.1 - 2026-12-27

- Hotfix: restore `initLock(gInitLock)` on the worker-pool configuration lock.
  Omitting it made `setThreadCount` crash with SIGSEGV on Windows, where
  `std/locks.Lock` requires explicit initialization (zero-initialized
  `pthread_mutex_t` masked the omission on POSIX platforms).

## 0.6.0 - 2026-12-27

- Worker pool supports overlapping parallel regions from multiple host
  threads: each `parallelFor` publishes an independent reference-counted job
  into a compact active-job table and workers claim chunks dynamically from
  open jobs instead of serializing on a global dispatch lock. In a 4-session
  concurrent workload this raised throughput ~78% and cut p95 model latency
  ~59%, while keeping single-session MobileNetV2 latency unchanged.
- Fix `setThreadCount` consistency and limits: values are clamped to `1..64`,
  post-startup changes cap per-job worker participation immediately, and
  thread count 1 runs serially on the calling thread.
- Worker pool exception safety: exceptions from chunk callbacks stop the job,
  wait until all workers have left it, and surface as `ValueError` on the
  calling thread without killing worker threads or corrupting pool state.
- Add `parallelRange(n, minGrain, fn, arg)` for fine-grained dynamically
  claimed contiguous ranges, and use it for transpose kernels.
- Fix `Loop` execution mutating shared subgraph `Node.facts` on each run:
  per-iteration input facts are now kept local to the run.
- Document that under default ORC non-atomic refcounts, a `Model`'s `Tensor`
  references must stay on one thread unless compiled with `--mm:atomicArc`.

## 0.5.5 - 2026-12-27

- Performance: cache external tensor data files per `parseOnnxModel` call so
  multiple tensors sharing one `.bin` external file read it from disk once.
- Fix worker-pool hangs/corruption when multiple host threads run tract models
  concurrently: serialize external `parallelFor` dispatches and `setThreadCount`
  on a dedicated lock, and make `parallelFor` callable from `gcsafe` thread procs.
- Add `IsNaN` ONNX operator support for `f16`/`bf16`/`f32`/`f64` inputs returning
  `bool` masks (used by exported BERT attention masks after `Softmax`).
- Fix `Slice` static shape inference when `starts`/`ends`/`axes`/`steps` are not
  direct `Const` nodes but carry exact integer `dimVals` (for example through
  `Unsqueeze(Const)`), preventing wrong sliced dimensions and downstream
  `If`/`Squeeze` inference failures in dynamic-shape models such as VITS.
- Add `STFT` ONNX operator support (opset 17, real and complex signals, custom
  or default rectangular window, inferred/default frame length, one-sided and
  full output, power-of-two FFT with non-power-of-two DFT fallback).
- Add `GatherElements` ONNX operator support (axis/default axis, negative
  indices, int32/int64 indices, output dtype/shape inference, and runtime checks)
  with ORT-backed fixture tests.
- Fix ONNX external tensor data resolution on Windows backslash paths, bare
  relative filenames in the current directory, and root-level model paths by
  using `std/os.parentDir` for `loadOnnxModel` and named `parseOnnxBuffer` input.

## 0.5.4 - 2026-12-27

- Packaging: tract is now a library-only package. Removed the `bin` declaration
  from `tract.nimble` and moved the legacy developer CLI out of the library entry
  point into `tools/tract_cli.nim` (excluded from the Nimble package). CI and
  GitHub Releases no longer build or publish executable artifacts. The optional
  local script does not change the library API or add runtime dependencies.

## 0.5.3 - 2026-12-27

- OpenBLAS thread management (`src/tract/sysblas.nim`):
  - OpenBLAS now stays single-threaded throughout tract outer parallel regions
    instead of restoring its process-wide default pool after every layer.
    Direct main-thread `MatMul`/`Gemm` calls use one BLAS thread when tract is
    multi-threaded, and the startup OpenBLAS default when tract is single-threaded.
  - Target thread settings are cached instead of redundantly calling
    `openblas_set_num_threads`; runtime `setThreadCount` changes are applied on
    the next BLAS call. On Windows i7-12700F with OpenBLAS and no explicit
    OpenBLAS environment settings, MobileNetV2 at default 20 threads improved
    from ~8.14 ms to ~4.3–4.5 ms median.
  - Explicit positive `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS` or
    `OMP_NUM_THREADS` values take precedence. A requested value of 1 is also
    enforced through `openblas_set_num_threads` because OpenMP builds can ignore
    `OPENBLAS_NUM_THREADS`; other explicit values are left untouched, and outer
    BLAS parallel bands run only when the effective OpenBLAS count is 1, avoiding
    nested BLAS/tract thread pools. Accelerate's thread-local policy is unchanged.
- Verification: all 6 test suites pass on Windows and WSL Linux with and without
  OpenBLAS, under Nim 2.2.10 and 2.2.12, including OpenMP and pthread OpenBLAS
  configurations and explicit environment thread settings.

## 0.5.2 - 2026-12-27

- Performance: faster hand-written ONNX protobuf reader in
  `src/tract/onnx_proto.nim` (`parseOnnxModel` on the 14 MB MobileNetV2 model
  drops from ~15.5 ms to ~4 ms warm, and `onnx().load` from ~17 ms to ~6 ms on
  macOS arm64; zero external dependencies retained):
  - Packed `float`/`double` fields (where most ONNX initializers store weights)
    now pre-size the `seq` once and `copyMem` on little-endian hosts instead of
    byte-by-byte shifting in `readFixed32`/`readFixed64` plus per-element
    `seq.add`. Packed byte lengths that are not a multiple of 4/8 raise a
    `TractError`.
  - Packed varint fields (`int32`/`int64`/`uint64`, e.g. tensor dims) count
    elements up front and allocate once, still validating varints against the
    packed segment boundary.
  - `PReader` borrows the model buffer in place instead of copying the entire
    input into a `ref string`; `readString` uses `newString` + `copyMem` and
    typed `float`/`double`/`int` tensor conversions use `copyMem` on
    little-endian targets.

## 0.5.1 - 2026-12-26

- Hotfix: fix Linux build failure under `-Werror=incompatible-pointer-types`
  in `src/tract/parallel.nim` (`sched_getaffinity` now takes a `cpu_set_t`
  buffer counted via raw bytes, no `uint64_t*` pointer type mismatch and no
  `_GNU_SOURCE` macro dependency). `v0.5.0` failed to compile on Linux CI.

## 0.5.0 - 2026-12-26

- Cross-platform runtime BLAS improvements (Linux servers and Windows):
  - Windows now auto-loads OpenBLAS (`libopenblas.dll` or `openblas.dll`) at
    runtime via `LoadLibrary` (`std/dynlib`) when present on the DLL search
    path, keeping zero compile-time external dependencies. `MatMul`/`Gemm`,
    `cblas_sgemv` and BLAS 1x1/im2col convolution paths (previously gated to
    POSIX) are now enabled on Windows whenever `systemBlasAvailable()` and
    thread control allow it. `-d:tractNoBlas` still disables all BLAS use.
  - Removed the broken `libopenblas64_.so.0` candidate from Linux BLAS
    discovery: 64-bit integer OpenBLAS builds use different symbol names and
    a 64-bit integer CBLAS ABI, incompatible with the 32-bit `cint` interface.
- Performance: runtime-dispatched AVX2+FMA and AVX-512F+FMA pure-Nim kernels on
  x86 (new `src/tract/x86simd.nim`):
  - GCC/clang per-function `target("avx2,fma")` and `target("avx512f,fma")`
    variants of the pure-Nim 4x16 `MatMul`/`Gemm` GEMM blocks and 1x1/im2col
    4x16 conv ranges are selected at runtime via `__builtin_cpu_supports`
    (`avx2`/`avx512f` + `fma`). Binaries stay portable to baseline SSE2-only
    x86-64 CPUs without needing global `-march=native`.
  - Previously default x86-64 builds compiled the SIMD kernels to 128-bit SSE2
    `mulps`/`addps` with no FMA. Disassembly of cross-compiled Windows builds
    confirms baseline procs contain 0 AVX/FMA instructions while AVX2 GEMM
    blocks contain 174 `vfmadd` (451 `ymm`) and AVX-512 blocks 130 `vfmadd`
    (196 `zmm`). Applies on Linux (no-OpenBLAS fallback) and Windows alike.
  - Compile with `-d:tractNoAvx2` to disable AVX2/AVX-512 dispatch (MSVC builds
    fall back to baseline kernels automatically).
- Linux worker pool scheduling and thread defaults (`src/tract/parallel.nim`):
  - Default thread count on Linux now respects `sched_getaffinity` CPU masks
    and cgroup CPU bandwidth quotas (cgroup v2 `cpu.max`, cgroup v1
    `cfs_quota_us`/`cfs_period_us`), preventing huge thread counts and CFS
    throttling stalls when running in CPU-limited Docker/Kubernetes containers
    on many-core hosts. `--threads`, `TRACT_THREADS` and `setThreadCount`
    overrides are unchanged.
  - Pools of 32+ threads use a shorter idle spin (`30_000` vs `300_000`
    iterations) before sleeping on condition variables to reduce SMT
    hyperthread-sibling contention.
  - System BLAS 1x1 conv outer-parallel bands use finer-grained chunks
    (up to `nt * 4`) for better load balancing on hybrid P/E-core CPUs.
- CI: added a `windows-latest` GitHub Actions job running `nimble build`,
  `nimble test` (under bash) and CLI smoke tests alongside Ubuntu and macOS.
- Verification: native macOS arm64 test suites pass (default AMX and pure-Nim
  `-d:tractNoAmx -d:tractNoBlas` paths); all 6 test files and the CLI cross-compile
  cleanly for Windows amd64 with MinGW GCC.

## 0.4.0 - 2026-12-26

- Performance: faster vectorized float32 activations in `src/tract/eval_math.nim`:
  - `erf` and exact `Gelu` use Abramowitz-Stegun 7.1.26 over vectorizable
    `expF32Fast` (max abs error ~5.2e-7 for `erf`, ~4.7e-7 for `Gelu`; NaN/Inf
    preserved), eliminating the 21-term serial Clenshaw recurrence and
    per-element `sqrtf`. Standalone `Gelu` and `Erf` on `[1,197,3072]` drop
    from ~1.8 ms to ~0.18 ms and ~0.15 ms on Apple M1 (4 threads). The fast
    GELU path is shared by standalone `Gelu` and fused `Gemm`/GEMM epilogues.
  - Added vectorizable `float32` `tanh` (`tanhF32Fast`), `Sigmoid` and `Silu`
    kernels via `expF32Fast` (used by tanh GELU, unary `Tanh`, `Sigmoid`,
    `Silu` and fused SiLU graphs).
- Performance: strided `Softmax`/`LogSoftmax` (`inner != 1`) vectorizes over 4
  contiguous inner lanes with `expF32Fast` instead of scalar `float64` `exp`
  (~2.1x faster on `[1,8,197,197] axis=2`: ~0.42 ms to ~0.20 ms).
- Performance: narrower graph fusion passes in `src/tract/optim.nim`:
  - `Mul(Sigmoid(x), x)` (either operand order) fuses into `okSilu` (shared
    `Sigmoid` consumers remain valid). Unfused SiLU subgraph on
    `[1,197,3072]` drops from 0.264 ms to 0.153 ms on M1.
  - Nonzero scalar `Mul` after `MatMul` (f32) folds into `MatMul.alpha`, and
    after `Gemm` without a fused activation folds into `Gemm.alpha`/`beta`
    (single-use producer outputs only); `MatMul+Bias -> Gemm` preserves
    `MatMul.alpha`. Attention `QK^T*scale+Softmax` (`[1,12,197,197]`) drops
    from 1.095 ms to 0.837 ms on M1.
  - `Add` followed by `Softmax`/`LogSoftmax` fuses into Softmax (`fusedAdd`)
    when the Add output is single-use and the bias layout is same-shape,
    scalar or a last-axis broadcast vector: bias is applied inline in the
    max/exp passes with no intermediate tensor (vector-bias Softmax block
    ~0.97 ms to ~0.74 ms on `[1,12,197,197]`).
- Performance: on macOS, 1x1 convs with `IC <= 32` and `HW >= 256` use the fused
  4x16 NEON kernel instead of AMX `cblas_sgemm` plus a separate epilogue pass.
- Performance: kernels that overwrite every output element now allocate with
  `newTensorRaw` rather than zero-initializing (`newTensorUninit`), avoiding
  redundant full-buffer writes on `Add`/binary ops, unary ops, `Softmax`,
  `Transpose`, `Concat`, `Slice`, `Gather`, `Pad`, `Tile`, `Expand`, `Resize`,
  pooling, normalization, reductions, `TopK` and quantization. `MaxPool` no
  longer allocates and zero-fills its indices tensor when indices are not
  requested. `ConvTranspose` keeps zero-initialized output because it
  accumulates into it. MobileNetV2 4-thread min improves from ~3.26 ms to
  ~2.98 ms on M1.
- Internal: `newOp` initializes `alpha` to `1.0` for `okMatMul` and `okGemm`,
  and `MatMul` kernels honor `op.alpha` across AMX, system BLAS and pure-Nim
  paths.
- Verification: all 6 test suites pass under default AMX, `-d:tractNoAmx`, and
  `-d:tractNoAmx -d:tractNoBlas` builds; `bench_ops --check-ref` passes.

## 0.3.0 - 2026-12-24

- Performance: runtime auto-detected system BLAS (`src/tract/sysblas.nim`)
  resolved via `dlopen`/`dlsym` with no compile-time external dependency:
  - Accelerate preferred on macOS, OpenBLAS preferred on other POSIX platforms;
    generic `libblas.so*` only accepted when OpenBLAS-backed (avoids reference
    Netlib BLAS). `-d:tractNoBlas` disables runtime BLAS.
  - `MatMul`/`Gemm` use `cblas_sgemm`; vector `MatMul` (`M=1` or `N=1`) uses
    `cblas_sgemv`. Large batched MatMul/GEMV runs on our worker pool with
    single-threaded BLAS per worker and exact save/restore of prior BLAS
    threading modes (`BLASSetThreading`/`BLASGetThreading` on Accelerate,
    `openblas_set_num_threads` on OpenBLAS).
- Performance: pure-Nim `MatMul`/`Gemm` fallback rewritten to parallel 4x16
  stack-accumulator SIMD tiles over 256-column L2 panels with fused bias/GELU
  epilogue, plus `transA`/`transB` support (packed B for `transB`). Pure-Nim
  `MatMul+Bias [1,197,768]x[768,3072]` drops from ~59.6 ms to ~6.2 ms (~9.6x).
  Pure-Nim GEMV (`N=1`/`M=1`) parallelized and vectorized.
- Performance: non-AMX float32 1x1 / im2col convolutions use runtime BLAS where
  faster (single-threaded main-thread slices on macOS, keeping the custom 4x16
  kernel for large multi-core convs; outer-parallel single-threaded BLAS workers
  on other POSIX hosts). `-d:tractNoAmx` on MobileNetV2 `--threads 1` improves
  from ~12.0 ms to ~5.01 ms median. `-d:tractNoConvBlas` opts out of conv BLAS.
- Performance: graph fusion and vectorized CPU kernels for ViT inference
  (`MatMul+Bias+GELU` fused Gemm epilogue `fusedAct = 3`, residual+LayerNorm
  `fusedAdd`, vectorized Softmax/Transpose/Gelu/Erf/LayerNorm). On
  `Falconsai/nsfw_image_detection` optimized nodes drop from 709 to 540 and
  latency improves to ~104.1 ms median with `-d:tractNoAmx` BLAS (110.6 ms AMX).
- Memory: `MatMul`/`Gemm` outputs use uninitialized `newTensorRaw` (every element
  is overwritten by all backends), batch offset tables live on the stack for
  small batch counts (`alloc`/`defer` overflow for larger batches with no GC
  heap allocation), and im2col reuses a bounded (32 MB) thread-local scratch
  buffer instead of allocating a fresh multi-MB seq per conv.
- Tooling: `tools/bench_ops.nim` honors `--runs`/`--warmup` for graphs, adds
  `--min-ms` adaptive timing, and records `NimVersion` and iteration counts.
- CI: cancel superseded runs per ref via workflow `concurrency`.
- Docs: refreshed MobileNetV2, operator/fusion microbenchmark and ViT benchmark
  tables with multi-round interleaved measurements and correct BLAS flag notes.

## 0.2.0 - 2026-12-23

- Added `If`/`Loop` subgraph lowering, LSTM and audio/TTS operators, faster
  1D Conv and ONNX parsing; BLAS GEMV/GEMM and chunked AMX 1D convolution.
- Performance: major CPU convolution speedup.
  - On macOS, float32 group-1 1x1 convolutions and im2col GEMMs use Accelerate
    AMX `cblas_sgemm` (`src/tract/amx.nim`) with outer `parallelFor` band
    splitting, thread-local single-threaded BLAS (`BLASSetThreading`, macOS 15+,
    dynamically resolved with main-thread fallback) and per-band fused
    bias/activation/residual epilogue; `-d:tractNoAmx` skips AMX convs.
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
