## Operator and graph-fusion microbenchmarks.
##
##   nim c -d:release --path:src -o:bin/bench_ops tools/bench_ops.nim
##   ./bin/bench_ops --save-ref /tmp/tract-perf/base --out /tmp/tract-perf/base.json
##   ./bin/bench_ops --check-ref /tmp/tract-perf/base --out /tmp/tract-perf/new.json

import std/[algorithm, json, math, monotimes, os, sequtils, strutils, times]
import tract
import tract/eval

type
  BenchCase = object
    name: string
    warmup: int
    runs: int
    isGraph: bool
    op: Op
    constInputs: seq[Tensor]
    buildGraph: proc(): Model

const Sqrt2F32 = 1.4142135381698608'f32

proc fillRand(shape: openArray[int], seed: int, lo = -3.0, hi = 3.0): Tensor =
  var s = uint64(uint64(seed) * 6364136223846793005'u64 + 1442695040888963407'u64)
  let n = shapeNumel(shape)
  var vals = newSeq[float32](n)
  for i in 0 ..< n:
    s = s * 6364136223846793005'u64 + 1442695040888963407'u64
    let u = float64((s shr 11) and 0xFFFFFF'u64) / float64(0x1000000'u64)
    vals[i] = float32(lo + (hi - lo) * u)
  fromSlice[float32](shape, vals)

proc seqOp(shape: openArray[int]): Tensor =
  var vals = newSeq[float32](shapeNumel(shape))
  for i in 0 ..< vals.len: vals[i] = float32(i)
  fromSlice[float32](shape, vals)

proc makeSoftmax(axis: int): Op =
  result = newOp(okSoftmax)
  result.axis = axis
  result.hasAxis = true

proc makeLayerNorm(eps: float32 = 1e-5'f32): Op =
  result = newOp(okLayerNorm)
  result.axis = -1
  result.hasAxis = true
  result.epsilon = eps

proc makeGelu(): Op =
  newOp(okGelu)

proc makeConv(group, kh, kw, sh, sw, pad: int, fusedAct: uint8 = 0'u8): Op =
  result = newOp(okConv)
  result.group = group
  result.kernelShape = @[kh, kw]
  result.strides = @[sh, sw]
  result.pads = @[pad, pad, pad, pad]
  result.fusedAct = fusedAct

proc makeTranspose(perm: openArray[int]): Op =
  result = newOp(okTranspose)
  result.axes = @perm
  result.hasAxes = true

proc buildMatMulBias(aShape, bShape, biasShape: openArray[int]): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(fillRand(aShape, 1)))
  let w = result.addConst(fillRand(bShape, 2))
  let b = result.addConst(fillRand(biasShape, 3))
  let mm = result.addNode(newOp(okMatMul), [x, w], name = "mm")
  let add = result.addNode(newOp(okAdd), [mm, b], name = "bias_add")
  result.addOutput(add, "out")

proc buildGeluGraph(shape: openArray[int]): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(fillRand(shape, 4)))
  let cSqrt2 = result.addConst(scalar(Sqrt2F32))
  let cOne = result.addConst(scalar(1.0'f32))
  let cHalf = result.addConst(scalar(0.5'f32))
  let divN = result.addNode(newOp(okDiv), [x, cSqrt2], name = "gelu_div")
  let erfN = result.addNode(newOp(okErf), [divN], name = "gelu_erf")
  let addN = result.addNode(newOp(okAdd), [erfN, cOne], name = "gelu_add")
  let mul1 = result.addNode(newOp(okMul), [x, addN], name = "gelu_mul1")
  let mul2 = result.addNode(newOp(okMul), [mul1, cHalf], name = "gelu_mul2")
  result.addOutput(mul2, "out")

proc buildMatMulBiasGelu(aShape, bShape, biasShape: openArray[int]): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(fillRand(aShape, 1)))
  let w = result.addConst(fillRand(bShape, 2))
  let b = result.addConst(fillRand(biasShape, 3))
  let cSqrt2 = result.addConst(scalar(Sqrt2F32))
  let cOne = result.addConst(scalar(1.0'f32))
  let cHalf = result.addConst(scalar(0.5'f32))
  let mm = result.addNode(newOp(okMatMul), [x, w], name = "mm")
  let biasAdd = result.addNode(newOp(okAdd), [mm, b], name = "bias_add")
  let divN = result.addNode(newOp(okDiv), [biasAdd, cSqrt2], name = "gelu_div")
  let erfN = result.addNode(newOp(okErf), [divN], name = "gelu_erf")
  let addN = result.addNode(newOp(okAdd), [erfN, cOne], name = "gelu_add")
  let mul1 = result.addNode(newOp(okMul), [biasAdd, addN], name = "gelu_mul1")
  let mul2 = result.addNode(newOp(okMul), [mul1, cHalf], name = "gelu_mul2")
  result.addOutput(mul2, "out")

proc buildSkipLayerNorm(shape: openArray[int], eps: float32 = 1e-5'f32): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(fillRand(shape, 5)))
  let r = result.addInput("res", factOfTensor(fillRand(shape, 6)))
  let g = result.addConst(ones(dtF32, @[shape[^1]]))
  let b = result.addConst(fillRand([shape[^1]], 7, -0.1, 0.1))
  let addN = result.addNode(newOp(okAdd), [r, x], name = "res_add")
  let ln = result.addNode(makeLayerNorm(eps), [addN, g, b], name = "ln")
  result.addOutput(ln, "out")

proc buildLayerNormGraph(shape: openArray[int], eps: float32 = 1e-5'f32): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(fillRand(shape, 5)))
  let g = result.addConst(ones(dtF32, @[shape[^1]]))
  let b = result.addConst(fillRand(@[shape[^1]], 7, -0.1, 0.1))
  let ln = result.addNode(makeLayerNorm(eps), [x, g, b], name = "ln")
  result.addOutput(ln, "out")

proc sanitize(name: string): string =
  for ch in name:
    if ch in {'a'..'z', 'A'..'Z', '0'..'9'}: result.add ch else: result.add '_'

proc getStrArg(args: seq[string], key: string, defaultVal: string): string =
  result = defaultVal
  for i in 0 ..< args.len:
    if args[i] == key and i + 1 < args.len:
      result = args[i + 1]
      return

template measureAdaptive(warmupN, minRunsN: int, minMsVal: float64, body: untyped):
    tuple[med, mn: float64, iters: int] =
  ## Runs at least minRunsN iterations and keeps timing until total measured time
  ## reaches minMsVal, bounded by max(minRunsN, 20000) iterations and a 4x minMs
  ## wall-time budget after minRunsN so tiny kernels still get stable medians.
  for i in 0 ..< warmupN:
    body
  var timesMs: seq[float64] = @[]
  var totalMs = 0.0
  let maxIters = max(minRunsN, 20_000)
  let maxWallNs = int64(minMsVal * 4.0 * 1_000_000.0)
  let startT = getMonoTime()
  var it = 0
  while true:
    let t0 = getMonoTime()
    body
    let dt = (getMonoTime() - t0).inNanoseconds.float64 / 1e6
    timesMs.add dt
    totalMs += dt
    inc it
    if it >= minRunsN and totalMs >= minMsVal: break
    if it >= maxIters: break
    if it >= minRunsN and (getMonoTime() - startT).inNanoseconds >= maxWallNs: break
  timesMs.sort()
  (timesMs[timesMs.len div 2], timesMs[0], timesMs.len)

proc main() =
  let args = commandLineParams()
  let runsDefault = parseInt(getStrArg(args, "--runs", "40"))
  let warmupDefault = parseInt(getStrArg(args, "--warmup", "8"))
  let minMs = parseFloat(getStrArg(args, "--min-ms", "250"))
  let saveRefDir = getStrArg(args, "--save-ref", "")
  let checkRefDir = getStrArg(args, "--check-ref", "")
  let outJson = getStrArg(args, "--out", "")
  if saveRefDir.len > 0: createDir(saveRefDir)
  if checkRefDir.len > 0 and not dirExists(checkRefDir):
    quit("check-ref directory does not exist: " & checkRefDir)

  var cases: seq[BenchCase]
  # Kernel-level cases (evalOp directly).
  proc addKernel(name: string, op: Op, constInputs: seq[Tensor], runs = runsDefault) =
    cases.add BenchCase(name: name, warmup: warmupDefault, runs: runs,
                        isGraph: false, op: op, constInputs: constInputs,
                        buildGraph: nil)


  addKernel("Softmax [1,12,197,64]", makeSoftmax(-1), @[fillRand([1, 12, 197, 64], 11)])
  addKernel("Softmax [1,12,197,197]", makeSoftmax(-1), @[fillRand([1, 12, 197, 197], 12)])
  addKernel("Softmax [12,197] small", makeSoftmax(-1), @[fillRand([12, 197], 13)])
  addKernel("Softmax [1,8,197,197] axis=2", makeSoftmax(2), @[fillRand([1, 8, 197, 197], 14)])
  addKernel("Transpose [1,12,197,64]->[1,197,12,64]", makeTranspose([0, 2, 1, 3]), @[seqOp([1, 12, 197, 64])])
  addKernel("Transpose [1,197,12,64]->[1,12,197,64]", makeTranspose([0, 2, 1, 3]), @[seqOp([1, 197, 12, 64])])
  addKernel("Transpose 2D [768,3072]->[3072,768]", makeTranspose([1, 0]), @[seqOp([768, 3072])])
  addKernel("Transpose 5D [4,6,8,10,12] generic", makeTranspose([2, 4, 0, 3, 1]), @[seqOp([4, 6, 8, 10, 12])])
  addKernel("Gelu [1,197,3072]", makeGelu(), @[fillRand([1, 197, 3072], 15, -8, 8)])
  addKernel("Erf [1,197,3072]", newOp(okErf), @[fillRand([1, 197, 3072], 16, -5, 5)])
  addKernel("LayerNorm [1,197,3072]", makeLayerNorm(), @[fillRand([1, 197, 3072], 17), ones(dtF32, [3072]), fillRand([3072], 18)])
  addKernel("LayerNorm [1,197,768]", makeLayerNorm(), @[fillRand([1, 197, 768], 19), ones(dtF32, [768]), fillRand([768], 20)])
  addKernel("Conv1x1 [1,32,112,112]->[1,64,112,112] Relu",
    makeConv(1, 1, 1, 1, 1, 0, 1'u8),
    @[fillRand([1, 32, 112, 112], 21), fillRand([64, 32, 1, 1], 22), fillRand([64], 23)])
  addKernel("Conv3x3 [1,32,56,56]->[1,64,56,56] s1p1",
    makeConv(1, 3, 3, 1, 1, 1),
    @[fillRand([1, 32, 56, 56], 24), fillRand([64, 32, 3, 3], 25), fillRand([64], 26)])
  addKernel("Conv3x3 [1,64,56,56]->[1,128,28,28] s2p1",
    makeConv(1, 3, 3, 2, 2, 1),
    @[fillRand([1, 64, 56, 56], 27), fillRand([128, 64, 3, 3], 28), fillRand([128], 29)])
  addKernel("Depthwise3x3 [1,144,56,56] s1p1 Relu",
    makeConv(144, 3, 3, 1, 1, 1, 1'u8),
    @[fillRand([1, 144, 56, 56], 30), fillRand([144, 1, 3, 3], 31), fillRand([144], 32)])
  addKernel("Depthwise3x3 [1,64,112,112] s2p1 Relu",
    makeConv(64, 3, 3, 2, 2, 1, 1'u8),
    @[fillRand([1, 64, 112, 112], 33), fillRand([64, 1, 3, 3], 34), fillRand([64], 35)])
  addKernel("Mul scalar broadcast [1,64,56,56]",
    newOp(okMul), @[fillRand([1, 64, 56, 56], 36), scalar(0.375'f32)])
  addKernel("Add scalar broadcast [1,64,56,56]",
    newOp(okAdd), @[fillRand([1, 64, 56, 56], 37), scalar(0.25'f32)])

  # Graph-level builders need inputs matching their internal const shapes:
  # wrap Model input lookup by storing the inputs on the model via a helper.
  proc addGraphWithInputs(name: string, builder: proc(): Model,
                          inputTensors: seq[Tensor], runs = runsDefault,
                          warmup = warmupDefault) =
    cases.add BenchCase(name: name, warmup: warmup, runs: runs,
                        isGraph: true, buildGraph: builder,
                        constInputs: inputTensors)

  addGraphWithInputs("Graph MatMul+Bias [1,197,768]x[768,3072]",
    proc(): Model = buildMatMulBias([1, 197, 768], [768, 3072], [3072]),
    @[fillRand([1, 197, 768], 1)])
  addGraphWithInputs("Graph MatMul+Bias [1,197,3072]x[3072,768]",
    proc(): Model = buildMatMulBias([1, 197, 3072], [3072, 768], [768]),
    @[fillRand([1, 197, 3072], 1)])
  addGraphWithInputs("Graph MatMul+Bias [1,197,768]x[768,768]",
    proc(): Model = buildMatMulBias([1, 197, 768], [768, 768], [768]),
    @[fillRand([1, 197, 768], 1)])
  addGraphWithInputs("Graph MatMul+Bias 2D [197,768]x[768,3072]",
    proc(): Model = buildMatMulBias([197, 768], [768, 3072], [3072]),
    @[fillRand([197, 768], 1)])
  addGraphWithInputs("Graph exact GELU subgraph [1,197,3072]",
    proc(): Model = buildGeluGraph([1, 197, 3072]),
    @[fillRand([1, 197, 3072], 4)])
  addGraphWithInputs("Graph MatMul+Bias+GELU [1,197,768]x[768,3072]",
    proc(): Model = buildMatMulBiasGelu([1, 197, 768], [768, 3072], [3072]),
    @[fillRand([1, 197, 768], 1)])
  addGraphWithInputs("Graph LayerNorm alone [1,197,768]",
    proc(): Model = buildLayerNormGraph([1, 197, 768]),
    @[fillRand([1, 197, 768], 5)])
  addGraphWithInputs("Graph Residual Add+LayerNorm [1,197,768]",
    proc(): Model = buildSkipLayerNorm([1, 197, 768]),
    @[fillRand([1, 197, 768], 5), fillRand([1, 197, 768], 6)])

  var report = newJObject()
  report["nimVersion"] = %NimVersion
  report["threads"] = %threadCount()
  var arr = newJArray()
  for c in cases:
    var optModel: Model = nil
    var refModel: Model = nil
    if c.isGraph:
      refModel = c.buildGraph()
      inferModelFacts(refModel)
      optModel = intoRunnable(c.buildGraph()).model
      let refOut = runModel(refModel, c.constInputs)
      let optOut = runModel(optModel, c.constInputs)
      doAssert refOut.len == optOut.len
      var maxAbs, maxRef = 0.0
      var sumSqDiff, sumSqRef = 0.0
      for k in 0 ..< refOut.len:
        let fa = refOut[k].toFloats()
        let fb = optOut[k].toFloats()
        doAssert fa.len == fb.len, c.name & ": output length mismatch"
        for i in 0 ..< fa.len:
          let d = abs(fa[i] - fb[i])
          if d > maxAbs: maxAbs = d
          if abs(fb[i]) > maxRef: maxRef = abs(fb[i])
          sumSqDiff += d * d
          sumSqRef += fb[i] * fb[i]
      let relL2 = if sumSqRef > 0: sqrt(sumSqDiff / sumSqRef) else: 0.0
      if checkRefDir.len > 0:
        for k in 0 ..< refOut.len:
          let p = checkRefDir / sanitize(c.name) & "_" & $k & ".npy"
          let gold = loadNpy(p)
          let fg = gold.toFloats()
          let fo = optOut[k].toFloats()
          var md = 0.0
          for i in 0 ..< fg.len: md = max(md, abs(fg[i] - fo[i]))
          doAssert md < 1e-3, c.name & " differs from baseline ref by " & $md
      doAssert maxAbs < 1e-3, c.name & ": opt vs unfused maxAbs=" & $maxAbs & " relL2=" & $relL2
      if saveRefDir.len > 0:
        for k in 0 ..< optOut.len:
          let p = saveRefDir / sanitize(c.name) & "_" & $k & ".npy"
          saveNpy(optOut[k], p)
      var estBytes = 0
      var computeNodes = 0
      for n in optModel.nodes:
        if n.op.kind in {okSource, okConst}: continue
        computeNodes += 1
        for f in n.facts:
          if f.isFullyConcrete and f.dtype != dtBool:
            estBytes += f.concreteShape.foldl(a * b, 1) * dtypeSize(f.dtype)
      var acc: seq[Tensor]
      let m = measureAdaptive(c.warmup, c.runs, minMs):
        acc = runModel(optModel, c.constInputs)
      let median = m.med
      let mn = m.mn
      echo "GRAPH ", c.name, " median=", formatFloat(median, ffDecimal, 3),
           " ms min=", formatFloat(mn, ffDecimal, 3), " iters=", m.iters,
           " nodes=", computeNodes, " estAllocMB=", formatFloat(estBytes.float64 / 1e6, ffDecimal, 2),
           " maxAbsVsUnfused=", formatFloat(maxAbs, ffScientific, 2), " relL2=", formatFloat(relL2, ffScientific, 2)
      var item = newJObject()
      item["name"] = %c.name
      item["kind"] = %"graph"
      item["median_ms"] = %median
      item["min_ms"] = %mn
      item["iters"] = %m.iters
      item["compute_nodes"] = %computeNodes
      item["est_alloc_mb"] = %(estBytes.float64 / 1e6)
      item["max_abs_vs_unfused"] = %maxAbs
      item["rel_l2_vs_unfused"] = %relL2
      arr.add item
      discard acc
    else:
      let op = c.op
      let outs = evalOp(op, c.constInputs, 1)
      if checkRefDir.len > 0:
        let p = checkRefDir / sanitize(c.name) & "_0.npy"
        let gold = loadNpy(p)
        let fg = gold.toFloats()
        let fo = outs[0].toFloats()
        doAssert fg.len == fo.len, c.name & " baseline ref numel mismatch"
        var maxAbs, maxRef, sumSqDiff, sumSqRef = 0.0
        for i in 0 ..< fg.len:
          let d = abs(fg[i] - fo[i])
          maxAbs = max(maxAbs, d)
          maxRef = max(maxRef, abs(fg[i]))
          sumSqDiff += d * d
          sumSqRef += fg[i] * fg[i]
        let relL2 = if sumSqRef > 0: sqrt(sumSqDiff / sumSqRef) else: 0.0
        doAssert maxAbs < 1e-4 or relL2 < 1e-5, c.name & " kernel differs from baseline ref: maxAbs=" & $maxAbs & " relL2=" & $relL2
      if saveRefDir.len > 0:
        saveNpy(outs[0], saveRefDir / sanitize(c.name) & "_0.npy")
      var acc: seq[Tensor]
      let m = measureAdaptive(c.warmup, c.runs, minMs):
        acc = evalOp(op, c.constInputs, 1)
      let median = m.med
      let mn = m.mn
      let outMB = outs[0].byteSize.float64 / 1e6
      echo "KERNEL ", c.name, " median=", formatFloat(median, ffDecimal, 3),
           " ms min=", formatFloat(mn, ffDecimal, 3), " iters=", m.iters,
           " outMB=", formatFloat(outMB, ffDecimal, 3)
      var item = newJObject()
      item["name"] = %c.name
      item["kind"] = %"kernel"
      item["median_ms"] = %median
      item["min_ms"] = %mn
      item["iters"] = %m.iters
      item["compute_nodes"] = %1
      item["est_alloc_mb"] = %outMB
      arr.add item
      discard acc
  report["cases"] = arr
  if outJson.len > 0:
    writeFile(outJson, report.pretty())

when isMainModule:
  main()
