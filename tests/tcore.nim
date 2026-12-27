## Core API tests: facts, tensors, npy I/O, symbolic graph construction,
## inference, runtime state and error handling.
import std/[os, strutils, tables, math]
import tract

template expectError(what: string, body: untyped) =
  block:
    var raised = false
    try:
      body
    except TractError:
      raised = true
    if not raised:
      echo "FAIL: expected a TractError for: ", what
      quit(1)

# --- facts and symbolic dimensions -----------------------------------------
let f = parseFact("1,3,224,224,f32")
doAssert $f == "1,3,224,224,f32"
doAssert f.dtype == dtF32
doAssert f.rank == 4
doAssert f.isFullyConcrete
doAssert f.concreteShape == @[1, 3, 224, 224]
doAssert f.numel == 150528

let fs = parseFact("N,3,H,W,f32")
doAssert $fs == "N,3,H,W,f32"
doAssert fs.dtype == dtF32
doAssert not fs.isFullyConcrete
var env = initTable[string, int64]()
env["N"] = 2
env["H"] = 8
env["W"] = 16
doAssert fs.dims[0].evalDim(env) == 2
doAssert fs.dims[2].evalDim(env) == 8
let expr = dimSym("N") * 2 + 1
doAssert $expr == "((N*2)+1)"
doAssert expr.evalDim(env) == 5
doAssert (dimSym("H") * dimSym("W")).evalDim(env) == 128
doAssert not dimUnknown().isConst
expectError("evaluating an unknown dimension"):
  discard dimUnknown().toInt()
expectError("invalid dtype token"):
  discard parseDType("f999")
doAssert $parseFact("f32") == "f32"  # scalar fact
expectError("empty dimension token"):
  discard parseDimToken("")

doAssert parseDType("f32") == dtF32
doAssert parseDType("float32") == dtF32
doAssert parseDType("int64") == dtI64
doAssert parseDType("uint8") == dtU8
doAssert parseDType("bool") == dtBool
doAssert promoteDTypes(dtI32, dtF32) == dtF32
doAssert promoteDTypes(dtU8, dtI16) == dtI16

# --- tensors ----------------------------------------------------------------
let a = tensor(@[2, 3], @[1.0'f32, 2.0, 3.0, 4.0, 5.0, 6.0])
doAssert a.dtype == dtF32
doAssert a.shape == @[2, 3]
doAssert a.numel == 6
doAssert toSeq[float32](a) == @[1.0'f32, 2.0, 3.0, 4.0, 5.0, 6.0]
let aAt = at[float32](a, [1, 2])
doAssert aAt == 6.0'f32
let r = a.reshape(@[3, 2])
doAssert r.shape == @[3, 2]
doAssert r.flatten().shape == @[6]
let b = tensor(@[2, 3], @[1.0'f32, 2.0, 3.5, 4.0, 5.0, 6.0])
doAssert not a.allClose(b)
doAssert a.allClose(tensor(@[2, 3], @[1.0'f32, 2.0, 3.0, 4.0, 5.0, 6.0]))
let ai = a.convertTo(dtI32)
doAssert ai.dtype == dtI32
doAssert toSeq[int32](ai) == @[1'i32, 2, 3, 4, 5, 6]
let z = zeros(dtF32, @[2, 2])
doAssert toSeq[float32](z) == @[0'f32, 0, 0, 0]
let onesT = ones(dtI32, @[3])
doAssert toSeq[int32](onesT) == @[1'i32, 1, 1]
doAssert scalar(3.5'f32).shape == newSeq[int]()
doAssert dtF32.dtypeSize == 4
doAssert dtI64.dtypeSize == 8
doAssert dtBool.dtypeSize == 1

# --- npy round trips --------------------------------------------------------
let tmpDir = getTempDir()
let f32Path = tmpDir / "tract_test_f32.npy"
saveNpy(a, f32Path)
let a2 = loadNpy(f32Path)
doAssert a2.dtype == dtF32
doAssert a2.shape == @[2, 3]
doAssert a2.allClose(a)
removeFile(f32Path)

let ints = tensor(@[3], @[10'i64, -20, 30])
let iPath = tmpDir / "tract_test_i64.npy"
saveNpy(ints, iPath)
let i2 = loadNpy(iPath)
doAssert i2.dtype == dtI64
doAssert toSeq[int64](i2) == @[10'i64, -20, 30]
removeFile(iPath)

let flags = tensor(@[2, 2], @[true, false, false, true])
let bPath = tmpDir / "tract_test_bool.npy"
saveNpy(flags, bPath)
let b2 = loadNpy(bPath)
doAssert b2.dtype == dtBool
doAssert toSeq[bool](b2) == @[true, false, false, true]
removeFile(bPath)

let sc = tensor(@[], @[4.25'f64])
let sPath = tmpDir / "tract_test_scalar.npy"
saveNpy(sc, sPath)
let sc2 = loadNpy(sPath)
doAssert sc2.dtype == dtF64
doAssert sc2.shape.len == 0
doAssert sc2.toFloats() == @[4.25]
removeFile(sPath)

# --- programmatic symbolic model -------------------------------------------
block:
  let m = newModel()
  let x = m.addInput("x", parseFact("N,3,f32"))
  let c = m.addConst(tensor(@[3], @[1.0'f32, 2.0, 3.0]), "c")
  let sum = m.addNode(newOp(okAdd), @[x, c], 1, "sum")
  let outNode = m.addNode(newOp(okRelu), @[sum], 1, "relu")
  m.addOutput(outNode, "out")
  m.inferModelFacts()
  doAssert $m.inputFact(0) == "N,3,f32"
  doAssert $m.outputFact(0) == "N,3,f32"
  doAssert m.inputNames == @["x"]

  let inp = tensor(@[2, 3], @[-5.0'f32, 0.0, 3.0, 1.0, -2.0, 4.0])
  let res = runModel(m, @[inp])
  doAssert res.len == 1
  doAssert res[0].shape == @[2, 3]
  doAssert toSeq[float32](res[0]) == @[0.0'f32, 2.0, 6.0, 2.0, 0.0, 7.0]

  # concrete input facts enable strict runtime shape/dtype checking
  setInputFact(m, 0, parseFact("2,3,f32"))
  expectError("runtime input shape mismatch"):
    discard runModel(m, @[tensor(@[3, 3], newSeq[float32](9))])
  expectError("runtime input dtype mismatch"):
    discard runModel(m, @[tensor(@[2, 3], newSeq[int32](6))])

  # optimizer turns this small graph into source + constants
  let rt = runtimeForName("default")
  let runnable = rt.prepare(m)
  let st = spawnState(runnable)
  let res2 = st.run(@[inp])
  doAssert res2[0].allClose(res[0], 0.0, 0.0)
  let bubble = parseFact("N,6,f32")
  setInputFact(m, 0, bubble)
  doAssert $m.inputFact(0) == "N,6,f32"
  let fl = newModel()
  let xf = fl.addInput("x", parseFact("N,3,4,f32"))
  let fop = newOp(okFlatten)
  fop.axis = 1
  fop.hasAxis = true
  let fo = fl.addNode(fop, @[xf], 1, "flatten")
  fl.addOutput(fo, "y")
  fl.inferModelFacts()
  doAssert $fl.outputFact(0) == "N,12,f32"

# --- InferenceModel with dynamic input facts --------------------------------
let im = loadOnnx("tests/data/fixtures/binary.onnx")
doAssert im.inputCount() == 2
doAssert im.outputCount() == 14
doAssert im.inputName(0) == "a"
doAssert $im.inputFact(0) == "2,3,4,f32"
doAssert im.inputFactByName("b").concreteShape == @[3, 4]
im.setInputFact(0, parseFact("1,3,4,f32"))
im.analyse()
doAssert $im.outputFact(0) == "1,3,4,f32"
let model = im.intoModel()
let ra = tensor(@[1, 3, 4], newSeq[float32](12))
let rb = tensor(@[3, 4], newSeq[float32](12))
let outs = runModel(model, @[ra, rb])
doAssert outs[0].shape == @[1, 3, 4]
expectError("set_input_fact on missing input name"):
  im.setInputFact("nope", parseFact("1,3,4,f32"))
expectError("set_input_fact with wrong arity"):
  im.setInputFacts(@[parseFact("1,3,4,f32")])

# const_fold fixture: optimized model only contains constants and its input
let cf = loadOnnx("tests/data/fixtures/const_fold.onnx")
let cfRun = cf.intoRunnable()
for n in cfRun.model.nodes:
  doAssert n.op.kind in {okSource, okConst}, "unexpected non-constant node " & n.op.opName()
let cfOut = cfRun.run(@[tensor(@[1, 2], @[0.0'f32, 0.0])])
doAssert cfOut[0].shape == @[2, 2]
let cfGold = loadNpy("tests/data/golden/const_fold.out0.npy")
doAssert cfOut[0].allClose(cfGold, 1e-6, 1e-6)

# norm fixture: BatchNormalization is folded into the preceding Convolutions
let normIm = loadOnnx("tests/data/fixtures/norm.onnx")
let normRun = normIm.intoRunnable()
for n in normRun.model.nodes:
  doAssert n.op.kind != okBatchNorm, "BatchNormalization was not folded"

# in-memory model parsing
let powBytes = readFile("tests/data/fixtures/pow.onnx")
let pim = parseOnnxBuffer(powBytes)
doAssert pim.inputCount() == 2
doAssert pim.outputCount() == 1
doAssert pim.inputName(0) == "a"
doAssert pim.outputName(0) == "out"

# unsupported operator / bad runtime names raise TractError
expectError("unknown runtime"):
  discard runtimeForName("does-not-exist")
expectError("missing model file"):
  discard loadOnnx("tests/data/does-not-exist.onnx")

when compileOption("threads"):
  import std/[atomics, os as stdos, typedthreads]

  type PoolConcurrentCtx = object
    weight, nChunks, bad: int
    counts: array[64, int]

  proc poolConcurrentCb(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let c = cast[ptr PoolConcurrentCtx](arg)
    if chunk >= 0 and chunk < 64: c.counts[chunk] += c.weight

  proc poolConcurrentWorker(ctx: ptr PoolConcurrentCtx) {.thread, gcsafe, nimcall.} =
    let c = ctx
    for it in 0 ..< 300:
      for i in 0 ..< 64: c.counts[i] = 0
      parallelFor(c.nChunks, poolConcurrentCb, cast[pointer](c))
      for i in 0 ..< 64:
        let want = if i < c.nChunks: c.weight else: 0
        if c.counts[i] != want:
          c.bad += 1
          break

  type PoolCheckCtx = object
    counts: pointer
    n: int

  proc poolCountProc(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let ctx = cast[ptr PoolCheckCtx](arg)
    let arr = cast[ptr UncheckedArray[Atomic[int]]](ctx.counts)
    discard arr[chunk].fetchAdd(1, moRelaxed)

  proc poolNoopProc(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} = discard

  # Thread pool: skipped closed generations (main claims tiny jobs before
  # workers wake), exact-once chunk execution, sleep/wake and clean shutdown.
  let prevThreads = threadCount()
  setThreadCount(4)
  for round in 0..<3:
    for it in 0..<2000:
      let nc = [2, 3, 5, 17][it mod 4]
      parallelFor(nc, poolNoopProc, nil)
    var counts = newSeq[Atomic[int]](64)
    for i in 0..<64: counts[i].store(0)
    var ctx = PoolCheckCtx(counts: cast[pointer](addr counts[0]), n: 64)
    parallelFor(64, poolCountProc, addr ctx)
    for i in 0..<64:
      doAssert counts[i].load(moRelaxed) == 1, "pool chunk executed wrong number of times"
    stdos.sleep(2)
  setThreadCount(prevThreads)

  # Concurrent host threads sharing the global worker pool must serialize jobs.
  block:
    var ctxs: array[4, PoolConcurrentCtx]
    for i in 0 ..< 4:
      ctxs[i].weight = (i + 1) * 7
      ctxs[i].nChunks = 16 + i * 12
    var threads: array[4, Thread[ptr PoolConcurrentCtx]]
    for i in 0 ..< 4:
      createThread(threads[i], poolConcurrentWorker, addr ctxs[i])
    for i in 0 ..< 4:
      joinThread(threads[i])
    for c in ctxs: doAssert c.bad == 0, "concurrent parallelFor jobs interfered"

  # setThreadCount after pool startup caps per-job concurrency immediately.
  block:
    type ConcTrack = object
      active, maxActive, calls: Atomic[int]

    proc slowChunk(arg: pointer, c, nc: int) {.nimcall, gcsafe.} =
      let t = cast[ptr ConcTrack](arg)
      let cur = t.active.fetchAdd(1, moRelaxed) + 1
      var m = t.maxActive.load(moRelaxed)
      while cur > m:
        if t.maxActive.compareExchange(m, cur, moRelaxed):
          break
      stdos.sleep(2)
      discard t.active.fetchSub(1, moRelaxed)
      discard t.calls.fetchAdd(1, moRelaxed)

    let savedThreads = threadCount()
    if savedThreads >= 2:
      setThreadCount(2)
      doAssert threadCount() == 2
      var tr: ConcTrack
      parallelFor(8, slowChunk, addr tr)
      doAssert tr.calls.load() == 8
      doAssert tr.maxActive.load() <= 2, "parallelFor exceeded requested thread count"
      doAssert tr.maxActive.load() >= 1

      setThreadCount(1)
      var tr1: ConcTrack
      parallelFor(8, slowChunk, addr tr1)
      doAssert tr1.calls.load() == 8
      doAssert tr1.maxActive.load() == 1
    setThreadCount(savedThreads)
    setThreadCount(100_000)
    doAssert threadCount() <= 64, "setThreadCount must clamp oversized values"
    setThreadCount(savedThreads)

  # parallelRange covers every index exactly once for varied grain sizes.
  block:
    proc rangeCountProc(arg: pointer, lo, hi: int) {.nimcall, gcsafe.} =
      let arr = cast[ptr UncheckedArray[Atomic[int]]](arg)
      for i in lo ..< hi:
        discard arr[i].fetchAdd(1, moRelaxed)

    for (n, grain) in [(0, 4), (1, 1), (17, 1), (1000, 7), (513, 100_000), (4096, 128)]:
      var counts = newSeq[Atomic[int]](max(1, n))
      for i in 0 ..< max(1, n): counts[i].store(0)
      parallelRange(n, grain, rangeCountProc, cast[pointer](addr counts[0]))
      for i in 0 ..< n:
        doAssert counts[i].load() == 1, "parallelRange index not covered exactly once"
      for i in n ..< max(1, n):
        doAssert counts[i].load() == 0

  # Callback exception: workers must all leave before return/unwind, and pool
  # remains usable for subsequent jobs without stale writes into stack context.
  block:
    type ThrowCtx = object
      afterReturn, returned: Atomic[int]

    proc throwingChunk(arg: pointer, c, nc: int) {.nimcall, gcsafe.} =
      let t = cast[ptr ThrowCtx](arg)
      if t.returned.load(moAcquire) != 0:
        discard t.afterReturn.fetchAdd(1, moRelaxed)
      if c == 5:
        raise newException(ValueError, "chunk failure")
      stdos.sleep(1)

    var ctx: ThrowCtx
    var caught = false
    try:
      parallelFor(24, throwingChunk, addr ctx)
    except ValueError:
      caught = true
    doAssert caught, "parallelFor must propagate callback exceptions to caller"
    ctx.returned.store(1, moRelease)
    stdos.sleep(20)
    doAssert ctx.afterReturn.load(moRelaxed) == 0, "workers still running after parallelFor exit"

    var okCounts = newSeq[Atomic[int]](32)
    for i in 0..<32: okCounts[i].store(0)
    var okCtx = PoolCheckCtx(counts: cast[pointer](addr okCounts[0]), n: 32)
    parallelFor(32, poolCountProc, addr okCtx)
    for i in 0..<32:
      doAssert okCounts[i].load() == 1

# --- Dim DAG recursion & lazy check regression -------------------------------
block:
  var checkMsgEvals = 0
  proc makeCheckMsg(): string =
    inc checkMsgEvals
    result = "unused message"
  check(true, makeCheckMsg())
  doAssert checkMsgEvals == 0

  proc buildSharedDim(): Dim =
    var d = dimSym("T")
    for i in 0 ..< 40:
      let a = d + dimConst(i + 1)
      d = a + d
    result = d
  let d1 = buildSharedDim()
  let d2 = buildSharedDim()
  doAssert ($d1).len < 10000
  doAssert d1 == d2
  doAssert d1.symbols == @["T"]

# --- hand-written ONNX protobuf reader edge cases ---------------------------
import tract/onnx_proto

block:
  proc addVarint(s: var string, v: uint64) =
    var u = v
    while true:
      var b = uint8(u and 0x7F'u64)
      u = u shr 7
      if u != 0: b = b or 0x80'u8
      s.add char(b)
      if u == 0: break

  proc addTag(s: var string, field, wire: int) =
    addVarint(s, uint64((field shl 3) or wire))

  proc addBytes(s: var string, field: int, payload: string) =
    addTag(s, field, 2)
    addVarint(s, uint64(payload.len))
    s.add payload

  proc f32LeBytes(vals: openArray[float32]): string =
    for v in vals:
      let u = cast[uint32](v)
      for i in 0..<4:
        result.add char((u shr (8 * i)) and 0xFF'u32)

  proc f64LeBytes(vals: openArray[float64]): string =
    for v in vals:
      let u = cast[uint64](v)
      for i in 0..<8:
        result.add char((u shr (8 * i)) and 0xFF'u64)

  proc asBytes(s: string): seq[byte] =
    result = newSeq[byte](s.len)
    for i, c in s: result[i] = byte(c)

  var t1 = ""
  t1.addTag(1, 2); t1.addVarint(1); t1.addVarint(3)  # packed dims segment [3]
  t1.addTag(1, 0); t1.addVarint(1)                  # unpacked dim [1] -> [3, 1]
  t1.addTag(2, 0); t1.addVarint(1)                  # dataType FLOAT
  t1.addBytes(4, f32LeBytes([1.5'f32, 2.5'f32]))     # two packed segments
  t1.addBytes(4, f32LeBytes([-4.0'f32]))
  t1.addBytes(8, "w_multi")

  var t2 = ""
  t2.addBytes(1, "\x01\x02")                        # dims [2] as varints [1, 2] -> numel 2
  t2.addTag(2, 0); t2.addVarint(1)
  t2.addTag(4, 5); t2.add f32LeBytes([7.0'f32])      # unpacked float_data (wire 5)
  t2.addTag(4, 5); t2.add f32LeBytes([-8.0'f32])
  t2.addBytes(8, "w_unpacked")

  var t3 = ""
  t3.addBytes(1, "\x02")                            # dims [2]
  t3.addTag(2, 0); t3.addVarint(11)                 # DOUBLE
  t3.addBytes(10, f64LeBytes([1.25'f64, -2.5'f64]))
  t3.addBytes(8, "w_double")

  var t4 = ""
  t4.addBytes(1, "\x02")
  t4.addTag(2, 0); t4.addVarint(2)                  # UINT8
  t4.addBytes(9, "\x41\x42")                        # raw_data bytes
  t4.addBytes(8, "w_raw")

  var graph = ""
  for t in [t1, t2, t3, t4]:
    graph.addBytes(5, t)
  var model = ""
  model.addTag(1, 0); model.addVarint(8)
  model.addBytes(7, graph)

  let parsed = parseOnnxModel(model)
  doAssert parsed.irVersion == 8
  doAssert parsed.graph.initializers.len == 4
  let (n0, w0) = parsed.graph.initializers[0]
  doAssert n0 == "w_multi" and w0.dtype == dtF32 and w0.shape == @[3, 1]
  doAssert w0.data == asBytes(f32LeBytes([1.5'f32, 2.5'f32, -4.0'f32]))
  let (n1, w1) = parsed.graph.initializers[1]
  doAssert n1 == "w_unpacked" and w1.shape == @[1, 2]
  doAssert w1.data == asBytes(f32LeBytes([7.0'f32, -8.0'f32]))
  let (n2, w2) = parsed.graph.initializers[2]
  doAssert n2 == "w_double" and w2.dtype == dtF64
  doAssert w2.data == asBytes(f64LeBytes([1.25'f64, -2.5'f64]))
  let (n3, w3) = parsed.graph.initializers[3]
  doAssert n3 == "w_raw" and w3.dtype == dtU8 and w3.data == asBytes("\x41\x42")

  expectError("empty model buffer"):
    discard parseOnnxModel("")

  proc modelWithTensor(t: string): string =
    var g = ""
    g.addBytes(5, t)
    result = ""
    result.addBytes(7, g)

  expectError("packed float_data length not a multiple of 4"):
    var bad = ""
    bad.addBytes(1, "\x01")
    bad.addTag(2, 0); bad.addVarint(1)
    bad.addBytes(4, "12345")
    discard parseOnnxModel(modelWithTensor(bad))

  expectError("packed double_data length not a multiple of 8"):
    var bad = ""
    bad.addBytes(1, "\x01")
    bad.addTag(2, 0); bad.addVarint(11)
    bad.addBytes(10, "1234567")
    discard parseOnnxModel(modelWithTensor(bad))

  expectError("packed dims varint overrunning packed segment"):
    var bad = ""
    bad.addBytes(1, "\x80")  # continuation bit set at end of packed segment
    discard parseOnnxModel(modelWithTensor(bad))

  proc kvEntry(k, v: string): string =
    result.addBytes(1, k)
    result.addBytes(2, v)

  var extTensor = ""
  extTensor.addTag(1, 0); extTensor.addVarint(2)
  extTensor.addTag(2, 0); extTensor.addVarint(1)
  extTensor.addBytes(13, kvEntry("location", "weights.bin"))
  extTensor.addBytes(13, kvEntry("offset", "4"))
  extTensor.addBytes(13, kvEntry("length", "8"))
  extTensor.addBytes(8, "w_external")
  extTensor.addTag(14, 0); extTensor.addVarint(1)
  var extGraph = ""
  extGraph.addBytes(5, extTensor)
  var externalModel = ""
  externalModel.addTag(1, 0); externalModel.addVarint(8)
  externalModel.addBytes(7, extGraph)

  var plainGraph = ""
  var plainModel = ""
  plainModel.addTag(1, 0); plainModel.addVarint(8)
  plainModel.addBytes(7, plainGraph)

  let extDir = getTempDir() / ("tract_external_data_" & $getCurrentProcessId())
  let oldCwd = getCurrentDir()
  createDir(extDir)
  proc checkExternalTensor(om: OnnxModel) =
    doAssert om.graph.initializers.len == 1
    doAssert toSeq[float32](om.graph.initializers[0][1]) == @[3.5'f32, -2.25'f32]

  try:
    writeFile(extDir / "weights.bin",
              "XXXX" & f32LeBytes([3.5'f32, -2.25'f32]) & "tail")
    let modelPath = extDir / "model.onnx"
    writeFile(modelPath, externalModel)

    checkExternalTensor(loadOnnxModel(modelPath.replace(DirSep, '/')))

    when defined(windows):
      doAssert modelPath.rfind(DirSep) >= 0
      checkExternalTensor(loadOnnxModel(modelPath))
      checkExternalTensor(parseOnnxBuffer(externalModel, modelPath).onnx)

    checkExternalTensor(parseOnnxBuffer(externalModel, modelPath).onnx)

    setCurrentDir(extDir)
    checkExternalTensor(loadOnnxModel("model.onnx"))
    checkExternalTensor(parseOnnxBuffer(externalModel, "model.onnx").onnx)
    setCurrentDir(oldCwd)

    doAssert parseOnnxBuffer(plainModel, "/model.onnx").onnx.baseDir.len > 0
    expectError("external tensor data without a baseDir or model name"):
      discard parseOnnxModel(externalModel)
    expectError("external tensor data buffer without name"):
      discard parseOnnxBuffer(externalModel)
  finally:
    setCurrentDir(oldCwd)
    removeDir(extDir)

# --- OpenBLAS thread policy --------------------------------------------------
import tract/sysblas

block:
  let initialObThreads = sysBlasOpenBlasThreads()
  if initialObThreads >= 0:
    let explicitObThreads = getEnv("OPENBLAS_NUM_THREADS").len > 0 or
                            getEnv("GOTO_NUM_THREADS").len > 0 or
                            getEnv("OMP_NUM_THREADS").len > 0
    let savedTractThreads = threadCount()
    if explicitObThreads:
      doAssert sysBlasHasThreadControl() == (initialObThreads == 1)
      sysBlasPrepareMainThread(2)
      doAssert sysBlasOpenBlasThreads() == initialObThreads
      let explicitToken = sysBlasBeginParallel()
      doAssert sysBlasOpenBlasThreads() == initialObThreads
      sysBlasEndParallel(explicitToken)
      doAssert sysBlasOpenBlasThreads() == initialObThreads
      sysBlasPrepareMainThread(savedTractThreads)
      doAssert sysBlasOpenBlasThreads() == initialObThreads
    else:
      doAssert sysBlasHasThreadControl()
      setThreadCount(1)
      sysBlasPrepareMainThread(threadCount())
      let defaultObThreads = sysBlasOpenBlasThreads()
      doAssert defaultObThreads >= 1

      setThreadCount(2)
      sysBlasPrepareMainThread(threadCount())
      doAssert sysBlasOpenBlasThreads() == 1
      let parallelToken = sysBlasBeginParallel()
      doAssert sysBlasOpenBlasThreads() == 1
      sysBlasEndParallel(parallelToken)
      doAssert sysBlasOpenBlasThreads() == 1

      setThreadCount(1)
      sysBlasPrepareMainThread(threadCount())
      doAssert sysBlasOpenBlasThreads() == defaultObThreads
      let serialConvToken = sysBlasBeginParallel()
      doAssert sysBlasOpenBlasThreads() == 1
      sysBlasEndParallel(serialConvToken)
      doAssert sysBlasOpenBlasThreads() == 1

      setThreadCount(savedTractThreads)
      sysBlasPrepareMainThread(threadCount())

echo "core tests passed"
