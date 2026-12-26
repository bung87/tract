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
  import std/[atomics, os as stdos]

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

echo "core tests passed"
