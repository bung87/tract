## Graph rewrite correctness tests for MatMul+Bias -> Gemm and exact GELU fusion.

import std/[math, tables]
import tract

proc countKind(m: Model, k: OpKind): int =
  for n in m.nodes:
    if n.op.kind == k: inc result

proc randTensor(shape: openArray[int], seed: int): Tensor =
  var s = uint64(seed * 10007 + 17)
  var vals = newSeq[float32](shapeNumel(shape))
  for i in 0 ..< vals.len:
    s = s * 6364136223846793005'u64 + 1442695040888963407'u64
    vals[i] = float32(int((s shr 32) mod 2000) - 1000) / 250.0'f32
  fromSlice[float32](shape, vals)

proc assertClose(a, b: Tensor, tol: float64, label: string) =
  doAssert a.dtype == b.dtype, label & ": dtype mismatch " & $a.dtype & " vs " & $b.dtype
  doAssert a.shape == b.shape, label & ": shape mismatch " & $a.shape & " vs " & $b.shape
  let fa = a.toFloats()
  let fb = b.toFloats()
  for i in 0 ..< fa.len:
    doAssert abs(fa[i] - fb[i]) <= tol,
      label & ": mismatch at " & $i & ": " & $fa[i] & " vs " & $fb[i]

proc checkGraph(mBuilder: proc(): Model, inputs: seq[Tensor],
                label: string, tol = 1e-5, extraCheck: proc(m: Model) = nil) =
  let refM = mBuilder()
  inferModelFacts(refM)
  let refOuts = runModel(refM, inputs)
  let optM = intoRunnable(mBuilder()).model
  inferModelFacts(optM)
  let optOuts = runModel(optM, inputs)
  doAssert refOuts.len == optOuts.len, label & ": output count mismatch"
  for k in 0 ..< refOuts.len:
    assertClose(optOuts[k], refOuts[k], tol, label & " output " & $k)
  if extraCheck != nil:
    extraCheck(optM)

proc hasOneGemmOnly(m: Model) =
  doAssert countKind(m, okGemm) == 1, "expected 1 Gemm node, got " & $countKind(m, okGemm)
  doAssert countKind(m, okMatMul) == 0, "expected 0 MatMul nodes after MatMul+Bias fusion"
  doAssert countKind(m, okAdd) == 0, "expected 0 Add nodes after MatMul+Bias fusion"

proc hasOneGeluOnly(m: Model) =
  doAssert countKind(m, okGelu) == 1, "expected 1 Gelu node"
  doAssert countKind(m, okErf) == 0, "expected Erf to be pruned"
  doAssert countKind(m, okMul) == 0 and countKind(m, okDiv) == 0 and countKind(m, okAdd) == 0

# --- MatMul + Bias positive cases --------------------------------------------

proc makeMM(aShape, bShape, biasShape: openArray[int], biasFirst = false,
            scaleBias: float32 = 1.0'f32, secondOutput = false): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor(aShape, 1)))
  let w = result.addConst(randTensor(bShape, 2), "w")
  var bT = randTensor(biasShape, 3)
  if scaleBias != 1.0'f32:
    let vals = bT.toFloats()
    var scaled = newSeq[float32](vals.len)
    for i in 0 ..< scaled.len: scaled[i] = float32(vals[i]) * scaleBias
    bT = fromSlice[float32](biasShape, scaled)
  let b = result.addConst(bT, "b")
  let mm = result.addNode(newOp(okMatMul), [x, w], name = "mm")
  let add = result.addNode(newOp(okAdd), (if biasFirst: [b, mm] else: [mm, b]), name = "add")
  result.addOutput(add, "out")
  if secondOutput:
    result.addOutput(mm, "mm_out")

checkGraph(proc(): Model = makeMM([1, 5, 4], [4, 6], [6]), @[randTensor([1, 5, 4], 1)],
           "MM+Bias 3D [6]", 1e-4, hasOneGemmOnly)
checkGraph(proc(): Model = makeMM([5, 4], [4, 6], [6]), @[randTensor([5, 4], 1)],
           "MM+Bias 2D [6]", 1e-4, hasOneGemmOnly)
checkGraph(proc(): Model = makeMM([1, 5, 4], [4, 6], [6], biasFirst = true),
           @[randTensor([1, 5, 4], 1)], "MM+Bias reversed Add order", 1e-4, hasOneGemmOnly)
checkGraph(proc(): Model = makeMM([1, 5, 4], [4, 6], [5, 6]),
           @[randTensor([1, 5, 4], 1)], "MM+Bias full [M,N] bias", 1e-4, hasOneGemmOnly)
checkGraph(proc(): Model = makeMM([1, 5, 4], [4, 6], [1, 6]),
           @[randTensor([1, 5, 4], 1)], "MM+Bias [1,N] bias", 1e-4, hasOneGemmOnly)
checkGraph(proc(): Model = makeMM([2, 3, 4], [4, 5], [5]),
           @[randTensor([2, 3, 4], 1)], "MM+Bias multi-batch A", 1e-4, hasOneGemmOnly)

# Scalar bias (rank 0) is broadcast-compatible with Gemm C too.
proc makeScalarBiasMM(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([1, 5, 4], 11)))
  let w = result.addConst(randTensor([4, 6], 12))
  let b = result.addConst(scalar(0.75'f32))
  let mm = result.addNode(newOp(okMatMul), [x, w])
  let add = result.addNode(newOp(okAdd), [mm, b])
  result.addOutput(add)
checkGraph(makeScalarBiasMM, @[randTensor([1, 5, 4], 11)], "MM+scalar bias", 1e-4, hasOneGemmOnly)

# Float64 Gemm path on macOS falls back to portable loop; still equivalent.
proc makeF64MM(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([5, 4], 1).convertTo(dtF64)))
  let w = result.addConst(randTensor([4, 6], 2).convertTo(dtF64))
  let b = result.addConst(randTensor([6], 3).convertTo(dtF64))
  let mm = result.addNode(newOp(okMatMul), [x, w])
  let add = result.addNode(newOp(okAdd), [mm, b])
  result.addOutput(add)
checkGraph(makeF64MM, @[randTensor([5, 4], 1).convertTo(dtF64)], "MM+Bias f64", 1e-9, hasOneGemmOnly)

# --- MatMul + Bias negative / shared-consumer cases ---------------------------

proc makeDtypeMismatchMM(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([5, 4], 1)))
  let w = result.addConst(randTensor([4, 6], 2))
  let b = result.addConst(randTensor([6], 3).convertTo(dtF64))
  let mm = result.addNode(newOp(okMatMul), [x, w])
  let add = result.addNode(newOp(okAdd), [mm, b])
  result.addOutput(add)

proc expectNoGemm(m: Model) =
  doAssert countKind(m, okGemm) == 0, "Gemm must NOT be created for this case"
  doAssert countKind(m, okMatMul) == 1, "MatMul must remain"

checkGraph(makeDtypeMismatchMM, @[randTensor([5, 4], 1)], "MM+Bias dtype mismatch skip",
           1e-4, expectNoGemm)

proc makeRank3BMM(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([1, 5, 4], 1)))
  let w = result.addConst(randTensor([1, 4, 6], 2))
  let b = result.addConst(randTensor([6], 3))
  let mm = result.addNode(newOp(okMatMul), [x, w])
  let add = result.addNode(newOp(okAdd), [mm, b])
  result.addOutput(add)
checkGraph(makeRank3BMM, @[randTensor([1, 5, 4], 1)], "MM+Bias rank-3 B skip",
           1e-4, expectNoGemm)

proc sharedMMCheck(m: Model) =
  doAssert countKind(m, okGemm) == 1 and countKind(m, okMatMul) == 1,
    "shared MatMul output must be kept while bias consumer becomes Gemm"
checkGraph(proc(): Model = makeMM([1, 5, 4], [4, 6], [6], secondOutput = true),
           @[randTensor([1, 5, 4], 1)], "MM+Bias shared MatMul consumer", 1e-4, sharedMMCheck)

# --- Exact GELU cases ---------------------------------------------------------

proc buildGeluVariant(kindVariant: int, divConst = 1.4142135381698608'f32,
                      halfConst = 0.5'f32): Model =
  result = newModel()
  let shape = @[2, 37]
  let x = result.addInput("x", factOfTensor(randTensor(shape, 21)))
  let y = result.addInput("y", factOfTensor(randTensor(shape, 22)))
  let c1 = result.addConst(scalar(1.0'f32))
  let cD = result.addConst(scalar(divConst))
  let cH = result.addConst(scalar(halfConst))
  let mulSrc = if kindVariant == 5: y else: x  # variant 5: Div on x, Mul on y
  let divN = if kindVariant == 1:
    # Mul by 1/sqrt(2)
    result.addNode(newOp(okMul), [result.addConst(scalar(0.7071067811865475'f32)), x], name = "s")
  else:
    result.addNode(newOp(okDiv), [x, cD], name = "s")
  let erfN = result.addNode(newOp(okErf), [divN], name = "erf")
  let addN = result.addNode(newOp(okAdd), [c1, erfN], name = "a")
  if kindVariant == 4:
    # Variant B: Mul(Mul(x, 0.5), addN)
    let mh = result.addNode(newOp(okMul), [cH, mulSrc], name = "mh")
    let outN = result.addNode(newOp(okMul), [addN, mh], name = "out")
    result.addOutput(outN)
  else:
    let m1 = result.addNode(newOp(okMul), [addN, mulSrc], name = "m1")
    let m2 = result.addNode(newOp(okMul), [cH, m1], name = "out")
    result.addOutput(m2)
  discard cD

let gx = @[randTensor([2, 37], 21), randTensor([2, 37], 22)]
for v in [0, 1, 4]:
  checkGraph(proc(): Model = buildGeluVariant(v), gx,
             "Exact GELU variant " & $v, 1e-5, hasOneGeluOnly)

proc expectNoGeluRewrite(m: Model) =
  doAssert countKind(m, okErf) == 1, "Erf must remain when pattern does not match"
  doAssert countKind(m, okGelu) == 0, "Gelu node must not be synthesized"

checkGraph(proc(): Model = buildGeluVariant(0, divConst = 1.3'f32), gx,
           "GELU wrong sqrt2 const skip", 1e-6, expectNoGeluRewrite)
checkGraph(proc(): Model = buildGeluVariant(0, halfConst = 0.6'f32), gx,
           "GELU wrong half const skip", 1e-6, expectNoGeluRewrite)
checkGraph(proc(): Model = buildGeluVariant(5), gx,
           "GELU mismatched x operand skip", 1e-6, expectNoGeluRewrite)

# Tanh-approximate GELU operator node is never touched or rewritten.
proc makeTanhGelu(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([4, 8], 31)))
  let g = newOp(okGelu)
  g.mode = "tanh"
  let gn = result.addNode(g, [x])
  result.addOutput(gn)
proc tanhModeKept(m: Model) =
  doAssert countKind(m, okGelu) == 1 and countKind(m, okErf) == 0
  for n in m.nodes:
    if n.op.kind == okGelu: doAssert n.op.mode == "tanh"
checkGraph(makeTanhGelu, @[randTensor([4, 8], 31)], "Tanh GELU untouched", 1e-6, tanhModeKept)

# Shared intermediate (Erf output also consumed by another branch) must survive.
proc makeSharedErf(): Model =
  result = newModel()
  let shape = @[2, 37]
  let x = result.addInput("x", factOfTensor(randTensor(shape, 41)))
  let cS2 = result.addConst(scalar(1.4142135381698608'f32))
  let c1 = result.addConst(scalar(1.0'f32))
  let cH = result.addConst(scalar(0.5'f32))
  let d = result.addNode(newOp(okDiv), [x, cS2])
  let erfN = result.addNode(newOp(okErf), [d])
  let a = result.addNode(newOp(okAdd), [erfN, c1])
  let m1 = result.addNode(newOp(okMul), [x, a])
  let m2 = result.addNode(newOp(okMul), [m1, cH])
  let side = result.addNode(newOp(okAdd), [erfN, x], name = "side_consumer")
  result.addOutput(m2, "main")
  result.addOutput(side, "side")
proc sharedErfKept(m: Model) =
  doAssert countKind(m, okGelu) == 1 and countKind(m, okErf) == 1,
    "shared Erf must survive DCE while GELU branch fuses"
checkGraph(makeSharedErf, @[randTensor([2, 37], 41)], "GELU shared Erf consumer",
           1e-5, sharedErfKept)


# --- Milestone 3: BiasGelu and SkipLayerNorm fusion -----------------------------

proc hasOneBiasGeluGemm(m: Model) =
  doAssert countKind(m, okGemm) == 1, "expected single fused Gemm"
  doAssert countKind(m, okGelu) == 0 and countKind(m, okAdd) == 0 and countKind(m, okMatMul) == 0
  for n in m.nodes:
    if n.op.kind == okGemm:
      doAssert n.op.fusedAct == 3'u8, "Gemm fusedAct must be exact GELU (3)"
      doAssert n.inputs.len == 3, "bias input must be present on BiasGelu Gemm"

# Build exact PyTorch GELU chain after MatMul+Bias and fuse all the way to Gemm.
proc buildMMMatBiasExactGelu(aShape, bShape, biasShape: openArray[int], extraOut = false): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor(aShape, 51)))
  let w = result.addConst(randTensor(bShape, 52), "w")
  let b = result.addConst(randTensor(biasShape, 53), "b")
  let cS = result.addConst(scalar(1.4142135381698608'f32))
  let c1 = result.addConst(scalar(1.0'f32))
  let cH = result.addConst(scalar(0.5'f32))
  let mm = result.addNode(newOp(okMatMul), [x, w])
  let biasAdd = result.addNode(newOp(okAdd), [mm, b])
  let d = result.addNode(newOp(okDiv), [biasAdd, cS])
  let erfN = result.addNode(newOp(okErf), [d])
  let a = result.addNode(newOp(okAdd), [erfN, c1])
  let m1 = result.addNode(newOp(okMul), [biasAdd, a])
  let outN = result.addNode(newOp(okMul), [m1, cH])
  result.addOutput(outN)
  if extraOut: result.addOutput(biasAdd, "linear_out")

checkGraph(proc(): Model = buildMMMatBiasExactGelu([1, 7, 16], [16, 32], [32]),
           @[randTensor([1, 7, 16], 51)], "MatMul+Bias+GELU -> BiasGelu", 1e-4, hasOneBiasGeluGemm)
checkGraph(proc(): Model = buildMMMatBiasExactGelu([11, 16], [16, 32], [32]),
           @[randTensor([11, 16], 51)], "2D BiasGelu", 1e-4, hasOneBiasGeluGemm)

# Without bias: Gemm with 2 inputs still fuses GELU epilogue.
proc buildMatMulGeluNoBias(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([4, 8], 61)))
  let w = result.addConst(randTensor([8, 12], 62))
  let gOp = newOp(okGemm)
  gOp.alpha = 1.0'f32
  gOp.beta = 1.0'f32
  let g = result.addNode(gOp, [x, w])
  let outN = result.addNode(newOp(okGelu), [g])
  result.addOutput(outN)
proc geluOnGemmNoBias(m: Model) =
  doAssert countKind(m, okGemm) == 1 and countKind(m, okGelu) == 0
  for n in m.nodes:
    if n.op.kind == okGemm: doAssert n.op.fusedAct == 3'u8 and n.inputs.len == 2
checkGraph(buildMatMulGeluNoBias, @[randTensor([4, 8], 61)], "MatMul+GELU (no bias)", 1e-4, geluOnGemmNoBias)

# Tanh GELU after Gemm must NOT be fused into exact GELU epilogue.
proc buildGemmTanhGelu(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([4, 8], 63)))
  let w = result.addConst(randTensor([8, 12], 64))
  let b = result.addConst(randTensor([12], 65))
  let mm = result.addNode(newOp(okMatMul), [x, w])
  let g = result.addNode(newOp(okAdd), [mm, b])
  let geluT = newOp(okGelu)
  geluT.mode = "tanh"
  let outN = result.addNode(geluT, [g])
  result.addOutput(outN)
proc gemmNoFusedActTanh(m: Model) =
  doAssert countKind(m, okGelu) == 1
  for n in m.nodes:
    if n.op.kind == okGemm: doAssert n.op.fusedAct == 0'u8
checkGraph(buildGemmTanhGelu, @[randTensor([4, 8], 63)], "Gemm + tanh GELU not fused into Gemm",
           1e-5, gemmNoFusedActTanh)

# Shared linear output prevents Gemm epilogue fusion, result still exact.
proc gemmSharedNoFused(m: Model) =
  for n in m.nodes:
    if n.op.kind == okGemm: doAssert n.op.fusedAct == 0'u8
  doAssert countKind(m, okGelu) == 1
checkGraph(proc(): Model = buildMMMatBiasExactGelu([1, 7, 16], [16, 32], [32], extraOut = true),
           @[randTensor([1, 7, 16], 51)], "BiasGelu with shared linear out", 1e-4, gemmSharedNoFused)

# SkipLayerNorm positive cases (both Add operand orders, f64 too).
proc makeLayerNormOp(): Op =
  result = newOp(okLayerNorm)
  result.axis = -1
  result.hasAxis = true
  result.epsilon = 1e-5'f32

proc makeSkipLN(shape: openArray[int], swapInputs = false, f64 = false): Model =
  result = newModel()
  var x = result.addInput("x", factOfTensor(randTensor(shape, 71)))
  var r = result.addInput("r", factOfTensor(randTensor(shape, 72)))
  var g = result.addConst(randTensor([shape[^1]], 73))
  var b = result.addConst(randTensor([shape[^1]], 74))
  if f64:
    # Convert input facts/tensors via Cast nodes to f64 for realistic typed graph
    let cX = newOp(okCast); cX.toDType = dtF64
    let cR = newOp(okCast); cR.toDType = dtF64
    x = result.addNode(cX, [x])
    r = result.addNode(cR, [r])
    g = result.addConst(randTensor([shape[^1]], 73).convertTo(dtF64))
    b = result.addConst(randTensor([shape[^1]], 74).convertTo(dtF64))
  let addE = if swapInputs: [x, r] else: [r, x]
  let addN = result.addNode(newOp(okAdd), addE)
  let ln = result.addNode(makeLayerNormOp(), [addN, g, b])
  result.addOutput(ln)


proc oneSkipLN(m: Model) =
  doAssert countKind(m, okLayerNorm) == 1 and countKind(m, okAdd) == 0
  for n in m.nodes:
    if n.op.kind == okLayerNorm:
      doAssert n.op.fusedAdd and n.inputs.len == 4

checkGraph(proc(): Model = makeSkipLN([2, 19, 32]), @[randTensor([2, 19, 32], 71), randTensor([2, 19, 32], 72)],
           "SkipLayerNorm", 1e-5, oneSkipLN)
checkGraph(proc(): Model = makeSkipLN([19, 32], swapInputs = true), @[randTensor([19, 32], 71), randTensor([19, 32], 72)],
           "SkipLayerNorm swapped Add order", 1e-5, oneSkipLN)
checkGraph(proc(): Model = makeSkipLN([2, 9, 16], f64 = true), @[randTensor([2, 9, 16], 71), randTensor([2, 9, 16], 72)],
           "SkipLayerNorm f64", 1e-8, oneSkipLN)

# Shared residual Add consumed by both LayerNorm and another graph output:
# fused LayerNorm works and DCE keeps the standalone Add for the other output.
proc makeSharedSkipLN(): Model =
  result = newModel()
  let shape = @[3, 24]
  let x = result.addInput("x", factOfTensor(randTensor(shape, 81)))
  let r = result.addInput("r", factOfTensor(randTensor(shape, 82)))
  let g = result.addConst(ones(dtF32, [24]))
  let b = result.addConst(zeros(dtF32, [24]))
  let addN = result.addNode(newOp(okAdd), [x, r])
  let ln = result.addNode(makeLayerNormOp(), [addN, g, b])
  result.addOutput(ln, "norm")
  result.addOutput(addN, "sum")
proc sharedSkipKept(m: Model) =
  doAssert countKind(m, okLayerNorm) == 1 and countKind(m, okAdd) == 1
  for n in m.nodes:
    if n.op.kind == okLayerNorm: doAssert n.op.fusedAdd
checkGraph(makeSharedSkipLN, @[randTensor([3, 24], 81), randTensor([3, 24], 82)],
           "SkipLayerNorm shared residual", 1e-5, sharedSkipKept)


# --- SiLU (Sigmoid * x) fusion -----------------------------------------------

proc makeSiluClean(xShape: openArray[int], swapped = false,
                   otherOperand = false, sharedSig = false): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor(xShape, 91)))
  let y = result.addInput("y", factOfTensor(randTensor(xShape, 92)))
  let sig = result.addNode(newOp(okSigmoid), [x], name = "sig")
  let rhs = if otherOperand: y else: x
  let m = result.addNode(newOp(okMul),
    (if swapped: [sig, rhs] else: [rhs, sig]), name = "mul")
  result.addOutput(m, "out")
  if sharedSig:
    result.addOutput(sig, "sig_out")

proc oneSiluOnly(m: Model) =
  doAssert countKind(m, okSilu) == 1, "expected 1 Silu node"
  doAssert countKind(m, okSigmoid) == 0 and countKind(m, okMul) == 0

checkGraph(proc(): Model = makeSiluClean([2, 19, 16]), @[randTensor([2, 19, 16], 91), randTensor([2, 19, 16], 92)],
           "SiLU pattern", 1e-5, oneSiluOnly)
checkGraph(proc(): Model = makeSiluClean([2, 19, 16], swapped = true), @[randTensor([2, 19, 16], 91), randTensor([2, 19, 16], 92)],
           "SiLU pattern swapped Mul", 1e-5, oneSiluOnly)

proc noSiluKept(m: Model) =
  doAssert countKind(m, okSilu) == 0 and countKind(m, okMul) == 1 and countKind(m, okSigmoid) == 1
checkGraph(proc(): Model = makeSiluClean([2, 16], otherOperand = true), @[randTensor([2, 16], 91), randTensor([2, 16], 92)],
           "SiLU different operand skip", 1e-5, noSiluKept)

proc sharedSiluKept(m: Model) =
  doAssert countKind(m, okSilu) == 1 and countKind(m, okSigmoid) == 1 and countKind(m, okMul) == 0
checkGraph(proc(): Model = makeSiluClean([2, 16], sharedSig = true), @[randTensor([2, 16], 91), randTensor([2, 16], 92)],
           "SiLU shared Sigmoid", 1e-5, sharedSiluKept)

# --- Scalar scale folding into MatMul/Gemm ------------------------------------

proc makeScaledMM(aShape, bShape: openArray[int], scaleVal = 0.125'f32,
                  scaleLeft = false, vecScale = false, sharedMM = false,
                  withBias = false): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor(aShape, 101)))
  let w = result.addConst(randTensor(bShape, 102), "w")
  let mm = result.addNode(newOp(okMatMul), [x, w], name = "mm")
  let sT = if vecScale: randTensor([bShape[^1]], 103) else: scalar(scaleVal)
  let s = result.addConst(sT, "s")
  let mulN = result.addNode(newOp(okMul),
    (if scaleLeft: [s, mm] else: [mm, s]), name = "scale")
  if withBias:
    let b = result.addConst(randTensor([bShape[^1]], 104), "b")
    let addN = result.addNode(newOp(okAdd), [mulN, b], name = "bias")
    result.addOutput(addN, "out")
  else:
    result.addOutput(mulN, "out")
  if sharedMM:
    result.addOutput(mm, "mm_out")

proc makeMMScaleP(m: Model) =
  doAssert countKind(m, okMatMul) == 1 and countKind(m, okMul) == 0
  for n in m.nodes:
    if n.op.kind == okMatMul: doAssert abs(n.op.alpha - 0.125'f32) < 1e-7

checkGraph(proc(): Model = makeScaledMM([2, 8, 16], [16, 32]), @[randTensor([2, 8, 16], 101)],
           "MatMul scalar scale batched", 1e-4, makeMMScaleP)
checkGraph(proc(): Model = makeScaledMM([2, 8, 16], [16, 32], scaleLeft = true), @[randTensor([2, 8, 16], 101)],
           "MatMul scalar scale left const", 1e-4, makeMMScaleP)

proc oneGemmScaled(m: Model) =
  doAssert countKind(m, okGemm) == 1 and countKind(m, okMatMul) == 0 and
           countKind(m, okMul) == 0 and countKind(m, okAdd) == 0
  for n in m.nodes:
    if n.op.kind == okGemm: doAssert abs(n.op.alpha - 0.125'f32) < 1e-6

checkGraph(proc(): Model = makeScaledMM([8, 16], [16, 32], withBias = true), @[randTensor([8, 16], 101)],
           "MatMul scale + bias folds to scaled Gemm", 1e-4, oneGemmScaled)

proc noMatMulScaleFold(m: Model) =
  doAssert countKind(m, okMul) == 1 and countKind(m, okMatMul) == 1
checkGraph(proc(): Model = makeScaledMM([4, 16], [16, 1]), @[randTensor([4, 16], 101)],
           "MatMul N==1 vector scale", 1e-5, proc(m: Model) =
             doAssert countKind(m, okMatMul) == 1 and countKind(m, okMul) == 0)
checkGraph(proc(): Model = makeScaledMM([8, 16], [16, 32], vecScale = true), @[randTensor([8, 16], 101)],
           "MatMul vector scale skip", 1e-4, noMatMulScaleFold)
checkGraph(proc(): Model = makeScaledMM([8, 16], [16, 32], sharedMM = true), @[randTensor([8, 16], 101)],
           "MatMul shared producer scale skip", 1e-4, noMatMulScaleFold)

proc makeScaledGemm(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([8, 16], 105)))
  let w = result.addConst(randTensor([16, 32], 106))
  let b = result.addConst(randTensor([32], 107))
  let g = result.addNode(newOp(okGemm), [x, w, b])
  result.nodes[g.node].op.alpha = 1.0'f32
  result.nodes[g.node].op.beta = 1.0'f32
  let s = result.addConst(scalar(0.25'f32))
  let mulN = result.addNode(newOp(okMul), [g, s])
  result.addOutput(mulN)

proc gemmScaledKept(m: Model) =
  doAssert countKind(m, okGemm) == 1 and countKind(m, okMul) == 0
  for n in m.nodes:
    if n.op.kind == okGemm:
      doAssert abs(n.op.alpha - 0.25'f32) < 1e-6 and abs(n.op.beta - 0.25'f32) < 1e-6

checkGraph(makeScaledGemm, @[randTensor([8, 16], 105)],
           "Gemm scalar scale folds alpha and beta", 1e-4, gemmScaledKept)

# Nonlinear Gemm epilogue must NOT absorb an outer scale into alpha/beta.
proc makeGeluGemmScale(): Model =
  result = newModel()
  let x = result.addInput("x", factOfTensor(randTensor([8, 16], 105)))
  let w = result.addConst(randTensor([16, 32], 106))
  let g = result.addNode(newOp(okGemm), [x, w])
  result.nodes[g.node].op.alpha = 1.0'f32
  result.nodes[g.node].op.beta = 1.0'f32
  let gel = result.addNode(newOp(okGelu), [g])
  let s = result.addConst(scalar(0.25'f32))
  let mulN = result.addNode(newOp(okMul), [gel, s])
  result.addOutput(mulN)

proc geluEpilogueNotScaled(m: Model) =
  doAssert countKind(m, okGemm) == 1 and countKind(m, okMul) == 1
  for n in m.nodes:
    if n.op.kind == okGemm:
      doAssert n.op.fusedAct == 3'u8 and abs(n.op.alpha - 1.0'f32) < 1e-6
checkGraph(makeGeluGemmScale, @[randTensor([8, 16], 105)],
           "Gemm+GELU outer scale not folded into alpha", 1e-5, geluEpilogueNotScaled)

# --- Softmax bias (Add -> Softmax/LogSoftmax) fusion --------------------------

proc makeSoftmaxBiasAdd(inShape, bShape: openArray[int], axis = -1, scalarBias = false,
                        sharedAdd = false, useLog = false, f64 = false): Model =
  result = newModel()
  let dt = if f64: dtF64 else: dtF32
  var xT = randTensor(inShape, 111)
  var bT = if scalarBias: scalar(0.5'f32) else: randTensor(bShape, 112)
  if f64:
    xT = xT.convertTo(dtF64)
    bT = bT.convertTo(dtF64)
  let x = result.addInput("x", factOfTensor(xT))
  let b = if scalarBias: result.addConst(bT, "b") else: result.addInput("b", factOfTensor(bT))
  let addN = result.addNode(newOp(okAdd), [x, b], name = "add")
  let sm = result.addNode(newOp(if useLog: okLogSoftmax else: okSoftmax), [addN], name = "sm")
  result.nodes[sm.node].op.axis = axis
  result.nodes[sm.node].op.hasAxis = true
  result.addOutput(sm, "out")
  if sharedAdd:
    result.addOutput(addN, "add_out")

proc oneFusedSoftmax(m: Model) =
  var found = false
  for n in m.nodes:
    if n.op.kind in {okSoftmax, okLogSoftmax}:
      found = true
      doAssert n.op.fusedAdd and n.inputs.len == 2, "expected fusedAdd Softmax"
  doAssert found and countKind(m, okAdd) == 0, "expected no standalone Add"

checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 12, 197], [197]), @[randTensor([2, 12, 197], 111), randTensor([197], 112)],
           "Softmax + last-dim bias vector", 1e-5, oneFusedSoftmax)
checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 5, 6], [2, 5, 6], axis = 1), @[randTensor([2, 5, 6], 111), randTensor([2, 5, 6], 112)],
           "Strided Softmax (inner != 1) + full-shape bias", 1e-5, oneFusedSoftmax)
checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 16], [], scalarBias = true), @[randTensor([2, 16], 111)],
           "Softmax + scalar bias", 1e-5, oneFusedSoftmax)
checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 4, 16], [1, 1, 16]), @[randTensor([2, 4, 16], 111), randTensor([1, 1, 16], 112)],
           "Softmax + [1,1,S] broadcast bias", 1e-5, oneFusedSoftmax)
checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 4, 16], [16], useLog = true), @[randTensor([2, 4, 16], 111), randTensor([16], 112)],
           "LogSoftmax + bias vector", 1e-4, oneFusedSoftmax)
checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 16], [16], f64 = true), @[randTensor([2, 16], 111).convertTo(dtF64), randTensor([16], 112).convertTo(dtF64)],
           "Softmax f64 + bias vector", 1e-9, oneFusedSoftmax)

proc softAddNotFused(m: Model) =
  var found = false
  for n in m.nodes:
    if n.op.kind in {okSoftmax, okLogSoftmax}:
      found = true
      doAssert not n.op.fusedAdd and n.inputs.len == 1
  doAssert found and countKind(m, okAdd) == 1

checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 16], [16], sharedAdd = true), @[randTensor([2, 16], 111), randTensor([16], 112)],
           "Softmax shared Add skip", 1e-5, softAddNotFused)
checkGraph(proc(): Model = makeSoftmaxBiasAdd([2, 16, 8], [1, 16, 1]), @[randTensor([2, 16, 8], 111), randTensor([1, 16, 1], 112)],
           "Softmax unsupported broadcast bias skip", 1e-5, softAddNotFused)

echo "fusion tests passed"
