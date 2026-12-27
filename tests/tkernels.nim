## Numerical correctness tests for optimized CPU kernels (Softmax, Transpose,
## LayerNorm, GELU, Erf, Gemm) against trusted math reference formulas.

import std/[math, random, sequtils]
import tract
import tract/eval

proc makeSoftmaxOp(): Op =
  result = newOp(okSoftmax)
  result.axis = -1
  result.hasAxis = true

proc transposeOp(perm: openArray[int]): Op =
  result = newOp(okTranspose)
  result.axes = @perm
  result.hasAxes = true

proc refSoftmax(x: seq[float64], isLog: bool): seq[float64] =
  result = newSeq[float64](x.len)
  if x.len == 0: return
  var mx = -Inf
  for v in x:
    if v > mx or v != v: mx = v
  var sum = 0.0
  for i, v in x:
    let e = exp(v - mx)
    result[i] = e
    sum += e
  if isLog:
    let lsum = ln(sum)
    for i, v in x: result[i] = v - mx - lsum
  else:
    for i in 0 ..< x.len: result[i] = result[i] / sum

proc randData(n: int, lo, hi: float, seed: int): seq[float32] =
  var r = initRand(seed)
  result = newSeq[float32](n)
  for i in 0 ..< n: result[i] = float32(r.rand(lo .. hi))

proc checkClose(a: seq[float64], b: seq[float64], tol: float64, label: string) =
  doAssert a.len == b.len, label & ": length mismatch"
  for i in 0 ..< a.len:
    let ok = if a[i].isNaN: b[i].isNaN
             elif a[i] == Inf: b[i] == Inf
             elif a[i] == -Inf: b[i] == -Inf
             else: abs(a[i] - b[i]) <= tol + tol * abs(b[i])
    doAssert ok, label & ": mismatch at " & $i & ": got " & $a[i] & " want " & $b[i]

# --- Softmax: shapes, axes, extreme values, LogSoftmax, NaN/Inf ---------------

for shape in [@[1, 12, 197, 64], @[1, 12, 197, 197], @[5, 7, 13], @[2, 3, 4, 5], @[1, 1]]:
  for axis in [0, shape.len - 1, shape.len div 2]:
    let data = randData(shapeNumel(shape), -15, 15, shape.len * 31 + axis)
    let t = tensor(shape, data)
    for kind in [okSoftmax, okLogSoftmax]:
      let op = newOp(kind)
      op.axis = axis
      op.hasAxis = true
      let outT = evalOp(op, [t], 1)[0]
      doAssert outT.shape == shape
      let got = outT.toFloats()
      # Reference per row along `axis` (strided inner).
      let outer = prodInts(shape[0 ..< axis])
      let inner = prodInts(shape[axis + 1 ..< shape.len])
      let dimA = shape[axis]
      var want = newSeq[float64](got.len)
      for o in 0 ..< outer:
        for j in 0 ..< inner:
          var row = newSeq[float64](dimA)
          for k in 0 ..< dimA: row[k] = float64(data[(o * dimA + k) * inner + j])
          let r = refSoftmax(row, kind == okLogSoftmax)
          for k in 0 ..< dimA: want[(o * dimA + k) * inner + j] = r[k]
      checkClose(got, want, 1e-5, "Softmax axis=" & $axis & " shape=" & $shape)

# Extreme values (large/small, +/-1000, all equal, Inf/NaN propagation).
for vals in [@[-1000.0'f32, 0.0, 1000.0], @[1000.0'f32, 1000.0, 1000.0],
             @[-1e-8'f32, 0.0'f32, 1e-8'f32], @[0.0'f32, -200.0'f32, -300.0'f32]]:
  let op = makeSoftmaxOp()
  let outT = evalOp(op, [tensor(@[vals.len], vals)], 1)[0]
  let refP = refSoftmax(vals.mapIt(float64(it)), false)
  checkClose(outT.toFloats(), refP, 1e-5, "Softmax extreme")

let nanT = tensor(@[2, 3], [1.0'f32, NaN.float32, 3.0, 1.0, 2.0, 3.0])
let smNaN = evalOp(makeSoftmaxOp(), [nanT], 1)[0].toFloats()
doAssert smNaN[0].isNaN and smNaN[1].isNaN and smNaN[2].isNaN, "NaN row must propagate NaN"
doAssert abs(smNaN[3] - 0.09003057) < 1e-5, "Non-NaN row must stay clean"

# --- Transpose: identity, 2D, attention perms, arbitrary N-D, non-square ------

let idT = tensor(@[3, 4], randData(12, -1, 1, 5))
let idOut = evalOp(transposeOp([0, 1]), [idT], 1)[0]
doAssert idOut.shape == @[3, 4]
checkClose(idOut.toFloats(), idT.toFloats(), 1e-12, "Identity transpose")

proc refTranspose(shape: openArray[int], perm: openArray[int], vals: seq[float32]): seq[float32] =
  var outShape: seq[int]
  for p in perm: outShape.add shape[p]
  result = newSeq[float32](shapeNumel(shape))
  var inStr: seq[int]
  var s = 1
  for i in countdown(shape.len - 1, 0):
    inStr.add s
    s *= shape[i]
  # reverse inStr
  var revStr = newSeq[int](inStr.len)
  for i in 0 ..< inStr.len: revStr[i] = inStr[inStr.len - 1 - i]
  let inStrides = revStr
  var outStrides = newSeq[int](outShape.len)
  var so = 1
  for i in countdown(outShape.len - 1, 0):
    outStrides[i] = so
    so *= outShape[i]
  for oi in 0 ..< result.len:
    var rem = oi
    var inOff = 0
    for ax in 0 ..< outShape.len:
      let c = rem div outStrides[ax]
      rem = rem mod outStrides[ax]
      inOff += c * inStrides[perm[ax]]
    result[oi] = vals[inOff]

for tc in [
  (shape: @[5, 7], perm: @[1, 0]),
  (shape: @[1, 12, 197, 64], perm: @[0, 2, 1, 3]),
  (shape: @[1, 197, 12, 64], perm: @[0, 2, 1, 3]),
  (shape: @[2, 3, 4, 5], perm: @[3, 1, 0, 2]),
  (shape: @[3, 4, 5, 6, 2], perm: @[4, 2, 0, 3, 1]),
  (shape: @[7, 9, 11], perm: @[2, 1, 0]),
  (shape: @[2, 3, 4], perm: @[1, 0, 2]),  # inner axis not contiguous -> generic path
]:
  let n = shapeNumel(tc.shape)
  var seqVals = newSeq[float32](n)
  for i in 0 ..< n: seqVals[i] = float32(i)
  let t = tensor(tc.shape, seqVals)
  let outT = evalOp(transposeOp(tc.perm), [t], 1)[0]
  var outShape: seq[int]
  for p in tc.perm: outShape.add tc.shape[p]
  doAssert outT.shape == outShape
  checkClose(outT.toFloats(), refTranspose(tc.shape, tc.perm, seqVals).mapIt(float64(it)), 1e-12,
             "Transpose " & $tc.shape & " perm=" & $tc.perm)

# --- GELU and Erf accuracy over wide range + special values -------------------

let gxData = randData(4097, -12, 12, 77)
let gxT = tensor(@[gxData.len], gxData)
let geluOp = newOp(okGelu)
let geluOut = evalOp(geluOp, [gxT], 1)[0].toFloats()
var geluWant: seq[float64]
for v in gxData:
  geluWant.add 0.5 * float64(v) * (1.0 + erf(float64(v) / sqrt(2.0)))
checkClose(geluOut, geluWant, 1e-5, "Exact GELU")

let tanhGeluOp = newOp(okGelu)
tanhGeluOp.mode = "tanh"
let tanhOut = evalOp(tanhGeluOp, [gxT], 1)[0].toFloats()
var tanhWant: seq[float64]
let kGelu = sqrt(2.0 / PI)
for v in gxData:
  let x = float64(v)
  tanhWant.add 0.5 * x * (1.0 + tanh(kGelu * (x + 0.044715 * x * x * x)))
checkClose(tanhOut, tanhWant, 1e-5, "Tanh GELU")

let erfOut = evalOp(newOp(okErf), [gxT], 1)[0].toFloats()
var erfWant: seq[float64]
for v in gxData: erfWant.add erf(float64(v))
checkClose(erfOut, erfWant, 1e-5, "Erf")

# --- LayerNorm: different axes, epsilon, broadcast gamma/beta, f64 ------------

for tc in [(shape: @[3, 5, 16], axis: -1), (shape: @[3, 5, 16], axis: 1), (shape: @[4, 32], axis: -1)]:
  let shape = tc.shape
  let axis = if tc.axis < 0: shape.len + tc.axis else: tc.axis
  let data = randData(shapeNumel(shape), -5, 5, 91 + axis)
  let t = tensor(shape, data)
  let normDims = shape[axis ..< shape.len]
  let D = prodInts(normDims)
  let eps = 1e-5'f32
  let op = newOp(okLayerNorm)
  op.axis = axis
  op.hasAxis = true
  op.epsilon = eps
  let gamma = randData(D, 0.5, 1.5, 100)
  let beta = randData(D, -0.5, 0.5, 101)
  let outT = evalOp(op, [t, tensor(normDims, gamma), tensor(normDims, beta)], 1)[0]
  let got = outT.toFloats()
  let outer = prodInts(shape[0 ..< axis])
  for o in 0 ..< outer:
    let base = o * D
    var mean = 0.0
    for i in 0 ..< D: mean += float64(data[base + i])
    mean /= float64(D)
    var variance = 0.0
    for i in 0 ..< D:
      let d = float64(data[base + i]) - mean
      variance += d * d
    variance /= float64(D)
    let inv = 1.0 / sqrt(variance + float64(eps))
    for i in 0 ..< D:
      let want = (float64(data[base + i]) - mean) * inv * float64(gamma[i]) + float64(beta[i])
      doAssert abs(got[base + i] - want) < 1e-5, "LayerNorm mismatch"

# --- Gemm semantics: alpha/beta, transA/transB, bias broadcasting -------------

proc checkGemm(M, K, N: int, transA, transB: bool, withBias: bool, biasKind: int) =
  let aShape = if transA: @[K, M] else: @[M, K]
  let bShape = if transB: @[N, K] else: @[K, N]
  let a = randData(M * K, -2, 2, 501)
  let b = randData(K * N, -2, 2, 502)
  let op = newOp(okGemm)
  op.alpha = 1.5'f32
  op.beta = 0.75'f32
  op.transA = transA
  op.transB = transB
  var inputs: seq[Tensor] = @[tensor(aShape, a), tensor(bShape, b)]
  var biasVals: seq[float32]
  if withBias:
    if biasKind == 0:
      biasVals = randData(N, -1, 1, 503)
      inputs.add tensor(@[N], biasVals)
    elif biasKind == 1:
      biasVals = randData(M * N, -1, 1, 503)
      inputs.add tensor(@[M, N], biasVals)
    else:
      biasVals = @[2.5'f32]
      inputs.add scalar(2.5'f32)
  let outT = evalOp(op, inputs, 1)[0]
  doAssert outT.shape == @[M, N]
  let got = outT.toFloats()
  for i in 0 ..< M:
    for j in 0 ..< N:
      var acc = 0.0
      for k in 0 ..< K:
        let av = if transA: a[k * M + i] else: a[i * K + k]
        let bv = if transB: b[j * K + k] else: b[k * N + j]
        acc += float64(av) * float64(bv)
      var want = 1.5 * acc
      if withBias:
        let bv = if biasKind == 0: biasVals[j] elif biasKind == 1: biasVals[i * N + j] else: biasVals[0]
        want += 0.75 * float64(bv)
      doAssert abs(got[i * N + j] - want) < 1e-3,
        "Gemm mismatch transA=" & $transA & " transB=" & $transB & " biasKind=" & $biasKind

for ta in [false, true]:
  for tb in [false, true]:
    for bk in 0 ..< 3:
      checkGemm(17, 23, 31, ta, tb, true, bk)
    checkGemm(9, 11, 13, ta, tb, false, 0)


# --- Fused operator kernel semantics + explicit errors ------------------------

block:
  # Fused Gemm epilogue exact GELU (fusedAct = 3) with bias, f32 and f64.
  let M = 19; let K = 23; let N = 31
  for dt in [dtF32, dtF64]:
    let a = randData(M * K, -2, 2, 601)
    let b = randData(K * N, -2, 2, 602)
    let biasV = randData(N, -0.5, 0.5, 603)
    let op = newOp(okGemm)
    op.alpha = 1.0'f32
    op.beta = 1.0'f32
    op.fusedAct = 3'u8
    var aT = tensor(@[M, K], a)
    var bT = tensor(@[K, N], b)
    var biasT = tensor(@[N], biasV)
    if dt == dtF64:
      aT = aT.convertTo(dtF64); bT = bT.convertTo(dtF64); biasT = biasT.convertTo(dtF64)
    let outT = evalOp(op, [aT, bT, biasT], 1)[0]
    let got = outT.toFloats()
    for i in 0 ..< M:
      for j in 0 ..< N:
        var acc = 0.0
        for k in 0 ..< K: acc += float64(a[i * K + k]) * float64(b[k * N + j])
        let v = acc + float64(biasV[j])
        let want = 0.5 * v * (1.0 + erf(v / sqrt(2.0)))
        doAssert abs(got[i * N + j] - want) < 2e-5, "fused Gemm BiasGelu kernel mismatch"

# LayerNorm with fusedAdd (residual input at index 3).
block:
  let shape = @[6, 48]
  let x = randData(6 * 48, -3, 3, 701)
  let r = randData(6 * 48, -3, 3, 702)
  let g = randData(48, 0.5, 1.5, 703)
  let b = randData(48, -0.5, 0.5, 704)
  let op = newOp(okLayerNorm)
  op.axis = -1
  op.hasAxis = true
  op.epsilon = 1e-5'f32
  op.fusedAdd = true
  let outT = evalOp(op, [tensor(shape, x), tensor([48], g), tensor([48], b), tensor(shape, r)], 1)[0]
  let got = outT.toFloats()
  for row in 0 ..< 6:
    let base = row * 48
    var mean = 0.0
    for i in 0 ..< 48: mean += float64(x[base + i]) + float64(r[base + i])
    mean /= 48.0
    var variance = 0.0
    for i in 0 ..< 48:
      let d = (float64(x[base + i]) + float64(r[base + i])) - mean
      variance += d * d
    variance /= 48.0
    let inv = 1.0 / sqrt(variance + 1e-5)
    for i in 0 ..< 48:
      let want = (float64(x[base + i]) + float64(r[base + i]) - mean) * inv * float64(g[i]) + float64(b[i])
      doAssert abs(got[base + i] - want) < 1e-5

# Explicit errors on unsupported fused flags instead of silent fallback.
block:
  var raised = false
  let op = newOp(okGemm)
  op.alpha = 1.0'f32; op.beta = 1.0'f32
  op.fusedAct = 2'u8
  try:
    discard evalOp(op, [tensor([2, 2], [1.0'f32, 0, 0, 1]), ones(dtF32, [2, 2])], 1)
  except TractError:
    raised = true
  doAssert raised, "unsupported Gemm fusedAct must raise TractError"

block:
  var raised = false
  let op = newOp(okLayerNorm)
  op.fusedAdd = true
  try:
    discard evalOp(op, [ones(dtF32, [2, 4]), ones(dtF32, [4])], 1)
  except TractError:
    raised = true
  doAssert raised, "LayerNorm fusedAdd without 4th input must raise TractError"



# SkipLayerNorm with broadcasting operands (A [1, D], B [R, D] -> [R, D]).
block:
  let aData = randData(16, -2, 2, 801)
  let bData = randData(4 * 16, -2, 2, 802)
  let g = ones(dtF32, [16])
  let b = zeros(dtF32, [16])
  let op = newOp(okLayerNorm)
  op.axis = -1
  op.hasAxis = true
  op.epsilon = 1e-5'f32
  op.fusedAdd = true
  let outT = evalOp(op, [tensor([1, 16], aData), g, b, tensor([4, 16], bData)], 1)[0]
  doAssert outT.shape == @[4, 16]
  let got = outT.toFloats()
  for row in 0 ..< 4:
    var mean = 0.0
    for i in 0 ..< 16: mean += float64(aData[i]) + float64(bData[row * 16 + i])
    mean /= 16.0
    var variance = 0.0
    for i in 0 ..< 16:
      let d = (float64(aData[i]) + float64(bData[row * 16 + i])) - mean
      variance += d * d
    variance /= 16.0
    let inv = 1.0 / sqrt(variance + 1e-5)
    for i in 0 ..< 16:
      let want = (float64(aData[i]) + float64(bData[row * 16 + i]) - mean) * inv
      doAssert abs(got[row * 16 + i] - want) < 1e-5, "broadcast SkipLayerNorm kernel mismatch"

echo "kernel tests passed"

# --- IsNaN and BERT NaN-mask cleanup pattern ----------------------------------
block:
  let vals = @[0.0'f32, NaN.float32, Inf, -Inf, -1.0'f32]
  let x = fromSlice([5], vals)
  let op = newOp(okIsNaN)
  let maskOut = evalOp(op, [x], 1)[0]
  doAssert maskOut.dtype == dtBool and maskOut.shape == @[5]
  doAssert toSeq[bool](maskOut) == @[false, true, false, false, false]
  for dt in [dtF64, dtF16, dtBF16]:
    let cvt = x.convertTo(dt)
    let r = evalOp(op, [cvt], 1)[0]
    doAssert r.dtype == dtBool
    doAssert toSeq[bool](r) == @[false, true, false, false, false]

  let cm = newModel()
  let ce = cm.addConst(x, "x")
  let ye = cm.addNode(op, [ce], 1, "isnan")
  cm.addOutput(ye, "y")
  cm.inferModelFacts()
  doAssert cm.outputFact(0).dtype == dtBool
  doAssert toSeq[bool](runModel(intoRunnable(cm).model, newSeq[Tensor]())[0]) ==
    @[false, true, false, false, false]

  # BERT pattern: an all -Inf attention row yields NaN after Softmax; IsNaN + Where zeroes it.
  let scores = fromSlice([2, 3], @[0.0'f32, 1.0, 2.0, -Inf, -Inf, -Inf])
  let sm = evalOp(makeSoftmaxOp(), [scores], 1)[0]
  let mask = evalOp(op, [sm], 1)[0]
  doAssert toSeq[bool](mask) == @[false, false, false, true, true, true]
  let clean = evalOp(newOp(okWhere), [mask, zeros(dtF32, [2, 3]), sm], 1)[0].toFloats()
  for i in 0 ..< 3: doAssert clean[i] > 0.0
  for i in 3 ..< 6: doAssert clean[i] == 0.0

  block:
    var raised = false
    try:
      discard evalOp(op, [fromSlice([2], @[1'i32, 2])], 1)
    except TractError:
      raised = true
    doAssert raised


# --- Scalar and last-axis row broadcast fast paths ----------------------------

proc refBroadcast(kind: OpKind, a, b: Tensor): Tensor =
  var outShape: seq[int]
  let rank = max(a.shape.len, b.shape.len)
  for i in 0 ..< rank:
    let ai = i - (rank - a.shape.len)
    let bi = i - (rank - b.shape.len)
    let da = if ai >= 0: a.shape[ai] else: 1
    let db = if bi >= 0: b.shape[bi] else: 1
    outShape.add max(da, db)
  var n = 1
  for d in outShape: n *= d
  let af = toSeq[float32](a)
  let bf = toSeq[float32](b)
  let astr = stridesFor(a.shape)
  let bstr = stridesFor(b.shape)
  var outv = newSeq[float32](n)
  var coords = newSeq[int](rank)
  for i in 0 ..< n:
    var rem = i
    for ax in countdown(rank - 1, 0):
      coords[ax] = rem mod outShape[ax]
      rem = rem div outShape[ax]
    var ao, bo = 0
    for ax in 0 ..< rank:
      let axa = ax - (rank - a.shape.len)
      let axb = ax - (rank - b.shape.len)
      if axa >= 0:
        ao += (if a.shape[axa] == 1: 0 else: coords[ax] * astr[axa])
      if axb >= 0:
        bo += (if b.shape[axb] == 1: 0 else: coords[ax] * bstr[axb])
    case kind
    of okAdd: outv[i] = af[ao] + bf[bo]
    of okSub: outv[i] = af[ao] - bf[bo]
    of okMul: outv[i] = af[ao] * bf[bo]
    of okDiv: outv[i] = af[ao] / bf[bo]
    else: discard
  fromSlice[float32](outShape, outv)

proc randVec(n, seed: int): seq[float32] =
  result = newSeq[float32](n)
  var s = uint64(seed * 7919 + 101)
  for i in 0 ..< n:
    s = s * 6364136223846793005'u64 + 1442695040888963407'u64
    result[i] = float32(int((s shr 32) mod 1000) + 1) / 250.0'f32

block:
  let savedNt = threadCount()
  let bcastShapes = [
    (@[3, 1, 5], @[1, 4, 5]),
    (@[2, 3, 1], @[2, 3, 37]),
    (@[2, 3, 37], @[2, 3, 1]),
    (@[3, 1, 1], @[1, 4, 37]),
    (@[64, 3000], @[1, 3000]),
    (@[64, 3000], @[64, 1]),
    (@[4, 1, 37, 1], @[1, 5, 1, 7])
  ]
  for nt in [1, 4]:
    setThreadCount(nt)
    var seed = 40
    for (ash, bsh) in bcastShapes:
      let a = fromSlice[float32](ash, randVec(shapeNumel(ash), seed))
      let b = fromSlice[float32](bsh, randVec(shapeNumel(bsh), seed + 1))
      inc seed, 2
      for k in [okAdd, okSub, okMul, okDiv]:
        let op = newOp(k)
        let got = evalOp(op, [a, b], 1)[0]
        let want = refBroadcast(k, a, b)
        doAssert got.shape == want.shape, "broadcast shape mismatch"
        let gf = toSeq[float32](got)
        let wf = toSeq[float32](want)
        for i in 0 ..< wf.len:
          doAssert abs(gf[i] - wf[i]) <= 1e-5 * max(1.0'f32, abs(wf[i])),
            "broadcast kernel mismatch kind=" & $k & " shapeA=" & $ash & " shapeB=" & $bsh
    for k in [okAdd, okSub, okMul, okDiv]:
      let bigA = fromSlice[float32]([2, 100003], randVec(200006, 99))
      let sc = scalar(0.625'f32)
      let wantR = refBroadcast(k, bigA, fromSlice[float32]([1], @[0.625'f32]))
      let gotR = evalOp(newOp(k), [bigA, sc], 1)[0]
      let wantL = refBroadcast(k, fromSlice[float32]([1], @[0.625'f32]), bigA)
      let gotL = evalOp(newOp(k), [sc, bigA], 1)[0]
      let grf = toSeq[float32](gotR)
      let glf = toSeq[float32](gotL)
      let wrf = toSeq[float32](wantR)
      let wlf = toSeq[float32](wantL)
      for i in 0 ..< wrf.len:
        doAssert abs(grf[i] - wrf[i]) <= 1e-5 * max(1.0'f32, abs(wrf[i]))
        doAssert abs(glf[i] - wlf[i]) <= 1e-5 * max(1.0'f32, abs(wlf[i]))
  setThreadCount(savedNt)

block:
  # Direct dst-buffer reuse contract: compatible dst is reused and returned;
  # mismatched shape falls back to a fresh tensor without touching dst wrongly.
  let op = newOp(okAdd)
  let a = full(dtF32, [4, 6], 2.0'f32)
  let b = full(dtF32, [4, 6], 3.0'f32)
  var dst = newTensorRaw(dtF32, [4, 6])
  let out1 = evalOp(op, [a, b], 1, dst)[0]
  doAssert cast[pointer](out1) == cast[pointer](dst)
  doAssert out1.toFloats()[5] == 5.0
  let wrongDst = newTensorRaw(dtF32, [2, 6])
  let out2 = evalOp(op, [a, b], 1, wrongDst)[0]
  doAssert cast[pointer](out2) != cast[pointer](wrongDst)
  doAssert wrongDst.shape == @[2, 6]

block:
  # 2D MaxPool fast path with asymmetric padding, dilation and ceilMode.
  let x = fromSlice[float32]([1, 1, 5, 6], randVec(30, 777))
  var op = newOp(okMaxPool)
  op.kernelShape = @[3, 2]
  op.strides = @[2, 2]
  op.dilations = @[2, 1]
  op.pads = @[1, 2, 1, 0]
  op.ceilMode = true
  let got = evalOp(op, [x], 1)[0]
  let xs = toSeq[float32](x)
  let H = 5
  let W = 6
  let oH = got.shape[2]
  let oW = got.shape[3]
  var want: seq[float64]
  for oy in 0 ..< oH:
    for ox in 0 ..< oW:
      var best = -Inf
      for ky in 0 ..< 3:
        for kx in 0 ..< 2:
          let iy = oy * 2 - 1 + ky * 2
          let ix = ox * 2 - 2 + kx
          if iy >= 0 and iy < H and ix >= 0 and ix < W:
            best = max(best, xs[iy * W + ix])
      want.add best
  checkClose(got.toFloats(), want, 0.0, "MaxPool2D dilated padded")

block:
  # Constant Pad fast path: negative pads (crop), multi-axis pads, non-zero fill.
  var xvals = newSeq[float32](24)
  for i in 0 ..< 24: xvals[i] = float32(i + 1)
  let x = fromSlice[float32]([2, 3, 4], xvals)
  var op = newOp(okPad)
  op.mode = "constant"
  let pv = fromSlice[int64]([6], @[int64(-1), 2, 1, 1, 0, -2])
  let cv = scalar(-3.5'f32)
  let got = evalOp(op, [x, pv, cv], 1)[0]
  doAssert got.shape == @[2, 5, 3]
  var want: seq[float64]
  let pb = [-1, 2, 1]
  for on in 0 ..< 2:
    for oc in 0 ..< 5:
      for ow in 0 ..< 3:
        let sn = on - pb[0]
        let sc = oc - pb[1]
        let sw = ow - pb[2]
        if sn >= 0 and sn < 2 and sc >= 0 and sc < 3 and sw >= 0 and sw < 4:
          want.add float64(xvals[(sn * 3 + sc) * 4 + sw])
        else:
          want.add -3.5
  checkClose(got.toFloats(), want, 0.0, "Pad negative and multi-axis")

block:
  # PRelu fast paths: scalar slope, single-axis channel block slope (serial and
  # parallel sizes), general multi-axis broadcast fallback, and f64.
  let savedNt = threadCount()
  var xvals = newSeq[float32](1 * 8 * 128 * 128)
  for i in 0 ..< xvals.len: xvals[i] = randVec(1, i + 7)[0] - 2.0'f32
  let x4 = fromSlice[float32]([1, 8, 128, 128], xvals)
  for slopeShape in [@[1], @[1, 8, 1, 1], @[1, 1, 128, 1]]:
    var sv = randVec(shapeNumel(slopeShape), 322)
    for i in 0 ..< sv.len: sv[i] = sv[i] - 2.0'f32
    let s = fromSlice[float32](slopeShape, sv)
    let shift = 4 - slopeShape.len
    var want: seq[float64]
    for i in 0 ..< xvals.len:
      var rem = i
      var coords: array[4, int]
      for ax in countdown(3, 0):
        coords[ax] = rem mod [1, 8, 128, 128][ax]
        rem = rem div [1, 8, 128, 128][ax]
      var bOff = 0
      var bStride = 1
      for ax in countdown(slopeShape.len - 1, 0):
        if slopeShape[ax] != 1: bOff += coords[ax + shift] * bStride
        bStride *= slopeShape[ax]
      let x = float64(xvals[i])
      let sl = float64(sv[bOff])
      want.add (if x >= 0: x else: x * sl)
    for nt in [1, 4]:
      setThreadCount(nt)
      let got = evalOp(newOp(okPRelu), [x4, s], 1)[0]
      checkClose(got.toFloats(), want, 1e-6, "PRelu broadcast")
  # Large channel-block case crossing parallel threshold (n >= 262_144).
  var bx = newSeq[float32](262_144)
  for i in 0 ..< bx.len: bx[i] = randVec(1, i + 99)[0] - 2.0'f32
  let bigX = fromSlice[float32]([1, 16, 128, 128], bx)
  var bs = randVec(16, 326)
  for i in 0 ..< bs.len: bs[i] = bs[i] - 2.0'f32
  let bigS = fromSlice[float32]([1, 16, 1, 1], bs)
  setThreadCount(4)
  let bigGot = evalOp(newOp(okPRelu), [bigX, bigS], 1)[0]
  setThreadCount(1)
  let bigRef = evalOp(newOp(okPRelu), [bigX, bigS], 1)[0]
  doAssert bigGot.toFloats() == bigRef.toFloats()
  setThreadCount(savedNt)
  # General multi-axis slope broadcast fallback.
  var gxRaw = randVec(24, 327)
  for i in 0 ..< gxRaw.len: gxRaw[i] = gxRaw[i] - 2.0'f32
  let gx = fromSlice[float32]([2, 3, 4], gxRaw)
  let gs = fromSlice[float32]([3, 1], @[0.25'f32, -0.5'f32, 2.0'f32])
  let gGot = evalOp(newOp(okPRelu), [gx, gs], 1)[0]
  let gxv = gx.toFloats()
  let gsv = gs.toFloats()
  var gWant: seq[float64]
  for n in 0 ..< 2:
    for c in 0 ..< 3:
      for k in 0 ..< 4:
        let x = gxv[(n * 3 + c) * 4 + k]
        let sl = gsv[c]
        gWant.add (if x >= 0: x else: x * sl)
  checkClose(gGot.toFloats(), gWant, 1e-6, "PRelu general broadcast")
  let fx = fromSlice[float64]([2, 3], @[1.0, -2.0, 0.0, -0.5, 3.0, -4.0])
  let fg = evalOp(newOp(okPRelu), [fx, scalar(0.5'f64)], 1)[0]
  checkClose(fg.toFloats(), @[1.0, -1.0, 0.0, -0.25, 3.0, -2.0], 1e-12, "PRelu f64")
