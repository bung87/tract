## CPU kernels for element-wise math, logic, softmax, MatMul and Gemm.
import std/math
import errors, dtype, tensor, op, shapes

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

template withElemType*(dt: DType, body: untyped) =
  ## Instantiates `body` with a concrete `Elem` type matching `dt`.
  case dt
  of dtF32:
    block:
      type Elem {.inject.} = float32
      body
  of dtF64:
    block:
      type Elem {.inject.} = float64
      body
  of dtF16, dtBF16:
    tractError("internal: 16-bit float must be promoted before kernel dispatch")
  of dtI8:
    block:
      type Elem {.inject.} = int8
      body
  of dtI16:
    block:
      type Elem {.inject.} = int16
      body
  of dtI32:
    block:
      type Elem {.inject.} = int32
      body
  of dtI64:
    block:
      type Elem {.inject.} = int64
      body
  of dtU8:
    block:
      type Elem {.inject.} = uint8
      body
  of dtU16:
    block:
      type Elem {.inject.} = uint16
      body
  of dtU32:
    block:
      type Elem {.inject.} = uint32
      body
  of dtU64:
    block:
      type Elem {.inject.} = uint64
      body
  of dtBool:
    block:
      type Elem {.inject.} = bool
      body

template withNumericType*(dt: DType, body: untyped) =
  ## Like `withElemType` but rejects boolean tensors (and avoids instantiating
  ## numeric kernels for `bool`).
  case dt
  of dtBool:
    tractError("operation is not supported on boolean tensors")
  of dtF32:
    block:
      type Elem {.inject.} = float32
      body
  of dtF64:
    block:
      type Elem {.inject.} = float64
      body
  of dtF16, dtBF16:
    tractError("internal: 16-bit float must be promoted before kernel dispatch")
  of dtI8:
    block:
      type Elem {.inject.} = int8
      body
  of dtI16:
    block:
      type Elem {.inject.} = int16
      body
  of dtI32:
    block:
      type Elem {.inject.} = int32
      body
  of dtI64:
    block:
      type Elem {.inject.} = int64
      body
  of dtU8:
    block:
      type Elem {.inject.} = uint8
      body
  of dtU16:
    block:
      type Elem {.inject.} = uint16
      body
  of dtU32:
    block:
      type Elem {.inject.} = uint32
      body
  of dtU64:
    block:
      type Elem {.inject.} = uint64
      body

proc roundHalfEven*(x: float64): float64 =
  if x != x or x == Inf or x == -Inf: return x
  let f = floor(x)
  let diff = x - f
  if diff < 0.5: return f
  if diff > 0.5: return f + 1.0
  let fi = int64(f)
  if (fi and 1'i64) == 0: f else: f + 1.0

proc unaryFloatKernel[T: SomeFloat](kind: OpKind, a, outT: Tensor,
                                    alpha, beta, gamma: float32) =
  let n = a.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  let al = float64(alpha)
  let be = float64(beta)
  let ga = float64(gamma)
  # Fast, vectorizable paths that stay in T precision for the common
  # activations (no per-element float64 promotion or branchy dispatch).
  case kind
  of okRelu:
    for i in 0..<n:
      let v = ap[i]
      dp[i] = (if v < T(0): T(0) else: v)
    return
  of okLeakyRelu:
    let a32 = T(alpha)
    for i in 0..<n:
      let v = ap[i]
      dp[i] = (if v >= T(0): v else: v * a32)
    return
  of okHardSigmoid:
    let a32 = T(alpha)
    let b32 = T(beta)
    for i in 0..<n:
      var z = a32 * ap[i] + b32
      if z < T(0): z = T(0)
      elif z > T(1): z = T(1)
      dp[i] = z
    return
  of okHardSwish:
    for i in 0..<n:
      let v = ap[i]
      var z = v / T(6) + T(0.5)
      if z < T(0): z = T(0)
      elif z > T(1): z = T(1)
      dp[i] = v * z
    return
  else: discard
  for i in 0..<n:
    let x = float64(ap[i])
    var z: float64
    case kind
    of okNeg: z = -x
    of okAbs: z = abs(x)
    of okReciprocal: z = 1.0 / x
    of okSqrt: z = sqrt(x)
    of okExp: z = exp(x)
    of okLog: z = ln(x)
    of okCeil: z = ceil(x)
    of okFloor: z = floor(x)
    of okRound: z = roundHalfEven(x)
    of okSign: z = (if x > 0.0: 1.0 elif x < 0.0: -1.0 else: 0.0)
    of okSin: z = sin(x)
    of okCos: z = cos(x)
    of okTan: z = tan(x)
    of okAsin: z = arcsin(x)
    of okAcos: z = arccos(x)
    of okAtan: z = arctan(x)
    of okSinh: z = sinh(x)
    of okCosh: z = cosh(x)
    of okSigmoid: z = 1.0 / (1.0 + exp(-x))
    of okTanh: z = tanh(x)
    of okRelu: z = (if x < 0.0: 0.0 else: x)
    of okLeakyRelu: z = (if x >= 0.0: x else: x * al)
    of okElu: z = (if x >= 0.0: x else: al * (exp(x) - 1.0))
    of okSelu: z = ga * (if x > 0.0: x else: al * (exp(x) - 1.0))
    of okHardSigmoid: z = clamp(al * x + be, 0.0, 1.0)
    of okHardSwish: z = x * clamp(x / 6.0 + 0.5, 0.0, 1.0)
    of okSoftplus: z = (if x > 30.0: x else: ln(1.0 + exp(x)))
    of okSoftsign: z = x / (1.0 + abs(x))
    of okGelu:
      z = 0.5 * x * (1.0 + erf(x / sqrt(2.0)))
    of okMish:
      let sp = (if x > 30.0: x else: ln(1.0 + exp(x)))
      z = x * tanh(sp)
    of okSilu: z = x / (1.0 + exp(-x))
    of okErf: z = erf(x)
    else:
      tractError("unary float kernel: unsupported op")
    dp[i] = T(z)

# Gelu has two variants (erf and tanh approximation); handled separately to
# keep the main loop above branch-light.
proc unaryGeluKernel[T: SomeFloat](approximate: bool, a, outT: Tensor) =
  let n = a.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  let k = sqrt(2.0 / PI)
  for i in 0..<n:
    let x = float64(ap[i])
    var z: float64
    if approximate:
      z = 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)))
    else:
      z = 0.5 * x * (1.0 + erf(x / sqrt(2.0)))
    dp[i] = T(z)

proc unaryIntKernel[T](kind: OpKind, a, outT: Tensor) =
  let n = a.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  for i in 0..<n:
    let x = ap[i]
    var z: T
    when T is SomeUnsignedInt:
      case kind
      of okAbs: z = x
      of okRelu: z = x
      of okSign: z = (if x > 0: T(1) else: T(0))
      of okNeg: tractError("Neg is not supported on unsigned tensors")
      else: tractError("unary integer kernel: unsupported op")
    else:
      case kind
      of okNeg: z = -x
      of okAbs: z = abs(x)
      of okRelu: z = (if x < T(0): T(0) else: x)
      of okSign: z = (if x > T(0): T(1) elif x < T(0): T(-1) else: T(0))
      else: tractError("unary integer kernel: unsupported op")
    dp[i] = z

proc evalUnary*(op: Op, inputs: openArray[Tensor]): Tensor =
  let a = inputs[0]
  let dt = if op.kind == okNot: dtBool else: a.dtype
  result = newTensorUninit(dt, a.shape)
  if a.numel == 0: return
  if op.kind == okNot:
    let sp = cast[ptr UncheckedArray[byte]](addr a.data[0])
    let dp = cast[ptr UncheckedArray[bool]](addr result.data[0])
    let n = a.numel
    for i in 0..<n: dp[i] = (sp[i] == 0)
    return
  if dt in {dtF16, dtBF16}:
    let af = a.convertTo(dtF32)
    var rf = newTensorUninit(dtF32, a.shape)
    if op.kind == okGelu:
      unaryGeluKernel[float32](op.mode == "tanh", af, rf)
    else:
      unaryFloatKernel[float32](op.kind, af, rf, op.alpha, op.beta, op.gamma)
    result = rf.convertTo(dt)
  elif dt == dtF32:
    if op.kind == okGelu:
      unaryGeluKernel[float32](op.mode == "tanh", a, result)
    else:
      unaryFloatKernel[float32](op.kind, a, result, op.alpha, op.beta, op.gamma)
  elif dt == dtF64:
    if op.kind == okGelu:
      unaryGeluKernel[float64](op.mode == "tanh", a, result)
    else:
      unaryFloatKernel[float64](op.kind, a, result, op.alpha, op.beta, op.gamma)
  elif dt.isInt:
    if op.kind notin {okNeg, okAbs, okRelu, okSign}:
      tractError(opName(op) & ": unsupported dtype " & $dt)
    withNumericType(dt):
      unaryIntKernel[Elem](op.kind, a, result)
  else:
    tractError(opName(op) & ": unsupported dtype " & $dt)

proc evalClip*(op: Op, inputs: openArray[Tensor]): Tensor =
  let a = inputs[0]
  let dt = a.dtype
  let n = a.numel
  let hasMin = inputs.len > 1 and not inputs[1].isNil
  let hasMax = inputs.len > 2 and not inputs[2].isNil
  var lo = -Inf
  var hi = Inf
  if hasMin:
    check(inputs[1].numel == 1, "Clip: min must be a scalar")
    lo = inputs[1].toFloats()[0]
  if hasMax:
    check(inputs[2].numel == 1, "Clip: max must be a scalar")
    hi = inputs[2].toFloats()[0]
  result = newTensorUninit(dt, a.shape)
  if n == 0: return
  if dt in {dtF16, dtBF16}:
    let af = a.convertTo(dtF32)
    var rf = newTensorUninit(dtF32, a.shape)
    let sp = cast[ptr UncheckedArray[float32]](addr af.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr rf.data[0])
    for i in 0..<n:
      var x = float64(sp[i])
      if x < lo: x = lo
      if x > hi: x = hi
      dp[i] = float32(x)
    result = rf.convertTo(dt)
    return
  if dt == dtF32:
    let sp = cast[ptr UncheckedArray[float32]](addr a.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr result.data[0])
    let lo32 = float32(lo)
    let hi32 = float32(hi)
    for i in 0..<n:
      var x = sp[i]
      if x < lo32: x = lo32
      if x > hi32: x = hi32
      dp[i] = x
  elif dt == dtF64:
    let sp = cast[ptr UncheckedArray[float64]](addr a.data[0])
    let dp = cast[ptr UncheckedArray[float64]](addr result.data[0])
    for i in 0..<n:
      var x = sp[i]
      if x < lo: x = lo
      if x > hi: x = hi
      dp[i] = x
  else:
    withNumericType(dt):
      let sp = cast[ptr UncheckedArray[Elem]](addr a.data[0])
      let dp = cast[ptr UncheckedArray[Elem]](addr result.data[0])
      for i in 0..<n:
        var x = float64(sp[i])
        if x < lo: x = lo
        if x > hi: x = hi
        dp[i] = Elem(x)

# ---------------------------------------------------------------------------
# Binary arithmetic
# ---------------------------------------------------------------------------

proc arithVal[T](kind: OpKind, x, y: T, fmodAttr: bool): T {.inline.} =
  when T is bool:
    case kind
    of okAnd: x and y
    of okOr: x or y
    of okXor: x xor y
    else: tractError("unsupported boolean binary op")
  elif T is SomeFloat:
    case kind
    of okAdd: x + y
    of okSub: x - y
    of okMul: x * y
    of okDiv: x / y
    of okPow: T(pow(float64(x), float64(y)))
    of okMax: (if x != x: x elif y != y: y elif x > y: x else: y)
    of okMin: (if x != x: x elif y != y: y elif x < y: x else: y)
    of okMod:
      let fx = float64(x)
      let fy = float64(y)
      T(fx - trunc(fx / fy) * fy)
    of okPRelu: (if x >= T(0): x else: x * y)
    else: x
  else:
    case kind
    of okAdd: x + y
    of okSub: x - y
    of okMul: x * y
    of okDiv: x div y
    of okPow: T(pow(float64(x), float64(y)))
    of okMax: (if x > y: x else: y)
    of okMin: (if x < y: x else: y)
    of okMod:
      when T is SomeUnsignedInt:
        x mod y
      else:
        (if fmodAttr: x mod y else: T(floorMod(x, y)))
    of okPRelu: (if x >= T(0): x else: x * T(float64(y)))
    else: x

proc cmpVal[T](kind: OpKind, x, y: T): bool {.inline.} =
  when T is bool:
    case kind
    of okAnd: x and y
    of okOr: x or y
    of okXor: x xor y
    of okEqual: x == y
    else: false
  else:
    case kind
    of okEqual: x == y
    of okGreater: x > y
    of okGreaterOrEqual: x >= y
    of okLess: x < y
    of okLessOrEqual: x <= y
    else: false

proc binaryArithKernel[T](kind: OpKind, a, b, outT: Tensor, fmodAttr: bool) =
  let n = outT.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let bp = cast[ptr UncheckedArray[T]](addr b.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  let outShape = outT.shape
  if a.shape == outShape and b.shape == outShape:
    for i in 0..<n:
      dp[i] = arithVal(kind, ap[i], bp[i], fmodAttr)
    return
  let aStr = broadcastStrides(a.shape, outShape)
  let bStr = broadcastStrides(b.shape, outShape)
  let rank = outShape.len
  var idx = newSeq[int](rank)
  var aOff = 0
  var bOff = 0
  for i in 0..<n:
    dp[i] = arithVal(kind, ap[aOff], bp[bOff], fmodAttr)
    for ax in countdown(rank - 1, 0):
      inc idx[ax]
      aOff += aStr[ax]
      bOff += bStr[ax]
      if idx[ax] < outShape[ax]: break
      let over = idx[ax]
      idx[ax] = 0
      aOff -= over * aStr[ax]
      bOff -= over * bStr[ax]

proc binaryCmpKernel[T](kind: OpKind, a, b, outT: Tensor) =
  let n = outT.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let bp = cast[ptr UncheckedArray[T]](addr b.data[0])
  let dp = cast[ptr UncheckedArray[bool]](addr outT.data[0])
  let outShape = outT.shape
  if a.shape == outShape and b.shape == outShape:
    for i in 0..<n:
      dp[i] = cmpVal(kind, ap[i], bp[i])
    return
  let aStr = broadcastStrides(a.shape, outShape)
  let bStr = broadcastStrides(b.shape, outShape)
  let rank = outShape.len
  var idx = newSeq[int](rank)
  var aOff = 0
  var bOff = 0
  for i in 0..<n:
    dp[i] = cmpVal(kind, ap[aOff], bp[bOff])
    for ax in countdown(rank - 1, 0):
      inc idx[ax]
      aOff += aStr[ax]
      bOff += bStr[ax]
      if idx[ax] < outShape[ax]: break
      let over = idx[ax]
      idx[ax] = 0
      aOff -= over * aStr[ax]
      bOff -= over * bStr[ax]

proc evalBinary*(op: Op, inputs: openArray[Tensor]): Tensor =
  let kind = op.kind
  let isLogic = kind in {okAnd, okOr, okXor}
  let isCmp = kind in {okEqual, okGreater, okGreaterOrEqual, okLess, okLessOrEqual}
  let a0 = inputs[0]
  let b0 = inputs[1]
  var dt = if isLogic: dtBool else: promoteDTypes(a0.dtype, b0.dtype)
  var a = if a0.dtype == dt: a0 else: a0.convertTo(dt)
  var b = if b0.dtype == dt: b0 else: b0.convertTo(dt)
  let outShape = broadcastShapes(a.shape, b.shape)
  if dt in {dtF16, dtBF16}:
    a = a.convertTo(dtF32)
    b = b.convertTo(dtF32)
    dt = dtF32
    # 16-bit floats promote to f32 for compute, convert back below
    var outF = newTensorUninit(dtF32, outShape)
    withElemType(dt):
      binaryArithKernel[Elem](kind, a, b, outF, op.fmod)
    return outF.convertTo(a0.dtype)
  if isCmp or isLogic:
    result = newTensorUninit(dtBool, outShape)
    withElemType(dt):
      binaryCmpKernel[Elem](kind, a, b, result)
  else:
    result = newTensorUninit(dt, outShape)
    withElemType(dt):
      binaryArithKernel[Elem](kind, a, b, result, op.fmod)

proc newTensorFromScalar(dt: DType, v: float64): Tensor =
  result = newTensorUninit(dt, [1])
  var raw = fromF64(dt, v)
  copyMem(addr result.data[0], addr raw, dtypeSize(dt))

proc evalVariadic*(op: Op, inputs: openArray[Tensor]): Tensor =
  check(inputs.len >= 1, opName(op) & ": needs at least one input")
  result = inputs[0]
  for i in 1..<inputs.len:
    result = evalBinary(newOp(okAdd), [result, inputs[i]])
  if op.kind == okMean:
    let n = inputs.len
    let inv = newTensorFromScalar(result.dtype, 1.0 / float64(n))
    result = evalBinary(newOp(okMul), [result, inv])

proc evalWhere*(op: Op, inputs: openArray[Tensor]): Tensor =
  let cond = inputs[0]
  let x0 = inputs[1]
  let y0 = inputs[2]
  var dt = promoteDTypes(x0.dtype, y0.dtype)
  var x = if x0.dtype == dt: x0 else: x0.convertTo(dt)
  var y = if y0.dtype == dt: y0 else: y0.convertTo(dt)
  let backDt = dt
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    y = y.convertTo(dtF32)
    dt = dtF32
  let oShape = broadcastShapes(broadcastShapes(cond.shape, x.shape), y.shape)
  # cond is bool (one byte per element)
  var condBytes = cond
  if cond.dtype != dtBool: condBytes = cond.convertTo(dtBool)
  var outp = newTensorUninit(dt, oShape)
  let n = outp.numel
  if n > 0:
    let cStr = broadcastStrides(condBytes.shape, oShape)
    let xStr = broadcastStrides(x.shape, oShape)
    let yStr = broadcastStrides(y.shape, oShape)
    let rank = oShape.len
    var idx = newSeq[int](rank)
    var cOff = 0
    var xOff = 0
    var yOff = 0
    let cp = cast[ptr UncheckedArray[byte]](addr condBytes.data[0])
    withElemType(dt):
      let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
      let yp = cast[ptr UncheckedArray[Elem]](addr y.data[0])
      let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
      for i in 0..<n:
        op64[i] = (if cp[cOff] != 0: xp[xOff] else: yp[yOff])
        for ax in countdown(rank - 1, 0):
          inc idx[ax]
          cOff += cStr[ax]
          xOff += xStr[ax]
          yOff += yStr[ax]
          if idx[ax] < oShape[ax]: break
          let over = idx[ax]
          idx[ax] = 0
          cOff -= over * cStr[ax]
          xOff -= over * xStr[ax]
          yOff -= over * yStr[ax]
  if backDt != dt:
    outp = outp.convertTo(backDt)
  outp

# ---------------------------------------------------------------------------
# Softmax / LogSoftmax
# ---------------------------------------------------------------------------

proc softmaxKernel[T: SomeFloat](op: Op, a, outT: Tensor) =
  let n = a.numel
  if n == 0: return
  let shape = a.shape
  let rank = shape.len
  var outer, axisDim, inner: int
  if op.legacySoftmax:
    if rank == 0:
      outer = 1; axisDim = 1; inner = 1
    else:
      let axis = normalizeAxis(if op.hasAxis: op.axis else: 1, rank)
      outer = prodInts(shape[0 ..< axis])
      axisDim = prodInts(shape[axis ..< rank])
      inner = 1
  else:
    let axis = normalizeAxis(if op.hasAxis: op.axis else: -1, rank)
    outer = prodInts(shape[0 ..< axis])
    axisDim = shape[axis]
    inner = prodInts(shape[axis + 1 ..< rank])
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  let isLog = op.kind == okLogSoftmax
  for o in 0..<outer:
    for j in 0..<inner:
      let base = o * axisDim * inner + j
      var mx = -Inf
      for k in 0..<axisDim:
        let v = float64(ap[base + k * inner])
        if v > mx or v != v: mx = v
      var sum = 0.0
      for k in 0..<axisDim:
        sum += exp(float64(ap[base + k * inner]) - mx)
      if isLog:
        let lsum = ln(sum)
        for k in 0..<axisDim:
          dp[base + k * inner] = T(float64(ap[base + k * inner]) - mx - lsum)
      else:
        for k in 0..<axisDim:
          dp[base + k * inner] = T(exp(float64(ap[base + k * inner]) - mx) / sum)

proc evalSoftmax*(op: Op, inputs: openArray[Tensor]): Tensor =
  let a = inputs[0]
  if a.dtype in {dtF16, dtBF16}:
    var af = a.convertTo(dtF32)
    var rf = newTensorUninit(dtF32, a.shape)
    softmaxKernel[float32](op, af, rf)
    return rf.convertTo(a.dtype)
  result = newTensorUninit(a.dtype, a.shape)
  if a.dtype == dtF32:
    softmaxKernel[float32](op, a, result)
  elif a.dtype == dtF64:
    softmaxKernel[float64](op, a, result)
  else:
    tractError(opName(op) & ": unsupported dtype " & $a.dtype)

# ---------------------------------------------------------------------------
# MatMul / Gemm
# ---------------------------------------------------------------------------

proc matMul2DKernel[T](A, B, C: ptr UncheckedArray[T],
                       aBase, bBase, cBase, M, N, K: int) =
  for m in 0..<M:
    let cRow = cBase + m * N
    for k in 0..<K:
      let av = A[aBase + m * K + k]
      let bRow = bBase + k * N
      for n in 0..<N:
        C[cRow + n] += av * B[bRow + n]

proc matMulAll[T](a, b, outp: Tensor, M, N, K: int, aWasVec, bWasVec: bool) =
  let aDims = a.shape
  let bDims = b.shape
  var aBatchShape: seq[int]
  var bBatchShape: seq[int]
  if aWasVec:
    aBatchShape = aDims[0 ..< aDims.len - 1]
  else:
    aBatchShape = aDims[0 ..< aDims.len - 2]
  if bWasVec:
    bBatchShape = bDims[0 ..< bDims.len - 1]
  else:
    bBatchShape = bDims[0 ..< bDims.len - 2]
  let outBatch = broadcastShapes(aBatchShape, bBatchShape)
  let batchCount = max(1, prodInts(outBatch))
  let aStr = broadcastStrides(aBatchShape, outBatch)
  let bStr = broadcastStrides(bBatchShape, outBatch)
  let aSize = M * K
  let bSize = K * N
  let oSize = M * N
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let bp = cast[ptr UncheckedArray[T]](addr b.data[0])
  let op64 = cast[ptr UncheckedArray[T]](addr outp.data[0])
  let rank = outBatch.len
  var idx = newSeq[int](rank)
  var aBatchOff = 0
  var bBatchOff = 0
  for bi in 0..<batchCount:
    matMul2DKernel[T](ap, bp, op64, aBatchOff * aSize, bBatchOff * bSize, bi * oSize, M, N, K)
    for ax in countdown(rank - 1, 0):
      inc idx[ax]
      aBatchOff += aStr[ax]
      bBatchOff += bStr[ax]
      if idx[ax] < outBatch[ax]: break
      let over = idx[ax]
      idx[ax] = 0
      aBatchOff -= over * aStr[ax]
      bBatchOff -= over * bStr[ax]

proc evalMatMul*(op: Op, inputs: openArray[Tensor]): Tensor =
  let a0 = inputs[0]
  let b0 = inputs[1]
  var dt = promoteDTypes(a0.dtype, b0.dtype)
  var a = if a0.dtype == dt: a0 else: a0.convertTo(dt)
  var b = if b0.dtype == dt: b0 else: b0.convertTo(dt)
  let outDt = dt
  if dt in {dtF16, dtBF16}:
    a = a.convertTo(dtF32)
    b = b.convertTo(dtF32)
    dt = dtF32
  if dt notin {dtF32, dtF64, dtI32, dtI64, dtI16, dtI8, dtU8, dtU16, dtU32, dtU64}:
    tractError("MatMul: unsupported dtype " & $outDt)
  var aDims = a.shape
  var bDims = b.shape
  let aWasVec = aDims.len == 1
  let bWasVec = bDims.len == 1
  if aWasVec: aDims = @[1] & aDims
  if bWasVec: bDims = bDims & @[1]
  let M = aDims[^2]
  let K = aDims[^1]
  let Kb = bDims[^2]
  let N = bDims[^1]
  check(K == Kb, "MatMul: contracting dimensions mismatch: " & $K & " vs " & $Kb)
  let batch = broadcastShapes(aDims[0 ..< aDims.len - 2], bDims[0 ..< bDims.len - 2])
  var outDims = batch
  if not aWasVec: outDims.add M
  if not bWasVec: outDims.add N
  var outp = newTensorUninit(dt, outDims)
  # reshape inputs to contiguous 2D-friendly layout (already contiguous)
  withNumericType(dt):
    matMulAll[Elem](a, b, outp, M, N, K, aWasVec, bWasVec)
  if outDt != dt:
    outp = outp.convertTo(outDt)
  outp

proc evalGemm*(op: Op, inputs: openArray[Tensor]): Tensor =
  let a0 = inputs[0]
  let b0 = inputs[1]
  var hasC = inputs.len > 2 and not inputs[2].isNil
  var dt = promoteDTypes(a0.dtype, b0.dtype)
  if hasC: dt = promoteDTypes(dt, inputs[2].dtype)
  let outDt = dt
  var a = if a0.dtype == dt: a0 else: a0.convertTo(dt)
  var b = if b0.dtype == dt: b0 else: b0.convertTo(dt)
  var c: Tensor = nil
  if hasC: c = if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt)
  if dt in {dtF16, dtBF16}:
    a = a.convertTo(dtF32)
    b = b.convertTo(dtF32)
    if hasC: c = c.convertTo(dtF32)
    dt = dtF32
  let M = if op.transA: a.shape[1] else: a.shape[0]
  let K = if op.transA: a.shape[0] else: a.shape[1]
  let Kb = if op.transB: b.shape[1] else: b.shape[0]
  let N = if op.transB: b.shape[0] else: b.shape[1]
  check(K == Kb, "Gemm: contracting dimensions mismatch: " & $K & " vs " & $Kb)
  var outp = newTensorUninit(dt, [M, N])
  var cStr: seq[int]
  if hasC: cStr = broadcastStrides(c.shape, [M, N])
  let alpha = float64(op.alpha)
  let beta = float64(op.beta)
  withNumericType(dt):
    let ap = cast[ptr UncheckedArray[Elem]](addr a.data[0])
    let bp = cast[ptr UncheckedArray[Elem]](addr b.data[0])
    let dp = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let cp = if hasC: cast[ptr UncheckedArray[Elem]](addr c.data[0]) else: nil
    for i in 0..<M:
      for j in 0..<N:
        when Elem is SomeFloat:
          var acc = 0.0
          for k in 0..<K:
            let av = if op.transA: ap[k * M + i] else: ap[i * K + k]
            let bv = if op.transB: bp[j * K + k] else: bp[k * N + j]
            acc += float64(av) * float64(bv)
          var z = alpha * acc
          if hasC:
            let co = i * cStr[0] + j * cStr[1]
            z += beta * float64(cp[co])
          dp[i * N + j] = Elem(z)
        else:
          var acc = Elem(0)
          for k in 0..<K:
            let av = if op.transA: ap[k * M + i] else: ap[i * K + k]
            let bv = if op.transB: bp[j * K + k] else: bp[k * N + j]
            acc += av * bv
          var z = Elem(alpha * float64(acc))
          if hasC:
            let co = i * cStr[0] + j * cStr[1]
            z += Elem(beta * float64(cp[co]))
          dp[i * N + j] = z
  if outDt != dt:
    outp = outp.convertTo(outDt)
  outp


proc nextPrngU64(s: var uint64): uint64 =
  var x = s
  x = x xor (x shr 12)
  x = x xor (x shl 25)
  x = x xor (x shr 27)
  s = x
  result = x * 2685821657736338717'u64

proc nextUnitFloat(s: var uint64): float64 =
  result = float64(nextPrngU64(s) shr 11) * (1.0 / 9007199254740992.0)

proc evalRandomNormalLike*(op: Op, inputs: openArray[Tensor]): Tensor =
  ## RandomNormalLike with Box-Muller sampling from a local deterministic PRNG
  ## so evaluation needs no shared global RNG state.
  let shape = inputs[0].shape
  let dt = if op.toDType != dtF32: op.toDType else: dtF32
  var tmp = newTensorUninit(dtF32, shape)
  var state = uint64(op.seed)
  if state == 0: state = 0x9E3779B97F4A7C15'u64
  let mean = float64(op.alpha)
  let scale = float64(op.beta)
  let p = cast[ptr UncheckedArray[float32]](addr tmp.data[0])
  for i in 0 ..< tmp.numel:
    let u1 = max(nextUnitFloat(state), 1e-12)
    let u2 = nextUnitFloat(state)
    let z = sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)
    p[i] = float32(mean + scale * z)
  result = if dt != dtF32: tmp.convertTo(dt) else: tmp

proc evalRandomUniformLike*(op: Op, inputs: openArray[Tensor]): Tensor =
  let shape = inputs[0].shape
  let dt = if op.toDType != dtF32: op.toDType else: dtF32
  var tmp = newTensorUninit(dtF32, shape)
  var state = uint64(op.seed)
  if state == 0: state = 0x517CC1B727220A95'u64
  let low = float64(op.alpha)
  let high = float64(op.beta)
  let p = cast[ptr UncheckedArray[float32]](addr tmp.data[0])
  for i in 0 ..< tmp.numel:
    p[i] = float32(low + (high - low) * nextUnitFloat(state))
  result = if dt != dtF32: tmp.convertTo(dt) else: tmp

{.pop.}