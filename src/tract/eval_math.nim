## CPU kernels for element-wise math, logic, softmax, MatMul and Gemm.
import std/math
import errors, dtype, tensor, op, shapes, parallel
when defined(macosx) and not defined(tractNoAmx):
  import amx
when defined(posix):
  import sysblas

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

const
  ErfChebLen = 21
  ErfChebDomain = 4.5'f32
  ErfChebScale = (2.0'f32 / 4.5'f32)

const ErfChebCoeffs: array[ErfChebLen, float32] = [
  0.7861347198486328'f32, 0.3786073923110962'f32, -0.2588297724723816'f32,
  0.12884533405303955'f32, -0.03756725415587425'f32, -0.0031053924467414618'f32,
  0.00995572004467249'f32, -0.005005691200494766'f32, 0.0006640618667006493'f32,
  0.0006156421732157469'f32, -0.00039760032086633146'f32, 6.437626871047541e-05'f32,
  3.824239320238121e-05'f32, -2.404298538749572e-05'f32, 2.8778717933164444e-06'f32,
  2.3703512397332815e-06'f32, -1.120924025599379e-06'f32, 3.3831586421229076e-08'f32,
  1.2564960627514665e-07'f32, -3.7643172134949054e-08'f32, -4.299071765245799e-09'f32
]

proc erfF32Fast(x: float32): float32 {.inline.} =
  ## Chebyshev interpolation of erf on [0, 4.5] (domain-scaled to [-1, 1]) in
  ## Clenshaw form: max abs error < 3e-7 over R, pure float32 FMAs and blends
  ## so LLVM vectorizes without fast-math or external SIMD dependencies.
  if x != x: return x
  let ax = abs(x)
  let t = (if ax < ErfChebDomain: ax else: ErfChebDomain) * ErfChebScale - 1.0'f32
  var b1 = 0.0'f32
  var b2 = 0.0'f32
  for k in countdown(ErfChebLen - 1, 1):
    let b0 = (2.0'f32 * t * b1 - b2) + ErfChebCoeffs[k]
    b2 = b1
    b1 = b0
  let res = (t * b1 - b2) + ErfChebCoeffs[0]
  let sat = if x > 0.0'f32: 1.0'f32 else: -1.0'f32
  result = (if ax > ErfChebDomain: sat else: copysign(res, x))

proc expF32Fast(x: float32): float32 {.inline.} =
  ## Degree-6 polynomial exp on [-87.33654, 88.72283] with range reduction to
  ## [-ln(2)/2, ln(2)/2] and exponent construction via IEEE bit shift.
  ## Max relative error ~1.1e-7 on [-87, 0]; pure float32 vectorizable ops.
  var xc = x
  if xc < -87.33654'f32: xc = -87.33654'f32
  if xc > 88.72283'f32: xc = 88.72283'f32
  let fx = floor(xc * 1.44269504088896341'f32 + 0.5'f32)
  let r = (xc - fx * 0.693359375'f32) - fx * -2.12194440e-4'f32
  var y = 0.0013944600941613317'f32
  y = y * r + 0.008371911942958832'f32
  y = y * r + 0.04166628047823906'f32
  y = y * r + 0.16666455566883087'f32
  y = y * r + 0.5'f32
  y = y * r + 1.0'f32
  y = y * r + 1.0'f32
  let bits = (int32(fx) + 127) shl 23
  y * cast[float32](bits)

proc unaryFloatRange[T: SomeFloat](kind: OpKind,
                                  ap, dp: ptr UncheckedArray[T],
                                  i0, i1: int,
                                  alpha, beta, gamma: float32) =
  if i0 >= i1: return
  let al = float64(alpha)
  let be = float64(beta)
  let ga = float64(gamma)
  # Fast, vectorizable paths that stay in T precision for the common
  # activations (no per-element float64 promotion or branchy dispatch).
  case kind
  of okRelu:
    for i in i0..<i1:
      let v = ap[i]
      dp[i] = (if v < T(0): T(0) else: v)
    return
  of okLeakyRelu:
    let a32 = T(alpha)
    for i in i0..<i1:
      let v = ap[i]
      dp[i] = (if v >= T(0): v else: v * a32)
    return
  of okHardSigmoid:
    let a32 = T(alpha)
    let b32 = T(beta)
    for i in i0..<i1:
      var z = a32 * ap[i] + b32
      if z < T(0): z = T(0)
      elif z > T(1): z = T(1)
      dp[i] = z
    return
  of okHardSwish:
    for i in i0..<i1:
      let v = ap[i]
      var z = v / T(6) + T(0.5)
      if z < T(0): z = T(0)
      elif z > T(1): z = T(1)
      dp[i] = v * z
    return
  else: discard
  when T is float32:
    if kind == okErf:
      for i in i0..<i1:
        dp[i] = erfF32Fast(ap[i])
      return
  for i in i0..<i1:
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

type
  UnaryChunkJob[T] = object
    ap, dp: ptr UncheckedArray[T]
    n: int
    kind: OpKind
    alpha, beta, gamma: float32

proc unaryChunkProc[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr UnaryChunkJob[T]](arg)
  let i0 = (chunk * j.n) div nChunks
  let i1 = ((chunk + 1) * j.n) div nChunks
  unaryFloatRange(j.kind, j.ap, j.dp, i0, i1, j.alpha, j.beta, j.gamma)

proc unaryFloatKernel[T: SomeFloat](kind: OpKind, a, outT: Tensor,
                                    alpha, beta, gamma: float32) =
  let n = a.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  if n >= 262_144 and threadCount() > 1:
    let nChunks = min(n div 65536 + 1, threadCount() * 4)
    var job = UnaryChunkJob[T](ap: ap, dp: dp, n: n, kind: kind,
                              alpha: alpha, beta: beta, gamma: gamma)
    if nChunks > 1:
      parallelFor(nChunks, unaryChunkProc[T], addr job)
    else:
      unaryFloatRange(kind, ap, dp, 0, n, alpha, beta, gamma)
    return
  unaryFloatRange(kind, ap, dp, 0, n, alpha, beta, gamma)

# Gelu has two variants (erf and tanh approximation); handled separately to
# keep the main loop above branch-light.
proc geluExactF32Val(x: float32): float32 {.inline.} =
  0.5'f32 * x * (1.0'f32 + erfF32Fast(x * (1.0'f32 / sqrt(2.0'f32))))

proc geluRange[T: SomeFloat](approximate: bool,
                             ap, dp: ptr UncheckedArray[T], i0, i1: int) =
  let k = sqrt(2.0 / PI)
  if approximate:
    for i in i0..<i1:
      let x = float64(ap[i])
      let z = 0.5 * x * (1.0 + tanh(k * (x + 0.044715 * x * x * x)))
      dp[i] = T(z)
  else:
    when T is float32:
      for i in i0..<i1:
        dp[i] = geluExactF32Val(ap[i])
    else:
      let invSqrt2 = sqrt(0.5)
      for i in i0..<i1:
        let x = ap[i]
        dp[i] = T(0.5 * float64(x) * (1.0 + erf(float64(x) * invSqrt2)))

type GeluJob[T] = object
  ap, dp: ptr UncheckedArray[T]
  n: int
  approximate: bool

proc geluChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr GeluJob[T]](arg)
  let i0 = (chunk * j.n) div nChunks
  let i1 = ((chunk + 1) * j.n) div nChunks
  geluRange[T](j.approximate, j.ap, j.dp, i0, i1)

# Gelu has two variants (erf and tanh approximation); handled separately to
# keep the main loop above branch-light.
proc unaryGeluKernel[T: SomeFloat](approximate: bool, a, outT: Tensor) =
  let n = a.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  if n >= 262_144 and threadCount() > 1:
    var job = GeluJob[T](ap: ap, dp: dp, n: n, approximate: approximate)
    let nChunks = min(n div 65536 + 1, threadCount() * 4)
    if nChunks > 1:
      parallelFor(nChunks, geluChunk[T], addr job)
      return
  geluRange[T](approximate, ap, dp, 0, n)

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

type
  ArithChunkJob[T] = object
    ap, bp, dp: ptr UncheckedArray[T]
    n: int
    kind: OpKind
    fmodAttr: bool
    powMode: int  # -1: general binary; 0: x^2; 1: sqrt(x); 2: 1/x; 3: pow(x, expVal)
    expVal: float64

proc arithChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr ArithChunkJob[T]](arg)
  let i0 = (chunk * j.n) div nChunks
  let i1 = ((chunk + 1) * j.n) div nChunks
  let ap = j.ap
  let bp = j.bp
  let dp = j.dp
  when T is SomeFloat:
    if j.powMode >= 0:
      case j.powMode
      of 0:
        for i in i0..<i1: dp[i] = ap[i] * ap[i]
      of 1:
        for i in i0..<i1: dp[i] = T(sqrt(float64(ap[i])))
      of 2:
        for i in i0..<i1: dp[i] = T(1.0 / float64(ap[i]))
      else:
        let e = j.expVal
        for i in i0..<i1: dp[i] = T(pow(float64(ap[i]), e))
      return
  when T is SomeNumber:
    case j.kind
    of okAdd:
      for i in i0..<i1: dp[i] = ap[i] + bp[i]
      return
    of okSub:
      for i in i0..<i1: dp[i] = ap[i] - bp[i]
      return
    of okMul:
      for i in i0..<i1: dp[i] = ap[i] * bp[i]
      return
    else:
      discard
    when T is SomeFloat:
      if j.kind == okDiv:
        for i in i0..<i1: dp[i] = ap[i] / bp[i]
        return
  for i in i0..<i1:
    dp[i] = arithVal(j.kind, ap[i], bp[i], j.fmodAttr)

proc runArithParallel[T](ap, bp, dp: ptr UncheckedArray[T], n: int,
                         kind: OpKind, fmodAttr: bool, powMode: int,
                         expVal: float64 = 0.0) =
  var job = ArithChunkJob[T](ap: ap, bp: bp, dp: dp, n: n, kind: kind,
                             fmodAttr: fmodAttr, powMode: powMode, expVal: expVal)
  if n >= 262_144 and threadCount() > 1:
    let nChunks = min(n div 65536 + 1, threadCount() * 4)
    if nChunks > 1:
      parallelFor(nChunks, arithChunk[T], addr job)
      return
  arithChunk[T](addr job, 0, 1)

type
  BcastArithJob[T] = object
    ap, bp, dp: ptr UncheckedArray[T]
    outShape, aStr, bStr: ptr UncheckedArray[int]
    n, rank: int
    kind: OpKind
    fmodAttr: bool

proc bcastArithChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr BcastArithJob[T]](arg)
  let i0 = (chunk * j.n) div nChunks
  let i1 = ((chunk + 1) * j.n) div nChunks
  var idx: array[32, int]
  var aOff = 0
  var bOff = 0
  if j.rank <= 32:
    var rem = i0
    for ax in countdown(j.rank - 1, 0):
      idx[ax] = rem mod j.outShape[ax]
      rem = rem div j.outShape[ax]
    for ax in 0 ..< j.rank:
      aOff += idx[ax] * j.aStr[ax]
      bOff += idx[ax] * j.bStr[ax]
  let kind = j.kind
  let fmodAttr = j.fmodAttr
  for i in i0 ..< i1:
    j.dp[i] = arithVal(kind, j.ap[aOff], j.bp[bOff], fmodAttr)
    for ax in countdown(j.rank - 1, 0):
      inc idx[ax]
      aOff += j.aStr[ax]
      bOff += j.bStr[ax]
      if idx[ax] < j.outShape[ax]: break
      let over = idx[ax]
      idx[ax] = 0
      aOff -= over * j.aStr[ax]
      bOff -= over * j.bStr[ax]

proc binaryArithKernel[T](kind: OpKind, a, b, outT: Tensor, fmodAttr: bool) =
  let n = outT.numel
  if n == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let bp = cast[ptr UncheckedArray[T]](addr b.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  let outShape = outT.shape
  when T is SomeFloat:
    if kind == okPow and b.numel == 1 and a.shape == outShape:
      let e = float64(bp[0])
      if e == 2.0:
        runArithParallel(ap, bp, dp, n, kind, fmodAttr, 0)
        return
      elif e == 0.5:
        runArithParallel(ap, bp, dp, n, kind, fmodAttr, 1)
        return
      elif e == -1.0:
        runArithParallel(ap, bp, dp, n, kind, fmodAttr, 2)
        return
      elif e == 1.0:
        copyMem(dp, ap, n * sizeof(T))
        return
  if a.shape == outShape and b.shape == outShape:
    runArithParallel(ap, bp, dp, n, kind, fmodAttr, -1)
    return
  let aStr = broadcastStrides(a.shape, outShape)
  let bStr = broadcastStrides(b.shape, outShape)
  let rank = outShape.len
  if n >= 262_144 and threadCount() > 1 and rank <= 32:
    var job = BcastArithJob[T](
      ap: ap, bp: bp, dp: dp,
      outShape: cast[ptr UncheckedArray[int]](addr outShape[0]),
      aStr: cast[ptr UncheckedArray[int]](addr aStr[0]),
      bStr: cast[ptr UncheckedArray[int]](addr bStr[0]),
      n: n, rank: rank, kind: kind, fmodAttr: fmodAttr)
    let nChunks = min(n div 65536 + 1, threadCount() * 4)
    if nChunks > 1:
      parallelFor(nChunks, bcastArithChunk[T], addr job)
      return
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

type SoftmaxJob[T] = object
  ap, dp: ptr UncheckedArray[T]
  totalRows, axisDim, rowStride: int
  isLog: bool

proc softmaxRows[T: SomeFloat](j: ptr SoftmaxJob[T], r0, r1: int) =
  let axisDim = j.axisDim
  let rowStride = j.rowStride
  let isLog = j.isLog
  for r in r0 ..< r1:
    let rowBase = r * rowStride
    var mx = -Inf
    for k in 0 ..< axisDim:
      let v = float64(j.ap[rowBase + k])
      if v > mx or v != v: mx = v
    when T is float32:
      if mx > -Inf and mx < Inf:
        let mx32 = float32(mx)
        if not isLog:
          for k in 0 ..< axisDim:
            j.dp[rowBase + k] = expF32Fast(float32(j.ap[rowBase + k]) - mx32)
          var s0 = 0.0'f32
          var s1 = 0.0'f32
          var s2 = 0.0'f32
          var s3 = 0.0'f32
          var k = 0
          while k + 4 <= axisDim:
            s0 += j.dp[rowBase + k]
            s1 += j.dp[rowBase + k + 1]
            s2 += j.dp[rowBase + k + 2]
            s3 += j.dp[rowBase + k + 3]
            k += 4
          while k < axisDim:
            s0 += j.dp[rowBase + k]
            inc k
          let sum = float64((s0 + s1) + (s2 + s3))
          let invSum = float32(1.0 / sum)
          for k in 0 ..< axisDim:
            j.dp[rowBase + k] = j.dp[rowBase + k] * invSum
        else:
          var s0 = 0.0'f32
          var s1 = 0.0'f32
          var k = 0
          while k + 2 <= axisDim:
            s0 += expF32Fast(float32(j.ap[rowBase + k]) - mx32)
            s1 += expF32Fast(float32(j.ap[rowBase + k + 1]) - mx32)
            k += 2
          while k < axisDim:
            s0 += expF32Fast(float32(j.ap[rowBase + k]) - mx32)
            inc k
          let sum = float64(s0 + s1)
          let lsum = ln(sum)
          for k in 0 ..< axisDim:
            j.dp[rowBase + k] = T(float64(j.ap[rowBase + k]) - mx - lsum)
        continue
    # Reference fallback (f64, NaN, or +/-Inf rows): exp computed once per element.
    var sum = 0.0
    for k in 0 ..< axisDim:
      let idx = rowBase + k
      let e = exp(float64(j.ap[idx]) - mx)
      j.dp[idx] = T(e)
      sum += e
    if isLog:
      let lsum = ln(sum)
      for k in 0 ..< axisDim:
        let idx = rowBase + k
        j.dp[idx] = T(float64(j.ap[idx]) - mx - lsum)
    else:
      let invSum = 1.0 / sum
      for k in 0 ..< axisDim:
        let idx = rowBase + k
        j.dp[idx] = T(float64(j.dp[idx]) * invSum)

proc softmaxChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr SoftmaxJob[T]](arg)
  let r0 = (chunk * j.totalRows) div nChunks
  let r1 = ((chunk + 1) * j.totalRows) div nChunks
  softmaxRows[T](j, r0, r1)

type StridedSoftmaxJob[T] = object
  ap, dp: ptr UncheckedArray[T]
  outer, axisDim, inner: int
  isLog: bool

proc softmaxStridedBand[T: SomeFloat](j: ptr StridedSoftmaxJob[T], o0, o1: int) =
  let inner = j.inner
  let axisDim = j.axisDim
  for o in o0 ..< o1:
    let oBase = o * axisDim * inner
    for jj in 0 ..< inner:
      let rowBase = oBase + jj
      var mx = -Inf
      for k in 0 ..< axisDim:
        let v = float64(j.ap[rowBase + k * inner])
        if v > mx or v != v: mx = v
      if j.isLog:
        var sum = 0.0
        for k in 0 ..< axisDim: sum += exp(float64(j.ap[rowBase + k * inner]) - mx)
        let lsum = ln(sum)
        for k in 0 ..< axisDim:
          let idx = rowBase + k * inner
          j.dp[idx] = T(float64(j.ap[idx]) - mx - lsum)
      else:
        var sum = 0.0
        for k in 0 ..< axisDim:
          let idx = rowBase + k * inner
          let e = exp(float64(j.ap[idx]) - mx)
          j.dp[idx] = T(e)
          sum += e
        let invSum = 1.0 / sum
        for k in 0 ..< axisDim:
          let idx = rowBase + k * inner
          j.dp[idx] = T(float64(j.dp[idx]) * invSum)

proc softmaxStridedChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr StridedSoftmaxJob[T]](arg)
  let o0 = (chunk * j.outer) div nChunks
  let o1 = ((chunk + 1) * j.outer) div nChunks
  softmaxStridedBand[T](j, o0, o1)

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
  if axisDim == 0: return
  let ap = cast[ptr UncheckedArray[T]](addr a.data[0])
  let dp = cast[ptr UncheckedArray[T]](addr outT.data[0])
  let isLog = op.kind == okLogSoftmax
  if inner != 1:
    # Non-last-axis softmax: parallelize over independent outer slabs.
    var job = StridedSoftmaxJob[T](ap: ap, dp: dp, outer: outer, axisDim: axisDim,
                                   inner: inner, isLog: isLog)
    let totalElems = outer * inner * axisDim
    if outer >= 4 and totalElems >= 262_144 and threadCount() > 1:
      let nChunks = min(outer, threadCount())
      if nChunks > 1:
        parallelFor(nChunks, softmaxStridedChunk[T], addr job)
        return
    softmaxStridedBand[T](addr job, 0, outer)
    return
  let totalRows = outer
  var job = SoftmaxJob[T](ap: ap, dp: dp, totalRows: totalRows, axisDim: axisDim,
                          rowStride: axisDim, isLog: isLog)
  let totalElems = totalRows * axisDim
  if totalElems >= 131_072 and threadCount() > 1 and totalRows >= 8:
    var nChunks = min(totalRows, threadCount() * 2)
    nChunks = min(nChunks, max(2, totalElems div 131_072))
    if nChunks > 1:
      parallelFor(nChunks, softmaxChunk[T], addr job)
      return
  softmaxRows[T](addr job, 0, totalRows)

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
    for n in 0..<N: C[cRow + n] = T(0)
    for k in 0..<K:
      let av = A[aBase + m * K + k]
      let bRow = bBase + k * N
      for n in 0..<N:
        C[cRow + n] = C[cRow + n] + av * B[bRow + n]

when defined(macosx) and not defined(tractNoAmx):
  type
    MatMulBatchJob = object
      ap, bp, op: ptr UncheckedArray[float32]
      aOffs, bOffs: ptr UncheckedArray[int]
      M, N, K, oSize, batchCount: int

  proc matMulBatchChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr MatMulBatchJob](arg)
    amxSetBlasSingleThread()
    let bi0 = (chunk * j.batchCount) div nChunks
    let bi1 = ((chunk + 1) * j.batchCount) div nChunks
    for bi in bi0 ..< bi1:
      amxSgemmRowMajor(j.M, j.N, j.K,
                       addr j.ap[j.aOffs[bi]], addr j.bp[j.bOffs[bi]],
                       addr j.op[bi * j.oSize])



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
  when defined(macosx) and not defined(tractNoAmx):
    when T is float32:
      block:
        var aOffs = newSeq[int](batchCount)
        var bOffs = newSeq[int](batchCount)
        var aBatchOff = 0
        var bBatchOff = 0
        var bIdx = newSeq[int](rank)
        for bi in 0..<batchCount:
          aOffs[bi] = aBatchOff * aSize
          bOffs[bi] = bBatchOff * bSize
          for ax in countdown(rank - 1, 0):
            inc bIdx[ax]
            aBatchOff += aStr[ax]
            bBatchOff += bStr[ax]
            if bIdx[ax] < outBatch[ax]: break
            let over = bIdx[ax]
            bIdx[ax] = 0
            aBatchOff -= over * aStr[ax]
            bBatchOff -= over * bStr[ax]
        if batchCount > 1 and amxAvailable() and threadCount() > 1 and
           int64(M) * int64(N) * int64(K) >= 131_072:
          var job = MatMulBatchJob(ap: ap, bp: bp, op: op64,
                                   aOffs: cast[ptr UncheckedArray[int]](addr aOffs[0]),
                                   bOffs: cast[ptr UncheckedArray[int]](addr bOffs[0]),
                                   M: M, N: N, K: K, oSize: oSize,
                                   batchCount: batchCount)
          parallelFor(min(batchCount, threadCount() * 2),
                      matMulBatchChunk, addr job)
        else:
          for bi in 0..<batchCount:
            amxSgemmRowMajor(M, N, K, addr ap[aOffs[bi]], addr bp[bOffs[bi]],
                             addr op64[bi * oSize])
        return
  when defined(posix):
    when T is float32:
      if systemBlasAvailable():
        var aOffs = newSeq[int](batchCount)
        var bOffs = newSeq[int](batchCount)
        var aBatchOff = 0
        var bBatchOff = 0
        var bIdx = newSeq[int](rank)
        for bi in 0..<batchCount:
          aOffs[bi] = aBatchOff * aSize
          bOffs[bi] = bBatchOff * bSize
          for ax in countdown(rank - 1, 0):
            inc bIdx[ax]
            aBatchOff += aStr[ax]
            bBatchOff += bStr[ax]
            if bIdx[ax] < outBatch[ax]: break
            let over = bIdx[ax]
            bIdx[ax] = 0
            aBatchOff -= over * aStr[ax]
            bBatchOff -= over * bStr[ax]
        for bi in 0..<batchCount:
          sysblas.sysSgemmRowMajor(M, N, K, addr ap[aOffs[bi]], addr bp[bOffs[bi]],
                                   addr op64[bi * oSize])
        return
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

proc batchAxisOffsets(strides, batchShape: openArray[int]): seq[int] =
  ## Element offsets for each flat batch index of `batchShape` given per-axis
  ## batch strides (handles broadcast batch axes with stride 0).
  let rank = batchShape.len
  let batchCount = max(1, prodInts(batchShape))
  result = newSeq[int](batchCount)
  if batchCount <= 1 or rank == 0: return
  var idx = newSeq[int](rank)
  var off = 0
  for bi in 0 ..< batchCount - 1:
    result[bi] = off
    for ax in countdown(rank - 1, 0):
      inc idx[ax]
      off += strides[ax]
      if idx[ax] < batchShape[ax]: break
      let over = idx[ax]
      idx[ax] = 0
      off -= over * strides[ax]
  result[batchCount - 1] = off

type GemmEpiJob = object
  dp, bias: ptr UncheckedArray[float32]
  totalRows, N: int
  act: uint8

proc gemmEpiRows(j: ptr GemmEpiJob, r0, r1: int) =
  let N = j.N
  let dp = j.dp
  let sb = j.bias
  if j.act == 3'u8:
    for r in r0 ..< r1:
      let base = r * N
      if sb != nil:
        for j in 0 ..< N:
          dp[base + j] = geluExactF32Val(dp[base + j] + sb[j])
      else:
        for j in 0 ..< N:
          dp[base + j] = geluExactF32Val(dp[base + j])
  else:
    if sb != nil:
      for r in r0 ..< r1:
        let base = r * N
        for j in 0 ..< N:
          dp[base + j] = dp[base + j] + sb[j]

proc gemmEpiChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr GemmEpiJob](arg)
  let r0 = (chunk * j.totalRows) div nChunks
  let r1 = ((chunk + 1) * j.totalRows) div nChunks
  gemmEpiRows(j, r0, r1)

type GemmBandJob = object
  ap, bp, dp: ptr UncheckedArray[float32]
  M, N, K: int
  alpha: float32

proc gemmBandRows(j: ptr GemmBandJob, r0, r1: int) =
  let N = j.N
  let K = j.K
  let alpha = j.alpha
  for i in r0 ..< r1:
    let aRow = i * K
    let dRow = i * N
    for n in 0 ..< N:
      j.dp[dRow + n] = 0.0'f32
    for k in 0 ..< K:
      let av = alpha * j.ap[aRow + k]
      if av == 0.0'f32: continue
      let bRow = k * N
      for n in 0 ..< N:
        j.dp[dRow + n] = j.dp[dRow + n] + av * j.bp[bRow + n]

proc gemmBandChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr GemmBandJob](arg)
  let r0 = (chunk * j.M) div nChunks
  let r1 = ((chunk + 1) * j.M) div nChunks
  gemmBandRows(j, r0, r1)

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
  check(a.shape.len >= 2 and b.shape.len == 2, "Gemm: A must have rank >= 2 and B rank 2")
  let aLast2 = a.shape.len - 2
  var aBatchDims: seq[int]
  for i in 0 ..< aLast2: aBatchDims.add a.shape[i]
  let batchCount = max(1, prodInts(aBatchDims))
  let M = if op.transA: a.shape[aLast2 + 1] else: a.shape[aLast2]
  let K = if op.transA: a.shape[aLast2] else: a.shape[aLast2 + 1]
  let Kb = if op.transB: b.shape[1] else: b.shape[0]
  let N = if op.transB: b.shape[0] else: b.shape[1]
  check(K == Kb, "Gemm: contracting dimensions mismatch: " & $K & " vs " & $Kb)
  var outDims = aBatchDims
  outDims.add M
  outDims.add N
  var outp = newTensorUninit(dt, outDims)
  var cStr: seq[int]
  var cBatchOffs: seq[int] = @[]
  var cRowStride, cColStride = 0
  var biasColVec = false
  if hasC and batchCount > 0:
    cStr = broadcastStrides(c.shape, outDims)
    cRowStride = cStr[^2]
    cColStride = cStr[^1]
    cBatchOffs = batchAxisOffsets(cStr[0 ..< aLast2], aBatchDims)
    biasColVec = cColStride == 1
    if biasColVec:
      for ax in 0 ..< aLast2 + 1:
        if cStr[ax] != 0: biasColVec = false; break
    if c.numel == 1: biasColVec = true
  let alpha = float64(op.alpha)
  let beta = float64(op.beta)
  let applyC = hasC and beta != 0.0
  check(op.fusedAct in {0'u8, 3'u8}, "Gemm: unsupported fusedAct " & $op.fusedAct)
  if dt == dtF32:
    let ap = cast[ptr UncheckedArray[float32]](addr a.data[0])
    let bp = cast[ptr UncheckedArray[float32]](addr b.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr outp.data[0])
    let cp = if applyC: cast[ptr UncheckedArray[float32]](addr c.data[0]) else: nil
    let aMatElems = a.shape[aLast2] * a.shape[aLast2 + 1]
    var computed = false
    when defined(macosx) and not defined(tractNoAmx):
      for bi in 0 ..< batchCount:
        let aOff = bi * aMatElems
        let oOff = bi * M * N
        amxSgemmRowMajor(M, N, K, addr ap[aOff], bp, addr dp[oOff],
                         op.transA, op.transB, float32(alpha), 0.0'f32)
      computed = true
    when defined(posix):
      if not computed and systemBlasAvailable():
        for bi in 0 ..< batchCount:
          let aOff = bi * aMatElems
          let oOff = bi * M * N
          sysblas.sysSgemmRowMajor(M, N, K, addr ap[aOff], bp, addr dp[oOff],
                                   op.transA, op.transB, float32(alpha), 0.0'f32)
        computed = true
    if not computed and not op.transA and not op.transB:
      for bi in 0 ..< batchCount:
        var bjob = GemmBandJob(ap: cast[ptr UncheckedArray[float32]](addr ap[bi * aMatElems]),
                               bp: bp,
                               dp: cast[ptr UncheckedArray[float32]](addr dp[bi * M * N]),
                               M: M, N: N, K: K, alpha: float32(alpha))
        if M * N * K >= 262_144 and threadCount() > 1:
          let nChunks = min(M, threadCount())
          if nChunks > 1:
            parallelFor(nChunks, gemmBandChunk, addr bjob)
          else:
            gemmBandRows(addr bjob, 0, M)
        else:
          gemmBandRows(addr bjob, 0, M)
      computed = true
    if computed:
      if biasColVec or not applyC:
        var scaledBias: seq[float32]
        var sbPtr: ptr UncheckedArray[float32] = nil
        if applyC and biasColVec:
          scaledBias = newSeq[float32](N)
          if c.numel == 1:
            for j in 0 ..< N: scaledBias[j] = float32(beta) * cp[0]
          else:
            for j in 0 ..< N: scaledBias[j] = float32(beta) * cp[j]
          sbPtr = cast[ptr UncheckedArray[float32]](addr scaledBias[0])
        var ejob = GemmEpiJob(dp: dp, bias: (if applyC: sbPtr else: nil),
                              totalRows: batchCount * M, N: N, act: op.fusedAct)
        if batchCount * M * N >= 131_072 and threadCount() > 1:
          let nChunks = min(batchCount * M, threadCount())
          if nChunks > 1:
            parallelFor(nChunks, gemmEpiChunk, addr ejob)
          else:
            gemmEpiRows(addr ejob, 0, ejob.totalRows)
        else:
          gemmEpiRows(addr ejob, 0, ejob.totalRows)
      else:
        let b32 = float32(beta)
        for bi in 0 ..< batchCount:
          let cBase = cBatchOffs[bi]
          let oBase = bi * M * N
          for i in 0 ..< M:
            let row = oBase + i * N
            let cRow = cBase + i * cRowStride
            for j in 0 ..< N:
              var v = dp[row + j] + b32 * cp[cRow + j * cColStride]
              if op.fusedAct == 3'u8: v = geluExactF32Val(v)
              dp[row + j] = v
      if outDt != dt:
        return outp.convertTo(outDt)
      return outp
  withNumericType(dt):
    let ap = cast[ptr UncheckedArray[Elem]](addr a.data[0])
    let bp = cast[ptr UncheckedArray[Elem]](addr b.data[0])
    let dp = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let cp = if hasC: cast[ptr UncheckedArray[Elem]](addr c.data[0]) else: nil
    let aMatElems = a.shape[aLast2] * a.shape[aLast2 + 1]
    for bi in 0 ..< batchCount:
      let aBase = bi * aMatElems
      let oBase = bi * M * N
      let cBase = if hasC: cBatchOffs[bi] else: 0
      for i in 0..<M:
        for j in 0..<N:
          when Elem is SomeFloat:
            var acc = 0.0
            for k in 0..<K:
              let av = if op.transA: ap[aBase + k * M + i] else: ap[aBase + i * K + k]
              let bv = if op.transB: bp[j * K + k] else: bp[k * N + j]
              acc += float64(av) * float64(bv)
            var z = alpha * acc
            if hasC:
              let co = cBase + i * cRowStride + j * cColStride
              z += beta * float64(cp[co])
            dp[oBase + i * N + j] = Elem(z)
          else:
            var acc = Elem(0)
            for k in 0..<K:
              let av = if op.transA: ap[aBase + k * M + i] else: ap[aBase + i * K + k]
              let bv = if op.transB: bp[j * K + k] else: bp[k * N + j]
              acc += av * bv
            var z = Elem(alpha * float64(acc))
            if hasC:
              let co = cBase + i * cRowStride + j * cColStride
              z += Elem(beta * float64(cp[co]))
            dp[oBase + i * N + j] = z
  withNumericType(dt):
    when Elem is SomeFloat:
      if op.fusedAct == 3'u8:
        let p = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
        geluRange[Elem](false, p, p, 0, outp.numel)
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