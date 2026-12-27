## CPU kernels for element-wise math, logic, softmax, MatMul and Gemm.
import std/math
import errors, dtype, tensor, op, shapes, parallel
when defined(macosx) and not defined(tractNoAmx):
  import amx
import sysblas, x86simd

{.passC: "-ffp-contract=fast".}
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

const
  ErfApproxP = 0.3275911'f32
  ErfApproxA1 = 0.254829592'f32
  ErfApproxA2 = -0.284496736'f32
  ErfApproxA3 = 1.421413741'f32
  ErfApproxA4 = -1.453152027'f32
  ErfApproxA5 = 1.061405429'f32
  InvSqrt2F32 = 0.7071067811865475244'f32

proc erfF32Fast(x: float32): float32 {.inline.} =
  ## Abramowitz-Stegun 7.1.26 evaluated with expF32Fast: max abs error ~5.2e-7
  ## over R, degree-5 Horner plus exp so LLVM vectorizes the elementwise loop.
  let ax = abs(x)
  let t = 1.0'f32 / (1.0'f32 + ErfApproxP * ax)
  let y = 1.0'f32 - t * (ErfApproxA1 + t * (ErfApproxA2 + t * (ErfApproxA3 +
    t * (ErfApproxA4 + t * ErfApproxA5)))) * expF32Fast(-ax * ax)
  result = copysign(y, x)
  if x != x: result = x

proc tanhF32Fast(x: float32): float32 {.inline.} =
  ## Vectorizable float32 tanh from expF32Fast on [-20, 20]; max abs error ~9e-8.
  let ax = min(abs(x), 20.0'f32)
  let e = expF32Fast(-2.0'f32 * ax)
  result = copysign((1.0'f32 - e) / (1.0'f32 + e), x)
  if x != x: result = x

template unaryFloatRangeBody[T: SomeFloat](kind: OpKind,
                                  ap, dp: ptr UncheckedArray[T],
                                  i0, i1: int,
                                  alpha, beta, gamma: float32) {.dirty.} =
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
    if kind == okTanh:
      for i in i0..<i1:
        dp[i] = tanhF32Fast(ap[i])
      return
    if kind == okSilu:
      for i in i0..<i1:
        let x = ap[i]
        dp[i] = x / (1.0'f32 + expF32Fast(-x))
      return
    if kind == okSigmoid:
      for i in i0..<i1:
        dp[i] = 1.0'f32 / (1.0'f32 + expF32Fast(-ap[i]))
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

proc unaryFloatRangeBase[T: SomeFloat](kind: OpKind,
                                      ap, dp: ptr UncheckedArray[T],
                                      i0, i1: int,
                                      alpha, beta, gamma: float32) =
  unaryFloatRangeBody[T](kind, ap, dp, i0, i1, alpha, beta, gamma)

when x86TargetSupported:
  proc unaryFloatRangeAvx2[T: SomeFloat](kind: OpKind,
                                        ap, dp: ptr UncheckedArray[T],
                                        i0, i1: int,
                                        alpha, beta, gamma: float32) {.
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#",
      noinline, gcsafe.} =
    unaryFloatRangeBody[T](kind, ap, dp, i0, i1, alpha, beta, gamma)

proc unaryFloatRange[T: SomeFloat](kind: OpKind,
                                  ap, dp: ptr UncheckedArray[T],
                                  i0, i1: int,
                                  alpha, beta, gamma: float32) =
  when x86TargetSupported and T is float32:
    if x86SimdLevel() >= 2:
      unaryFloatRangeAvx2[T](kind, ap, dp, i0, i1, alpha, beta, gamma)
      return
  unaryFloatRangeBase[T](kind, ap, dp, i0, i1, alpha, beta, gamma)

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
  0.5'f32 * x * (1.0'f32 + erfF32Fast(x * InvSqrt2F32))

proc geluRange[T: SomeFloat](approximate: bool,
                             ap, dp: ptr UncheckedArray[T], i0, i1: int) =
  if approximate:
    when T is float32:
      let k = float32(sqrt(2.0 / PI))
      for i in i0..<i1:
        let x = ap[i]
        dp[i] = 0.5'f32 * x * (1.0'f32 + tanhF32Fast(k * (x + 0.044715'f32 * x * x * x)))
    else:
      let k = sqrt(2.0 / PI)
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

proc evalIsNaN*(op: Op, inputs: openArray[Tensor]): Tensor =
  check(inputs.len >= 1 and not inputs[0].isNil, "IsNaN: missing input")
  let x = inputs[0]
  check(x.dtype in {dtF16, dtBF16, dtF32, dtF64},
        "IsNaN: input must be a floating point tensor")
  result = newTensorRaw(dtBool, x.shape)
  let n = x.numel
  if n == 0: return
  if x.dtype in {dtF16, dtBF16}:
    let f = x.convertTo(dtF32)
    let fp = cast[ptr UncheckedArray[float32]](addr f.data[0])
    for i in 0 ..< n:
      result.data[i] = (if fp[i].isNaN: 1'u8 else: 0'u8)
  elif x.dtype == dtF32:
    let fp = cast[ptr UncheckedArray[float32]](addr x.data[0])
    for i in 0 ..< n:
      result.data[i] = (if fp[i].isNaN: 1'u8 else: 0'u8)
  else:
    let dp = cast[ptr UncheckedArray[float64]](addr x.data[0])
    for i in 0 ..< n:
      result.data[i] = (if dp[i].isNaN: 1'u8 else: 0'u8)

proc evalUnary*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
  let a = inputs[0]
  let dt = if op.kind == okNot: dtBool else: a.dtype
  let useDst = if dt in {dtF16, dtBF16}: nil else: dst
  result = prepareOutputTensor(useDst, dt, a.shape)
  if a.numel == 0: return
  if op.kind == okNot:
    let sp = cast[ptr UncheckedArray[byte]](addr a.data[0])
    let dp = cast[ptr UncheckedArray[bool]](addr result.data[0])
    let n = a.numel
    for i in 0..<n: dp[i] = (sp[i] == 0)
    return
  if dt in {dtF16, dtBF16}:
    let af = a.convertTo(dtF32)
    var rf = newTensorRaw(dtF32, a.shape)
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

proc evalClip*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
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
  let useDst = if dt in {dtF16, dtBF16}: nil else: dst
  result = prepareOutputTensor(useDst, dt, a.shape)
  if n == 0: return
  if dt in {dtF16, dtBF16}:
    let af = a.convertTo(dtF32)
    var rf = newTensorRaw(dtF32, a.shape)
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

proc preluVal[T](x, s: T): T {.inline.} =
  when T is float32:
    # Branchless sign-bit select: keeps positive bits exact and avoids branch
    # misprediction / non-vectorized branches on mixed-sign activations.
    let xb = cast[uint32](x)
    let m = 0'u32 - (xb shr 31)
    let xsb = cast[uint32](x * s)
    cast[float32]((xsb and m) or (xb and (not m)))
  else:
    (if x >= T(0): x else: x * s)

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
    of okPRelu: preluVal(x, y)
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
    inPlaceA: bool
    powMode: int  # -1: general binary; 0: x^2; 1: sqrt(x); 2: 1/x; 3: pow(x, expVal)
    expVal: float64

template arithChunkBody[T](j: ptr ArithChunkJob[T], i0, i1: int) {.dirty.} =
  if j.inPlaceA and j.powMode < 0:
    let p = j.ap
    let bp = j.bp
    let kind = j.kind
    let fmodAttr = j.fmodAttr
    when T is SomeNumber:
      case kind
      of okAdd:
        for i in i0..<i1: p[i] = p[i] + bp[i]
      of okSub:
        for i in i0..<i1: p[i] = p[i] - bp[i]
      of okMul:
        for i in i0..<i1: p[i] = p[i] * bp[i]
      else:
        when T is SomeFloat:
          if kind == okDiv:
            for i in i0..<i1: p[i] = p[i] / bp[i]
          else:
            for i in i0..<i1: p[i] = arithVal(kind, p[i], bp[i], fmodAttr)
        else:
          for i in i0..<i1: p[i] = arithVal(kind, p[i], bp[i], fmodAttr)
    else:
      for i in i0..<i1: p[i] = arithVal(kind, p[i], bp[i], fmodAttr)
    return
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
    of okPRelu:
      for i in i0..<i1:
        dp[i] = preluVal(ap[i], bp[i])
      return
    else:
      discard
    when T is SomeFloat:
      if j.kind == okDiv:
        for i in i0..<i1: dp[i] = ap[i] / bp[i]
        return
  for i in i0..<i1:
    dp[i] = arithVal(j.kind, ap[i], bp[i], j.fmodAttr)

proc arithChunkBase[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr ArithChunkJob[T]](arg)
  arithChunkBody[T](j, (chunk * j.n) div nChunks, ((chunk + 1) * j.n) div nChunks)

when x86TargetSupported:
  proc arithChunkAvx2[T](arg: pointer, chunk, nChunks: int) {.
      nimcall, gcsafe, noinline,
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#".} =
    let j = cast[ptr ArithChunkJob[T]](arg)
    arithChunkBody[T](j, (chunk * j.n) div nChunks, ((chunk + 1) * j.n) div nChunks)

proc arithChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  when x86TargetSupported and T is SomeFloat:
    if x86SimdLevel() >= 2:
      arithChunkAvx2[T](arg, chunk, nChunks)
      return
  arithChunkBase[T](arg, chunk, nChunks)

proc runArithParallel[T](ap, bp, dp: ptr UncheckedArray[T], n: int,
                         kind: OpKind, fmodAttr: bool, powMode: int,
                         expVal: float64 = 0.0) =
  var job = ArithChunkJob[T](ap: ap, bp: bp, dp: dp, n: n, kind: kind,
                             fmodAttr: fmodAttr, powMode: powMode, expVal: expVal,
                             inPlaceA: cast[pointer](dp) == cast[pointer](ap))
  if n >= 262_144 and threadCount() > 1:
    let nChunks = min(n div 65536 + 1, threadCount() * 4)
    if nChunks > 1:
      parallelFor(nChunks, arithChunk[T], addr job)
      return
  arithChunk[T](addr job, 0, 1)

type
  ScalarBcastJob[T] = object
    ap, dp: ptr UncheckedArray[T]
    n: int
    kind: OpKind
    fmodAttr: bool
    scalarFirst: bool
    inPlaceA: bool
    s: T

template scalarBcastRangeBody[T](j: ptr ScalarBcastJob[T], i0, i1: int) {.dirty.} =
  if j.inPlaceA and not j.scalarFirst:
    let p = j.ap
    let s = j.s
    let kind = j.kind
    let fmodAttr = j.fmodAttr
    when T is SomeNumber:
      case kind
      of okAdd:
        for i in i0..<i1: p[i] = p[i] + s
      of okSub:
        for i in i0..<i1: p[i] = p[i] - s
      of okMul:
        for i in i0..<i1: p[i] = p[i] * s
      else:
        when T is SomeFloat:
          if kind == okDiv:
            for i in i0..<i1: p[i] = p[i] / s
          else:
            for i in i0..<i1: p[i] = arithVal(kind, p[i], s, fmodAttr)
        else:
          for i in i0..<i1: p[i] = arithVal(kind, p[i], s, fmodAttr)
    else:
      for i in i0..<i1: p[i] = arithVal(kind, p[i], s, fmodAttr)
    return
  let ap = j.ap
  let dp = j.dp
  let s = j.s
  let kind = j.kind
  let fmodAttr = j.fmodAttr
  let scalarFirst = j.scalarFirst
  when T is SomeNumber:
    if scalarFirst:
      case kind
      of okAdd:
        for i in i0..<i1: dp[i] = s + ap[i]
      of okSub:
        for i in i0..<i1: dp[i] = s - ap[i]
      of okMul:
        for i in i0..<i1: dp[i] = s * ap[i]
      else:
        for i in i0..<i1: dp[i] = arithVal(kind, s, ap[i], fmodAttr)
    else:
      case kind
      of okAdd:
        for i in i0..<i1: dp[i] = ap[i] + s
      of okSub:
        for i in i0..<i1: dp[i] = ap[i] - s
      of okMul:
        for i in i0..<i1: dp[i] = ap[i] * s
      of okDiv:
        when T is SomeFloat:
          for i in i0..<i1: dp[i] = ap[i] / s
        else:
          for i in i0..<i1: dp[i] = arithVal(kind, ap[i], s, fmodAttr)
      else:
        for i in i0..<i1: dp[i] = arithVal(kind, ap[i], s, fmodAttr)
  else:
    for i in i0..<i1:
      if scalarFirst: dp[i] = arithVal(kind, s, ap[i], fmodAttr)
      else: dp[i] = arithVal(kind, ap[i], s, fmodAttr)

proc scalarBcastBase[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr ScalarBcastJob[T]](arg)
  scalarBcastRangeBody[T](j, (chunk * j.n) div nChunks, ((chunk + 1) * j.n) div nChunks)

when x86TargetSupported:
  proc scalarBcastAvx2[T](arg: pointer, chunk, nChunks: int) {.
      nimcall, gcsafe, noinline,
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#".} =
    let j = cast[ptr ScalarBcastJob[T]](arg)
    scalarBcastRangeBody[T](j, (chunk * j.n) div nChunks, ((chunk + 1) * j.n) div nChunks)

proc scalarBcastChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  when x86TargetSupported and T is SomeFloat:
    if x86SimdLevel() >= 2:
      scalarBcastAvx2[T](arg, chunk, nChunks)
      return
  scalarBcastBase[T](arg, chunk, nChunks)

proc runScalarBcast[T](ap: ptr UncheckedArray[T], s: T, dp: ptr UncheckedArray[T],
                       n: int, kind: OpKind, fmodAttr: bool, scalarFirst: bool) =
  var job = ScalarBcastJob[T](ap: ap, dp: dp, n: n, kind: kind, fmodAttr: fmodAttr,
                             scalarFirst: scalarFirst, s: s,
                             inPlaceA: cast[pointer](dp) == cast[pointer](ap))
  if n >= 65_536 and threadCount() > 1:
    let nChunks = min(n div 32768 + 1, threadCount() * 4)
    if nChunks > 1:
      parallelFor(nChunks, scalarBcastChunk[T], addr job)
      return
  scalarBcastChunk[T](addr job, 0, 1)

type
  BcastArithJob[T] = object
    ap, bp, dp: ptr UncheckedArray[T]
    outShape, aStr, bStr: ptr UncheckedArray[int]
    n, rank: int
    kind: OpKind
    fmodAttr: bool

type
  PreluScalarJob[T] = object
    ap, bp, dp: ptr UncheckedArray[T]
    n: int

  PreluBlockJob[T] = object
    ap, bp, dp: ptr UncheckedArray[T]
    nBlocks, blockSize, bLen: int

template preluScalarBody[T](j: ptr PreluScalarJob[T], i0, i1: int) {.dirty.} =
  let ap = j.ap
  let dp = j.dp
  let s = j.bp[0]
  for i in i0 ..< i1:
    dp[i] = preluVal(ap[i], s)

proc preluScalarBase[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr PreluScalarJob[T]](arg)
  preluScalarBody[T](j, (chunk * j.n) div nChunks, ((chunk + 1) * j.n) div nChunks)

when x86TargetSupported:
  proc preluScalarAvx2[T](arg: pointer, chunk, nChunks: int) {.
      nimcall, gcsafe, noinline,
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#".} =
    let j = cast[ptr PreluScalarJob[T]](arg)
    preluScalarBody[T](j, (chunk * j.n) div nChunks, ((chunk + 1) * j.n) div nChunks)

proc preluScalarChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  when x86TargetSupported and T is SomeFloat:
    if x86SimdLevel() >= 2:
      preluScalarAvx2[T](arg, chunk, nChunks)
      return
  preluScalarBase[T](arg, chunk, nChunks)

template preluBlockBody[T](j: ptr PreluBlockJob[T], b0, b1: int) {.dirty.} =
  let ap = j.ap
  let bp = j.bp
  let dp = j.dp
  let blockSize = j.blockSize
  let bLen = j.bLen
  var c = b0 mod bLen
  var base = b0 * blockSize
  for blk in b0 ..< b1:
    let s = bp[c]
    for k in 0 ..< blockSize:
      dp[base + k] = preluVal(ap[base + k], s)
    base += blockSize
    inc c
    if c == bLen: c = 0

proc preluBlockBase[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr PreluBlockJob[T]](arg)
  preluBlockBody[T](j, (chunk * j.nBlocks) div nChunks,
                     ((chunk + 1) * j.nBlocks) div nChunks)

when x86TargetSupported:
  proc preluBlockAvx2[T](arg: pointer, chunk, nChunks: int) {.
      nimcall, gcsafe, noinline,
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#".} =
    let j = cast[ptr PreluBlockJob[T]](arg)
    preluBlockBody[T](j, (chunk * j.nBlocks) div nChunks,
                       ((chunk + 1) * j.nBlocks) div nChunks)

proc preluBlockChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  when x86TargetSupported and T is SomeFloat:
    if x86SimdLevel() >= 2:
      preluBlockAvx2[T](arg, chunk, nChunks)
      return
  preluBlockBase[T](arg, chunk, nChunks)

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

type
  BcastRowsJob[T] = object
    ap, bp, dp: ptr UncheckedArray[T]
    outOuterShape, aOuterStr, bOuterStr: ptr UncheckedArray[int]
    outerRank, inner, rows: int
    aStep, bStep: int
    inPlaceA: bool
    kind: OpKind
    fmodAttr: bool

proc bcastRowCompute[T; M: static int](kind: OpKind, fmodAttr: bool,
                            apRow, bpRow, dpRow: ptr UncheckedArray[T],
                            inner: int) {.inline.} =
  when T is SomeNumber:
    case kind
    of okAdd:
      for j in 0..<inner:
        when M == 0: dpRow[j] = apRow[j] + bpRow[j]
        elif M == 1: dpRow[j] = apRow[j] + bpRow[0]
        elif M == 2: dpRow[j] = apRow[0] + bpRow[j]
        else: dpRow[j] = apRow[0] + bpRow[0]
    of okSub:
      for j in 0..<inner:
        when M == 0: dpRow[j] = apRow[j] - bpRow[j]
        elif M == 1: dpRow[j] = apRow[j] - bpRow[0]
        elif M == 2: dpRow[j] = apRow[0] - bpRow[j]
        else: dpRow[j] = apRow[0] - bpRow[0]
    of okMul:
      for j in 0..<inner:
        when M == 0: dpRow[j] = apRow[j] * bpRow[j]
        elif M == 1: dpRow[j] = apRow[j] * bpRow[0]
        elif M == 2: dpRow[j] = apRow[0] * bpRow[j]
        else: dpRow[j] = apRow[0] * bpRow[0]
    else:
      when T is SomeFloat:
        if kind == okDiv:
          for j in 0..<inner:
            when M == 0: dpRow[j] = apRow[j] / bpRow[j]
            elif M == 1: dpRow[j] = apRow[j] / bpRow[0]
            elif M == 2: dpRow[j] = apRow[0] / bpRow[j]
            else: dpRow[j] = apRow[0] / bpRow[0]
        else:
          when M == 0:
            for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[j], bpRow[j], fmodAttr)
          elif M == 1:
            for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[j], bpRow[0], fmodAttr)
          elif M == 2:
            for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[0], bpRow[j], fmodAttr)
          else:
            for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[0], bpRow[0], fmodAttr)
      else:
        when M == 0:
          for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[j], bpRow[j], fmodAttr)
        elif M == 1:
          for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[j], bpRow[0], fmodAttr)
        elif M == 2:
          for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[0], bpRow[j], fmodAttr)
        else:
          for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[0], bpRow[0], fmodAttr)
  else:
    if M == 0:
      for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[j], bpRow[j], fmodAttr)
    elif M == 1:
      for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[j], bpRow[0], fmodAttr)
    elif M == 2:
      for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[0], bpRow[j], fmodAttr)
    else:
      for j in 0..<inner: dpRow[j] = arithVal(kind, apRow[0], bpRow[0], fmodAttr)

proc bcastRowInPlace[T; M: static int](kind: OpKind, fmodAttr: bool,
                                pRow, bpRow: ptr UncheckedArray[T],
                                inner: int) {.inline.} =
  when T is SomeNumber:
    case kind
    of okAdd:
      when M == 0:
        for j in 0..<inner: pRow[j] = pRow[j] + bpRow[j]
      else:
        let b0 = bpRow[0]
        for j in 0..<inner: pRow[j] = pRow[j] + b0
    of okSub:
      when M == 0:
        for j in 0..<inner: pRow[j] = pRow[j] - bpRow[j]
      else:
        let b0 = bpRow[0]
        for j in 0..<inner: pRow[j] = pRow[j] - b0
    of okMul:
      when M == 0:
        for j in 0..<inner: pRow[j] = pRow[j] * bpRow[j]
      else:
        let b0 = bpRow[0]
        for j in 0..<inner: pRow[j] = pRow[j] * b0
    else:
      when T is SomeFloat:
        if kind == okDiv:
          when M == 0:
            for j in 0..<inner: pRow[j] = pRow[j] / bpRow[j]
          else:
            let b0 = bpRow[0]
            for j in 0..<inner: pRow[j] = pRow[j] / b0
        else:
          when M == 0:
            for j in 0..<inner: pRow[j] = arithVal(kind, pRow[j], bpRow[j], fmodAttr)
          else:
            let b0 = bpRow[0]
            for j in 0..<inner: pRow[j] = arithVal(kind, pRow[j], b0, fmodAttr)
      else:
        when M == 0:
          for j in 0..<inner: pRow[j] = arithVal(kind, pRow[j], bpRow[j], fmodAttr)
        else:
          let b0 = bpRow[0]
          for j in 0..<inner: pRow[j] = arithVal(kind, pRow[j], b0, fmodAttr)
  else:
    if M == 0:
      for j in 0..<inner: pRow[j] = arithVal(kind, pRow[j], bpRow[j], fmodAttr)
    else:
      let b0 = bpRow[0]
      for j in 0..<inner: pRow[j] = arithVal(kind, pRow[j], b0, fmodAttr)

proc bcastRowsDispatchRow[T](aStep, bStep: int, kind: OpKind, fmodAttr: bool,
                            apRow, bpRow, dpRow: ptr UncheckedArray[T],
                            inner: int) {.inline.} =
  if aStep == 1 and bStep == 1:
    bcastRowCompute[T, 0](kind, fmodAttr, apRow, bpRow, dpRow, inner)
  elif aStep == 1:
    bcastRowCompute[T, 1](kind, fmodAttr, apRow, bpRow, dpRow, inner)
  elif bStep == 1:
    bcastRowCompute[T, 2](kind, fmodAttr, apRow, bpRow, dpRow, inner)
  else:
    bcastRowCompute[T, 3](kind, fmodAttr, apRow, bpRow, dpRow, inner)

proc bcastRowsRun[T](j: ptr BcastRowsJob[T], r0, r1: int) =
  let outerRank = j.outerRank
  var coords: array[32, int]
  var aRow = 0
  var bRow = 0
  for ax in 0 ..< outerRank:
    coords[ax] = 0
  if r0 > 0 and outerRank > 0:
    var rem = r0
    for ax in countdown(outerRank - 1, 0):
      coords[ax] = rem mod j.outOuterShape[ax]
      rem = rem div j.outOuterShape[ax]
    for ax in 0 ..< outerRank:
      aRow += coords[ax] * j.aOuterStr[ax]
      bRow += coords[ax] * j.bOuterStr[ax]
  let inner = j.inner
  let kind = j.kind
  let fmodAttr = j.fmodAttr
  let aStep = j.aStep
  let bStep = j.bStep
  let inPlaceA = j.inPlaceA
  for r in r0 ..< r1:
    let apRow = cast[ptr UncheckedArray[T]](addr j.ap[aRow])
    let bpRow = cast[ptr UncheckedArray[T]](addr j.bp[bRow])
    if inPlaceA:
      let pRow = apRow
      if bStep == 1: bcastRowInPlace[T, 0](kind, fmodAttr, pRow, bpRow, inner)
      else: bcastRowInPlace[T, 1](kind, fmodAttr, pRow, bpRow, inner)
    else:
      let dpRow = cast[ptr UncheckedArray[T]](addr j.dp[r * inner])
      bcastRowsDispatchRow[T](aStep, bStep, kind, fmodAttr, apRow, bpRow, dpRow, inner)
    for ax in countdown(outerRank - 1, 0):
      inc coords[ax]
      aRow += j.aOuterStr[ax]
      bRow += j.bOuterStr[ax]
      if coords[ax] < j.outOuterShape[ax]: break
      let over = coords[ax]
      coords[ax] = 0
      aRow -= over * j.aOuterStr[ax]
      bRow -= over * j.bOuterStr[ax]

proc bcastRowsChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr BcastRowsJob[T]](arg)
  bcastRowsRun[T](j, (chunk * j.rows) div nChunks, ((chunk + 1) * j.rows) div nChunks)

proc runBcastRows[T](ap, bp, dp: ptr UncheckedArray[T],
                     outShape, aStr, bStr: openArray[int],
                     kind: OpKind, fmodAttr: bool): bool =
  let rank = outShape.len
  if rank < 1 or rank > 32: return false
  let last = rank - 1
  if (aStr[last] != 0 and aStr[last] != 1) or (bStr[last] != 0 and bStr[last] != 1):
    return false
  let inner = outShape[last]
  if inner <= 0: return false
  let rows = shapeNumel(outShape[0 ..< last])
  var job = BcastRowsJob[T](
    ap: ap, bp: bp, dp: dp,
    outOuterShape: (if last > 0: cast[ptr UncheckedArray[int]](unsafeAddr outShape[0]) else: nil),
    aOuterStr: (if last > 0: cast[ptr UncheckedArray[int]](unsafeAddr aStr[0]) else: nil),
    bOuterStr: (if last > 0: cast[ptr UncheckedArray[int]](unsafeAddr bStr[0]) else: nil),
    outerRank: last, inner: inner, rows: rows, aStep: aStr[last], bStep: bStr[last],
    inPlaceA: cast[pointer](dp) == cast[pointer](ap), kind: kind, fmodAttr: fmodAttr)
  if inner * rows >= 131_072 and rows >= 2 and threadCount() > 1:
    let nChunks = min(rows, threadCount() * 4)
    if nChunks > 1:
      parallelFor(nChunks, bcastRowsChunk[T], addr job)
      return true
  bcastRowsRun[T](addr job, 0, rows)
  return true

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
  if a.shape == outShape and b.numel == 1:
    runScalarBcast[T](ap, bp[0], dp, n, kind, fmodAttr, false)
    return
  if b.shape == outShape and a.numel == 1:
    runScalarBcast[T](bp, ap[0], dp, n, kind, fmodAttr, true)
    return
  if a.shape == outShape and b.shape == outShape:
    runArithParallel(ap, bp, dp, n, kind, fmodAttr, -1)
    return
  when T is SomeNumber:
    if kind == okPRelu:
      # Scalar slope broadcast
      if b.numel == 1:
        var job = PreluScalarJob[T](ap: ap, bp: bp, dp: dp, n: n)
        if n >= 262_144 and threadCount() > 1:
          let nChunks = min(n div 65536 + 1, threadCount() * 4)
          if nChunks > 1:
            parallelFor(nChunks, preluScalarChunk[T], addr job)
            return
        preluScalarChunk[T](addr job, 0, 1)
        return
      # Slope varies along a single axis and is 1 elsewhere (e.g. [1,C,1,1],
      # [C,1,1], [C] on matching trailing axis): every block of inner dims
      # shares one scalar slope, so the inner loop stays linear and vectorizable.
      let bShape = b.shape
      let shift = outShape.len - bShape.len
      var nonUnitAxes = 0
      var chanAxis = -1
      for ax in 0 ..< bShape.len:
        if bShape[ax] != 1:
          inc nonUnitAxes
          chanAxis = ax + shift
      if nonUnitAxes == 1 and chanAxis >= 0 and
         bShape[chanAxis - shift] == outShape[chanAxis]:
        var blockSize = 1
        for ax in chanAxis + 1 ..< outShape.len:
          blockSize *= outShape[ax]
        let nBlocks = n div blockSize
        if blockSize >= 2 and nBlocks > 0 and b.numel == outShape[chanAxis]:
          var job = PreluBlockJob[T](ap: ap, bp: bp, dp: dp,
            nBlocks: nBlocks, blockSize: blockSize, bLen: outShape[chanAxis])
          if n >= 262_144 and threadCount() > 1:
            let nChunks = min(nBlocks, min(n div 65536 + 1, threadCount() * 4))
            if nChunks > 1:
              parallelFor(nChunks, preluBlockChunk[T], addr job)
              return
          preluBlockChunk[T](addr job, 0, 1)
          return
  let aStr = broadcastStrides(a.shape, outShape)
  let bStr = broadcastStrides(b.shape, outShape)
  let rank = outShape.len
  if runBcastRows[T](ap, bp, dp, outShape, aStr, bStr, kind, fmodAttr):
    return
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

proc evalBinary*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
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
    var outF = newTensorRaw(dtF32, outShape)
    withElemType(dt):
      binaryArithKernel[Elem](kind, a, b, outF, op.fmod)
    return outF.convertTo(a0.dtype)
  let useDst = if dt == dtF32 and a0.dtype in {dtF16, dtBF16}: nil else: dst
  if isCmp or isLogic:
    result = prepareOutputTensor(useDst, dtBool, outShape)
    withElemType(dt):
      binaryCmpKernel[Elem](kind, a, b, result)
  else:
    result = prepareOutputTensor(useDst, dt, outShape)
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
  var outp = newTensorRaw(dt, oShape)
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
  ap, bp, dp: ptr UncheckedArray[T]
  totalRows, axisDim, rowStride: int
  isLog: bool
  biasMode: uint8

proc softmaxRows[T: SomeFloat](j: ptr SoftmaxJob[T], r0, r1: int) =
  let axisDim = j.axisDim
  let rowStride = j.rowStride
  let isLog = j.isLog
  if j.bp != nil:
    for r in r0 ..< r1:
      let rowBase = r * rowStride
      let bpBase = (if j.biasMode == 0'u8: rowBase else: 0)
      let bpStride = (if j.biasMode == 1'u8: 0 else: 1)
      var mx = -Inf
      for k in 0 ..< axisDim:
        let v = T(j.ap[rowBase + k] + j.bp[bpBase + k * bpStride])
        let vf = float64(v)
        if vf > mx or vf != vf: mx = vf
      when T is float32:
        if mx > -Inf and mx < Inf:
          let mx32 = float32(mx)
          if not isLog:
            for k in 0 ..< axisDim:
              j.dp[rowBase + k] = expF32Fast((j.ap[rowBase + k] + j.bp[bpBase + k * bpStride]) - mx32)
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
            let invSum = float32(1.0 / float64((s0 + s1) + (s2 + s3)))
            for k in 0 ..< axisDim:
              j.dp[rowBase + k] = j.dp[rowBase + k] * invSum
          else:
            var s0 = 0.0'f32
            var s1 = 0.0'f32
            var k = 0
            while k + 2 <= axisDim:
              s0 += expF32Fast((j.ap[rowBase + k] + j.bp[bpBase + k * bpStride]) - mx32)
              s1 += expF32Fast((j.ap[rowBase + k + 1] + j.bp[bpBase + (k + 1) * bpStride]) - mx32)
              k += 2
            while k < axisDim:
              s0 += expF32Fast((j.ap[rowBase + k] + j.bp[bpBase + k * bpStride]) - mx32)
              inc k
            let lsum = ln(float64(s0 + s1))
            for k in 0 ..< axisDim:
              let v = T(j.ap[rowBase + k] + j.bp[bpBase + k * bpStride])
              j.dp[rowBase + k] = T(float64(v) - mx - lsum)
          continue
      var sum = 0.0
      for k in 0 ..< axisDim:
        let idx = rowBase + k
        let e = exp(float64(j.ap[idx] + j.bp[bpBase + k * bpStride]) - mx)
        j.dp[idx] = T(e)
        sum += e
      if isLog:
        let lsum = ln(sum)
        for k in 0 ..< axisDim:
          let idx = rowBase + k
          let x = T(j.ap[idx] + j.bp[bpBase + k * bpStride])
          j.dp[idx] = T(float64(x) - mx - lsum)
      else:
        let invSum = 1.0 / sum
        for k in 0 ..< axisDim:
          let idx = rowBase + k
          j.dp[idx] = T(float64(j.dp[idx]) * invSum)
    return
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
  ap, bp, dp: ptr UncheckedArray[T]
  outer, axisDim, inner: int
  isLog: bool
  biasMode: uint8

proc softmaxStridedBand[T: SomeFloat](j: ptr StridedSoftmaxJob[T], o0, o1: int) =
  let inner = j.inner
  let axisDim = j.axisDim
  if j.bp != nil:
    when T is float32:
      let ap = j.ap
      let bp = j.bp
      let dp = j.dp
      let isLog = j.isLog
      let scalarBias = j.biasMode == 1'u8
      for o in o0 ..< o1:
        let oBase = o * axisDim * inner
        var jj = 0
        while jj + 4 <= inner:
          let rb = oBase + jj
          var mx: array[4, float32] = [float32(-Inf), float32(-Inf), float32(-Inf), float32(-Inf)]
          for k in 0 ..< axisDim:
            let b = rb + k * inner
            for u in 0 ..< 4:
              let v = ap[b + u] + (if scalarBias: bp[0] else: bp[b + u])
              if v > mx[u] or v != v: mx[u] = v
          var s: array[4, float32] = [0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32]
          for k in 0 ..< axisDim:
            let b = rb + k * inner
            for u in 0 ..< 4:
              let e = expF32Fast((ap[b + u] + (if scalarBias: bp[0] else: bp[b + u])) - mx[u])
              dp[b + u] = e
              s[u] += e
          if isLog:
            var lsum: array[4, float32]
            for u in 0 ..< 4: lsum[u] = float32(ln(float64(s[u])))
            for k in 0 ..< axisDim:
              let b = rb + k * inner
              for u in 0 ..< 4:
                dp[b + u] = (ap[b + u] + (if scalarBias: bp[0] else: bp[b + u])) - mx[u] - lsum[u]
          else:
            var invS: array[4, float32]
            for u in 0 ..< 4: invS[u] = float32(1.0 / float64(s[u]))
            for k in 0 ..< axisDim:
              let b = rb + k * inner
              for u in 0 ..< 4:
                dp[b + u] = dp[b + u] * invS[u]
          jj += 4
        while jj < inner:
          let rowBase = oBase + jj
          var mx = -Inf
          for k in 0 ..< axisDim:
            let v = float64(ap[rowBase + k * inner] + (if scalarBias: bp[0] else: bp[rowBase + k * inner]))
            if v > mx or v != v: mx = v
          var sum = 0.0
          for k in 0 ..< axisDim:
            let e = exp(float64(ap[rowBase + k * inner] + (if scalarBias: bp[0] else: bp[rowBase + k * inner])) - mx)
            dp[rowBase + k * inner] = float32(e)
            sum += e
          if isLog:
            let lsum = ln(sum)
            for k in 0 ..< axisDim:
              let idx = rowBase + k * inner
              dp[idx] = float32(float64(ap[idx] + (if scalarBias: bp[0] else: bp[idx])) - mx - lsum)
          else:
            let invSum = 1.0 / sum
            for k in 0 ..< axisDim:
              let idx = rowBase + k * inner
              dp[idx] = float32(float64(dp[idx]) * invSum)
          inc jj
      return
    for o in o0 ..< o1:
      let oBase = o * axisDim * inner
      for jj in 0 ..< inner:
        let rowBase = oBase + jj
        var mx = -Inf
        for k in 0 ..< axisDim:
          let idx = rowBase + k * inner
          let v = float64(j.ap[idx] + (if j.biasMode == 1'u8: j.bp[0] else: j.bp[idx]))
          if v > mx or v != v: mx = v
        var sum = 0.0
        for k in 0 ..< axisDim:
          let idx = rowBase + k * inner
          let e = exp(float64(j.ap[idx] + (if j.biasMode == 1'u8: j.bp[0] else: j.bp[idx])) - mx)
          j.dp[idx] = T(e)
          sum += e
        if j.isLog:
          let lsum = ln(sum)
          for k in 0 ..< axisDim:
            let idx = rowBase + k * inner
            j.dp[idx] = T(float64(j.ap[idx] + (if j.biasMode == 1'u8: j.bp[0] else: j.bp[idx])) - mx - lsum)
        else:
          let invSum = 1.0 / sum
          for k in 0 ..< axisDim:
            let idx = rowBase + k * inner
            j.dp[idx] = T(float64(j.dp[idx]) * invSum)
    return
  when T is float32:
    # Process 4 inner lanes together so loads, expF32Fast and stores vectorize
    # along contiguous memory instead of striding scalar exp calls.
    let ap = j.ap
    let dp = j.dp
    let isLog = j.isLog
    for o in o0 ..< o1:
      let oBase = o * axisDim * inner
      var jj = 0
      while jj + 4 <= inner:
        let rb = oBase + jj
        var mx: array[4, float32] = [float32(-Inf), float32(-Inf), float32(-Inf), float32(-Inf)]
        for k in 0 ..< axisDim:
          let b = rb + k * inner
          for u in 0 ..< 4:
            let v = ap[b + u]
            if v > mx[u] or v != v: mx[u] = v
        var s: array[4, float32] = [0.0'f32, 0.0'f32, 0.0'f32, 0.0'f32]
        for k in 0 ..< axisDim:
          let b = rb + k * inner
          for u in 0 ..< 4:
            let e = expF32Fast(ap[b + u] - mx[u])
            dp[b + u] = e
            s[u] += e
        if isLog:
          var lsum: array[4, float32]
          for u in 0 ..< 4: lsum[u] = float32(ln(float64(s[u])))
          for k in 0 ..< axisDim:
            let b = rb + k * inner
            for u in 0 ..< 4:
              dp[b + u] = ap[b + u] - mx[u] - lsum[u]
        else:
          var invS: array[4, float32]
          for u in 0 ..< 4: invS[u] = float32(1.0 / float64(s[u]))
          for k in 0 ..< axisDim:
            let b = rb + k * inner
            for u in 0 ..< 4:
              dp[b + u] = dp[b + u] * invS[u]
        jj += 4
      while jj < inner:
        let rowBase = oBase + jj
        var mx = -Inf
        for k in 0 ..< axisDim:
          let v = float64(ap[rowBase + k * inner])
          if v > mx or v != v: mx = v
        var sum = 0.0
        for k in 0 ..< axisDim:
          let e = exp(float64(ap[rowBase + k * inner]) - mx)
          dp[rowBase + k * inner] = float32(e)
          sum += e
        if isLog:
          let lsum = ln(sum)
          for k in 0 ..< axisDim:
            let idx = rowBase + k * inner
            dp[idx] = float32(float64(ap[idx]) - mx - lsum)
        else:
          let invSum = 1.0 / sum
          for k in 0 ..< axisDim:
            let idx = rowBase + k * inner
            dp[idx] = float32(float64(dp[idx]) * invSum)
        inc jj
    return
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

proc softmaxKernel[T: SomeFloat](op: Op, a, outT: Tensor, b: Tensor = nil) =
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
  let bMode: uint8 = (if b == nil or b.shape == a.shape: 0'u8
                      elif b.numel == 1: 1'u8 else: 2'u8)
  let bp = if b != nil: cast[ptr UncheckedArray[T]](addr b.data[0]) else: nil
  if inner != 1:
    # Non-last-axis softmax: parallelize over independent outer slabs.
    var job = StridedSoftmaxJob[T](ap: ap, bp: bp, dp: dp, outer: outer, axisDim: axisDim,
                                   inner: inner, isLog: isLog, biasMode: bMode)
    let totalElems = outer * inner * axisDim
    if outer >= 4 and totalElems >= 262_144 and threadCount() > 1:
      let nChunks = min(outer, threadCount())
      if nChunks > 1:
        parallelFor(nChunks, softmaxStridedChunk[T], addr job)
        return
    softmaxStridedBand[T](addr job, 0, outer)
    return
  let totalRows = outer
  var job = SoftmaxJob[T](ap: ap, bp: bp, dp: dp, totalRows: totalRows, axisDim: axisDim,
                          rowStride: axisDim, isLog: isLog, biasMode: bMode)
  let totalElems = totalRows * axisDim
  if totalElems >= 131_072 and threadCount() > 1 and totalRows >= 8:
    var nChunks = min(totalRows, threadCount() * 2)
    nChunks = min(nChunks, max(2, totalElems div 131_072))
    if nChunks > 1:
      parallelFor(nChunks, softmaxChunk[T], addr job)
      return
  softmaxRows[T](addr job, 0, totalRows)

proc evalSoftmax*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
  if op.fusedAdd:
    check(inputs.len == 2 and not inputs[1].isNil,
          opName(op) & " fusedAdd expects input and bias tensors")
    let origDt = inputs[0].dtype
    var x = inputs[0]
    var b = inputs[1]
    if origDt in {dtF16, dtBF16}: x = x.convertTo(dtF32)
    if b.dtype != x.dtype: b = b.convertTo(x.dtype)
    result = prepareOutputTensor(if origDt == x.dtype: dst else: nil, x.dtype, x.shape)
    if x.dtype == dtF32:
      softmaxKernel[float32](op, x, result, b)
    else:
      softmaxKernel[float64](op, x, result, b)
    if origDt != x.dtype:
      return result.convertTo(origDt)
    return result
  let a = inputs[0]
  if a.dtype in {dtF16, dtBF16}:
    var af = a.convertTo(dtF32)
    var rf = newTensorRaw(dtF32, a.shape)
    softmaxKernel[float32](op, af, rf)
    return rf.convertTo(a.dtype)
  result = prepareOutputTensor(dst, a.dtype, a.shape)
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

type
  PureGemmJob = object
    ap, bp, dp: ptr UncheckedArray[float32]
    aOffs, bOffs: ptr UncheckedArray[int]
    M, N, K, aStrideM, aStrideK, blocksPerBatch, totalUnits: int
    alpha: float32
    bias: ptr UncheckedArray[float32]
    act: uint8

template gemmTileFullBody(j: ptr PureGemmJob, aBase, bOff, n0, dBase: int) {.dirty.} =
  ## One 4x16 tile. Accumulators live on the stack so they cannot alias input
  ## pointers and the 16-wide inner loops vectorize to SIMD FMA instructions.
  let N = j.N
  var c0 {.noinit.}: array[16, float32]
  var c1 {.noinit.}: array[16, float32]
  var c2 {.noinit.}: array[16, float32]
  var c3 {.noinit.}: array[16, float32]
  for c in 0 ..< 16:
    c0[c] = 0.0'f32; c1[c] = 0.0'f32; c2[c] = 0.0'f32; c3[c] = 0.0'f32
  let sm = j.aStrideM
  let sk = j.aStrideK
  let ap = j.ap
  let bp = j.bp
  var k = 0
  while k + 2 <= j.K:
    let b0 = bOff + k * N + n0
    let b1 = b0 + N
    let p0 = aBase + k * sk
    let p1 = p0 + sk
    let av00 = ap[p0]; let av01 = ap[p1]
    let av10 = ap[p0 + sm]; let av11 = ap[p1 + sm]
    let av20 = ap[p0 + 2*sm]; let av21 = ap[p1 + 2*sm]
    let av30 = ap[p0 + 3*sm]; let av31 = ap[p1 + 3*sm]
    for c in 0 ..< 16:
      let b_0 = bp[b0 + c]
      let b_1 = bp[b1 + c]
      c0[c] = (c0[c] + av00 * b_0) + av01 * b_1
      c1[c] = (c1[c] + av10 * b_0) + av11 * b_1
      c2[c] = (c2[c] + av20 * b_0) + av21 * b_1
      c3[c] = (c3[c] + av30 * b_0) + av31 * b_1
    k += 2
  while k < j.K:
    let b0 = bOff + k * N + n0
    let p0 = aBase + k * sk
    let av0 = ap[p0]
    let av1 = ap[p0 + sm]
    let av2 = ap[p0 + 2*sm]
    let av3 = ap[p0 + 3*sm]
    for c in 0 ..< 16:
      let bv = bp[b0 + c]
      c0[c] = c0[c] + av0 * bv
      c1[c] = c1[c] + av1 * bv
      c2[c] = c2[c] + av2 * bv
      c3[c] = c3[c] + av3 * bv
    inc k
  var sb: array[16, float32]
  if j.bias != nil:
    for c in 0 ..< 16: sb[c] = j.bias[n0 + c]
  let alpha = j.alpha
  let dp = j.dp
  let d0 = dBase + n0
  if j.act == 3'u8:
    for c in 0 ..< 16:
      dp[d0 + c] = geluExactF32Val(alpha * c0[c] + sb[c])
      dp[d0 + N + c] = geluExactF32Val(alpha * c1[c] + sb[c])
      dp[d0 + 2*N + c] = geluExactF32Val(alpha * c2[c] + sb[c])
      dp[d0 + 3*N + c] = geluExactF32Val(alpha * c3[c] + sb[c])
  else:
    for c in 0 ..< 16:
      dp[d0 + c] = alpha * c0[c] + sb[c]
      dp[d0 + N + c] = alpha * c1[c] + sb[c]
      dp[d0 + 2*N + c] = alpha * c2[c] + sb[c]
      dp[d0 + 3*N + c] = alpha * c3[c] + sb[c]

template gemmTileEdgeBody(j: ptr PureGemmJob, aBase, bOff, n0, dBase: int,
                  validRows, validCols: int) {.dirty.} =
  ## Handles partial tiles (row tails or column tails) without out-of-bounds
  ## loads or stores by staging inputs through stack buffers.
  let N = j.N
  var c0, c1, c2, c3: array[16, float32]
  let sm = j.aStrideM
  let sk = j.aStrideK
  let ap = j.ap
  let bp = j.bp
  for k in 0 ..< j.K:
    let b0 = bOff + k * N + n0
    var bb: array[16, float32]
    for c in 0 ..< validCols: bb[c] = bp[b0 + c]
    for c in validCols ..< 16: bb[c] = 0.0'f32
    let p0 = aBase + k * sk
    let av0 = (if validRows > 0: ap[p0] else: 0.0'f32)
    let av1 = (if validRows > 1: ap[p0 + sm] else: 0.0'f32)
    let av2 = (if validRows > 2: ap[p0 + 2*sm] else: 0.0'f32)
    let av3 = (if validRows > 3: ap[p0 + 3*sm] else: 0.0'f32)
    for c in 0 ..< 16:
      let bv = bb[c]
      c0[c] = c0[c] + av0 * bv
      c1[c] = c1[c] + av1 * bv
      c2[c] = c2[c] + av2 * bv
      c3[c] = c3[c] + av3 * bv
  let alpha = j.alpha
  let act = j.act
  let dp = j.dp
  for r in 0 ..< validRows:
    let dRow = dBase + r * N + n0
    for c in 0 ..< validCols:
      var v = alpha * (if r == 0: c0[c] elif r == 1: c1[c] elif r == 2: c2[c] else: c3[c])
      if j.bias != nil: v = v + j.bias[n0 + c]
      if act == 3'u8: v = geluExactF32Val(v)
      dp[dRow + c] = v

template pureGemmBlockRangeBody(j: ptr PureGemmJob, u0, u1: int) {.dirty.} =
  ## Units are ordered (batch, 256-col B panel, 4-row block) so consecutive units
  ## reuse one B panel from L2 cache across the M rows instead of re-streaming B.
  let rowBlocksPerPanel = (j.M + 3) div 4
  for u in u0 ..< u1:
    let bi = u div j.blocksPerBatch
    let ub = u mod j.blocksPerBatch
    let np = ub div rowBlocksPerPanel
    let blk = ub mod rowBlocksPerPanel
    let rBase = blk * 4
    let validRows = min(4, j.M - rBase)
    let aBase = j.aOffs[bi] + rBase * j.aStrideM
    let bOff = j.bOffs[bi]
    let dBase = (bi * j.M + rBase) * j.N
    let nStart = np * 256
    let nEnd = min(j.N, nStart + 256)
    var n0 = nStart
    while n0 < nEnd:
      if validRows == 4 and n0 + 16 <= nEnd:
        gemmTileFullBody(j, aBase, bOff, n0, dBase)
      else:
        gemmTileEdgeBody(j, aBase, bOff, n0, dBase, validRows, min(16, nEnd - n0))
      n0 += 16

proc pureGemmBlockRange(j: ptr PureGemmJob, u0, u1: int) {.gcsafe.} =
  pureGemmBlockRangeBody(j, u0, u1)

when x86simd.x86TargetSupported:
  proc pureGemmBlockRangeAvx2(j: ptr PureGemmJob, u0, u1: int) {.
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#",
      noinline, gcsafe.} =
    pureGemmBlockRangeBody(j, u0, u1)

  proc pureGemmBlockRangeAvx512(j: ptr PureGemmJob, u0, u1: int) {.
      codegenDecl: "__attribute__((target(\"avx512f,fma\"))) $# $#$#",
      noinline, gcsafe.} =
    pureGemmBlockRangeBody(j, u0, u1)

proc pureGemmBlockRangeDispatch(j: ptr PureGemmJob, u0, u1: int) {.gcsafe.} =
  when x86simd.x86TargetSupported:
    case x86simd.x86SimdLevel()
    of 3: pureGemmBlockRangeAvx512(j, u0, u1)
    of 2: pureGemmBlockRangeAvx2(j, u0, u1)
    else: pureGemmBlockRange(j, u0, u1)
  else:
    pureGemmBlockRange(j, u0, u1)

proc pureGemmChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr PureGemmJob](arg)
  let u0 = (chunk * j.totalUnits) div nChunks
  let u1 = ((chunk + 1) * j.totalUnits) div nChunks
  pureGemmBlockRangeDispatch(j, u0, u1)

proc runPureGemmF32(j: var PureGemmJob, totalWork: int64) =
  if j.totalUnits > 1 and threadCount() > 1 and totalWork >= 131_072:
    parallelFor(min(j.totalUnits, threadCount() * 4), pureGemmChunk, addr j)
  else:
    pureGemmBlockRangeDispatch(addr j, 0, j.totalUnits)

type PureGemvJob = object
  ap, bp, dp: ptr UncheckedArray[float32]
  aOffs, bOffs: ptr UncheckedArray[int]
  M, N, K, oSize, totalRows, colBlocks, batchCount: int

proc pureGemvN1Rows(j: ptr PureGemvJob, r0, r1: int) {.gcsafe.} =
  ## Output is a vector of length M per batch item (N == 1): dot(A[m], x).
  for r in r0 ..< r1:
    let bi = r div j.M
    let m = r mod j.M
    let aRow = j.aOffs[bi] + m * j.K
    let xBase = j.bOffs[bi]
    let K = j.K
    let ap = j.ap
    let xp = j.bp
    var s0 = 0.0'f32; var s1 = 0.0'f32; var s2 = 0.0'f32; var s3 = 0.0'f32
    var k = 0
    while k + 4 <= K:
      s0 = s0 + ap[aRow + k] * xp[xBase + k]
      s1 = s1 + ap[aRow + k + 1] * xp[xBase + k + 1]
      s2 = s2 + ap[aRow + k + 2] * xp[xBase + k + 2]
      s3 = s3 + ap[aRow + k + 3] * xp[xBase + k + 3]
      k += 4
    while k < K:
      s0 = s0 + ap[aRow + k] * xp[xBase + k]
      inc k
    j.dp[bi * j.oSize + m] = (s0 + s1) + (s2 + s3)

proc pureGemvN1Chunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr PureGemvJob](arg)
  pureGemvN1Rows(j, (chunk * j.totalRows) div nChunks,
                 ((chunk + 1) * j.totalRows) div nChunks)

proc pureGemvM1Block(j: ptr PureGemvJob, bi, c0, c1: int) {.gcsafe.} =
  ## y[c0..<c1] = sum_k x[k] * B[k, c0..<c1] with stack accumulators.
  var acc {.noinit.}: array[64, float32]
  let len = min(64, c1 - c0)
  for c in 0 ..< len: acc[c] = 0.0'f32
  let xBase = j.aOffs[bi]
  let bBase = j.bOffs[bi]
  let N = j.N
  let ap = j.ap
  let bp = j.bp
  for k in 0 ..< j.K:
    let av = ap[xBase + k]
    let bRow = bBase + k * N + c0
    for c in 0 ..< len:
      acc[c] = acc[c] + av * bp[bRow + c]
  let dRow = bi * j.oSize + c0
  for c in 0 ..< len: j.dp[dRow + c] = acc[c]

type PureGemvM1Job = object
  base: PureGemvJob
  batchCount: int

proc pureGemvM1Chunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr PureGemvM1Job](arg)
  let totalUnits = j.batchCount * j.base.colBlocks
  let u0 = (chunk * totalUnits) div nChunks
  let u1 = ((chunk + 1) * totalUnits) div nChunks
  for u in u0 ..< u1:
    let bi = u div j.base.colBlocks
    let cb = u mod j.base.colBlocks
    pureGemvM1Block(addr j.base, bi, cb * 64, min(j.base.N, (cb + 1) * 64))

proc runPureGemvF32(j: var PureGemvJob, totalWork: int64) =
  j.totalRows = j.batchCount * j.M
  if j.N == 1:
    if j.totalRows > 1 and threadCount() > 1 and totalWork >= 131_072:
      parallelFor(min(j.totalRows, threadCount() * 4), pureGemvN1Chunk, addr j)
    else:
      pureGemvN1Rows(addr j, 0, j.totalRows)
  else:
    j.colBlocks = (j.N + 63) div 64
    let totalUnits = j.batchCount * j.colBlocks
    if totalUnits > 1 and threadCount() > 1 and totalWork >= 131_072:
      var m1j = PureGemvM1Job(base: j, batchCount: j.batchCount)
      parallelFor(min(totalUnits, threadCount() * 4), pureGemvM1Chunk, addr m1j)
    else:
      for bi in 0 ..< j.batchCount:
        for cb in 0 ..< j.colBlocks:
          pureGemvM1Block(addr j, bi, cb * 64, min(j.N, (cb + 1) * 64))

type GenericBatchJob = object
  ap, bp, dp: pointer
  aOffs, bOffs: ptr UncheckedArray[int]
  M, N, K, oSize, batchCount: int

proc genericBatchChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr GenericBatchJob](arg)
  let ap = cast[ptr UncheckedArray[T]](j.ap)
  let bp = cast[ptr UncheckedArray[T]](j.bp)
  let dp = cast[ptr UncheckedArray[T]](j.dp)
  var bi = chunk
  while bi < j.batchCount:
    matMul2DKernel[T](ap, bp, dp, j.aOffs[bi], j.bOffs[bi], bi * j.oSize,
                     j.M, j.N, j.K)
    bi += nChunks

when defined(macosx) and not defined(tractNoAmx):
  type AmxBatchJob = object
    ap, bp, op: ptr UncheckedArray[float32]
    aOffs, bOffs: ptr UncheckedArray[int]
    M, N, K, oSize, batchCount: int
    alpha: float32

  proc amxBatchGemmChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr AmxBatchJob](arg)
    let prevMode = amxSaveBlasThreading()
    amxSetBlasSingleThread()
    defer: amxRestoreBlasThreading(prevMode)
    var bi = chunk
    while bi < j.batchCount:
      amxSgemmRowMajor(j.M, j.N, j.K, addr j.ap[j.aOffs[bi]],
                       addr j.bp[j.bOffs[bi]], addr j.op[bi * j.oSize],
                       false, false, j.alpha)
      bi += nChunks

  proc amxBatchGemvChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr AmxBatchJob](arg)
    let prevMode = amxSaveBlasThreading()
    amxSetBlasSingleThread()
    defer: amxRestoreBlasThreading(prevMode)
    var bi = chunk
    while bi < j.batchCount:
      if j.N == 1:
        amxSgemvRowMajor(j.M, j.K, addr j.ap[j.aOffs[bi]],
                         addr j.bp[j.bOffs[bi]], addr j.op[bi * j.oSize], false)
      else:
        amxSgemvRowMajor(j.K, j.N, addr j.bp[j.bOffs[bi]],
                         addr j.ap[j.aOffs[bi]], addr j.op[bi * j.oSize], true)
      bi += nChunks

when not defined(tractNoBlas):
  type SysBatchJob = object
    ap, bp, op: ptr UncheckedArray[float32]
    aOffs, bOffs: ptr UncheckedArray[int]
    M, N, K, oSize, batchCount: int
    alpha: float32

  proc sysBatchGemmChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr SysBatchJob](arg)
    sysblas.sysBlasWorkerSingleThread()
    var bi = chunk
    while bi < j.batchCount:
      sysblas.sysSgemmRowMajor(j.M, j.N, j.K, addr j.ap[j.aOffs[bi]],
                               addr j.bp[j.bOffs[bi]], addr j.op[bi * j.oSize],
                               false, false, j.alpha)
      bi += nChunks

  proc sysBatchGemvChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr SysBatchJob](arg)
    sysblas.sysBlasWorkerSingleThread()
    var bi = chunk
    while bi < j.batchCount:
      if j.N == 1:
        sysblas.sysSgemvRowMajor(j.M, j.K, addr j.ap[j.aOffs[bi]],
                                 addr j.bp[j.bOffs[bi]], addr j.op[bi * j.oSize], false)
      else:
        sysblas.sysSgemvRowMajor(j.K, j.N, addr j.bp[j.bOffs[bi]],
                                 addr j.ap[j.aOffs[bi]], addr j.op[bi * j.oSize], true)
      bi += nChunks

proc matMulAll[T](a, b, outp: Tensor, M, N, K: int, aWasVec, bWasVec: bool,
                  alpha: float32 = 1.0'f32) =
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
  let rank = outBatch.len
  let perMatrixMacs = int64(M) * int64(N) * int64(K)
  let totalMacs = perMatrixMacs * int64(batchCount)
  let nt = threadCount()
  let batchChunks = min(batchCount, nt * 4)
  # Stack-backed offset tables avoid per-layer heap allocation for small batches;
  # rare large-batch overflow uses raw alloc/dealloc with deterministic lifetime.
  var aOffsStack, bOffsStack: array[64, int]
  var aHeapRaw, bHeapRaw: pointer = nil
  defer:
    if aHeapRaw != nil: dealloc(aHeapRaw)
    if bHeapRaw != nil: dealloc(bHeapRaw)
  var aOffsP: ptr UncheckedArray[int]
  var bOffsP: ptr UncheckedArray[int]
  if batchCount <= 64:
    aOffsP = cast[ptr UncheckedArray[int]](addr aOffsStack[0])
    bOffsP = cast[ptr UncheckedArray[int]](addr bOffsStack[0])
  else:
    aHeapRaw = alloc(batchCount * sizeof(int))
    bHeapRaw = alloc(batchCount * sizeof(int))
    aOffsP = cast[ptr UncheckedArray[int]](aHeapRaw)
    bOffsP = cast[ptr UncheckedArray[int]](bHeapRaw)
  block fillMatMulOffsets:
    var idxStack: array[64, int]
    var idxRaw: pointer = nil
    defer:
      if idxRaw != nil: dealloc(idxRaw)
    var idxP: ptr UncheckedArray[int]
    if rank <= 64:
      idxP = cast[ptr UncheckedArray[int]](addr idxStack[0])
    else:
      idxRaw = alloc(rank * sizeof(int))
      idxP = cast[ptr UncheckedArray[int]](idxRaw)
    var aBatchOff = 0
    var bBatchOff = 0
    for bi in 0 ..< batchCount:
      aOffsP[bi] = aBatchOff * aSize
      bOffsP[bi] = bBatchOff * bSize
      for ax in countdown(rank - 1, 0):
        inc idxP[ax]
        aBatchOff += aStr[ax]
        bBatchOff += bStr[ax]
        if idxP[ax] < outBatch[ax]: break
        let over = idxP[ax]
        idxP[ax] = 0
        aBatchOff -= over * aStr[ax]
        bBatchOff -= over * bStr[ax]

  when T is float32:
    let ap = cast[ptr UncheckedArray[float32]](addr a.data[0])
    let bp = cast[ptr UncheckedArray[float32]](addr b.data[0])
    let op32 = cast[ptr UncheckedArray[float32]](addr outp.data[0])
    block mmBody:
      when defined(macosx) and not defined(tractNoAmx):
        block amxPath:
          if M == 1 or N == 1:
            if batchCount > 1 and amxAvailable() and nt > 1 and perMatrixMacs >= 65_536:
              var job = AmxBatchJob(ap: ap, bp: bp, op: op32,
                                    aOffs: aOffsP,
                                    bOffs: bOffsP,
                                    M: M, N: N, K: K, oSize: oSize, batchCount: batchCount,
                                    alpha: 1.0'f32)
              parallelFor(batchChunks, amxBatchGemvChunk, addr job)
            else:
              for bi in 0 ..< batchCount:
                if N == 1:
                  amxSgemvRowMajor(M, K, addr ap[aOffsP[bi]], addr bp[bOffsP[bi]],
                                   addr op32[bi * oSize], false)
                else:
                  amxSgemvRowMajor(K, N, addr bp[bOffsP[bi]], addr ap[aOffsP[bi]],
                                   addr op32[bi * oSize], true)
            break amxPath
          if batchCount > 1 and amxAvailable() and nt > 1 and perMatrixMacs >= 131_072:
            var job = AmxBatchJob(ap: ap, bp: bp, op: op32,
                                  aOffs: aOffsP,
                                  bOffs: bOffsP,
                                  M: M, N: N, K: K, oSize: oSize, batchCount: batchCount,
                                  alpha: alpha)
            parallelFor(batchChunks, amxBatchGemmChunk, addr job)
          else:
            for bi in 0 ..< batchCount:
              amxSgemmRowMajor(M, N, K, addr ap[aOffsP[bi]], addr bp[bOffsP[bi]],
                               addr op32[bi * oSize], false, false, alpha)
          break mmBody
      when not defined(tractNoBlas):
        if systemBlasAvailable():
          sysblas.sysBlasPrepareMainThread(nt)
          if (M == 1 or N == 1) and systemSgemvAvailable():
            if batchCount > 1 and nt > 1 and sysblas.sysBlasHasThreadControl() and perMatrixMacs >= 65_536:
              var job = SysBatchJob(ap: ap, bp: bp, op: op32,
                                    aOffs: aOffsP,
                                    bOffs: bOffsP,
                                    M: M, N: N, K: K, oSize: oSize, batchCount: batchCount)
              let tok = sysblas.sysBlasBeginParallel()
              parallelFor(batchChunks, sysBatchGemvChunk, addr job)
              sysblas.sysBlasEndParallel(tok)
            else:
              for bi in 0 ..< batchCount:
                if N == 1:
                  sysblas.sysSgemvRowMajor(M, K, addr ap[aOffsP[bi]], addr bp[bOffsP[bi]],
                                           addr op32[bi * oSize], false)
                else:
                  sysblas.sysSgemvRowMajor(K, N, addr bp[bOffsP[bi]], addr ap[aOffsP[bi]],
                                           addr op32[bi * oSize], true)
          elif M != 1 and N != 1:
            if batchCount > 1 and nt > 1 and sysblas.sysBlasHasThreadControl() and perMatrixMacs >= 131_072:
              var job = SysBatchJob(ap: ap, bp: bp, op: op32,
                                    aOffs: aOffsP,
                                    bOffs: bOffsP,
                                    M: M, N: N, K: K, oSize: oSize, batchCount: batchCount,
                                    alpha: alpha)
              let tok = sysblas.sysBlasBeginParallel()
              parallelFor(batchChunks, sysBatchGemmChunk, addr job)
              sysblas.sysBlasEndParallel(tok)
            else:
              for bi in 0 ..< batchCount:
                sysblas.sysSgemmRowMajor(M, N, K, addr ap[aOffsP[bi]], addr bp[bOffsP[bi]],
                                         addr op32[bi * oSize], false, false, alpha)
          else:
            # sgemv unavailable: fall back to sgemm for vector cases.
            for bi in 0 ..< batchCount:
              sysblas.sysSgemmRowMajor(M, N, K, addr ap[aOffsP[bi]], addr bp[bOffsP[bi]],
                                       addr op32[bi * oSize])
          break mmBody
      # Pure-Nim float32 fallback (no AMX and no BLAS, or BLAS disabled).
      if M == 1 or N == 1:
        var gj = PureGemvJob(ap: ap, bp: bp, dp: op32,
                             aOffs: aOffsP,
                             bOffs: bOffsP,
                             M: M, N: N, K: K, oSize: oSize, batchCount: batchCount)
        runPureGemvF32(gj, totalMacs)
      else:
        let unitsPerBatch = ((N + 255) div 256) * ((M + 3) div 4)
        var pj = PureGemmJob(ap: ap, bp: bp, dp: op32,
                             aOffs: aOffsP,
                             bOffs: bOffsP,
                             M: M, N: N, K: K, aStrideM: K, aStrideK: 1,
                             blocksPerBatch: unitsPerBatch,
                             totalUnits: batchCount * unitsPerBatch,
                             alpha: alpha, bias: nil, act: 0'u8)
        runPureGemmF32(pj, totalMacs)
    if (M == 1 or N == 1) and alpha != 1.0'f32:
      let nVec = batchCount * oSize
      for i in 0 ..< nVec: op32[i] = op32[i] * alpha
  else:
    let apT = cast[ptr UncheckedArray[T]](addr a.data[0])
    let bpT = cast[ptr UncheckedArray[T]](addr b.data[0])
    let opT = cast[ptr UncheckedArray[T]](addr outp.data[0])
    if batchCount > 1 and nt > 1 and totalMacs >= 131_072:
      var job = GenericBatchJob(ap: apT, bp: bpT, dp: opT,
                                aOffs: aOffsP,
                                bOffs: bOffsP,
                                M: M, N: N, K: K, oSize: oSize, batchCount: batchCount)
      parallelFor(batchChunks, genericBatchChunk[T], addr job)
    else:
      for bi in 0 ..< batchCount:
        matMul2DKernel[T](apT, bpT, opT, aOffsP[bi], bOffsP[bi], bi * oSize, M, N, K)
    if alpha != 1.0'f32:
      for i in 0 ..< batchCount * oSize: opT[i] = opT[i] * T(alpha)

proc evalMatMul*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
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
  var outp = prepareOutputTensor(if outDt == dt: dst else: nil, dt, outDims)  # every element written by matMulAll
  # reshape inputs to contiguous 2D-friendly layout (already contiguous)
  withNumericType(dt):
    matMulAll[Elem](a, b, outp, M, N, K, aWasVec, bWasVec, float32(op.alpha))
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

type TransposeBJob = object
  src, dst: ptr UncheckedArray[float32]
  K, N: int  # src is stored [N, K]; dst receives [K, N]

proc transposeBChunk(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr TransposeBJob](arg)
  let kBlocks = (j.K + 31) div 32
  let b0 = (chunk * kBlocks) div nChunks
  let b1 = ((chunk + 1) * kBlocks) div nChunks
  for kb in b0 ..< b1:
    let kEnd = min(j.K, kb * 32 + 32)
    for nb in 0 ..< (j.N + 31) div 32:
      let nEnd = min(j.N, nb * 32 + 32)
      for k in kb * 32 ..< kEnd:
        for n in nb * 32 ..< nEnd:
          j.dst[k * j.N + n] = j.src[n * j.K + k]

proc evalGemm*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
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
  var outp = prepareOutputTensor(if outDt == dt: dst else: nil, dt, outDims)  # every element written by GEMM/pure-Nim path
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
    var scaledBias: seq[float32] = @[]
    var sbPtr: ptr UncheckedArray[float32] = nil
    if applyC and biasColVec and N > 0:
      scaledBias = newSeq[float32](N)
      if c.numel == 1:
        for j in 0 ..< N: scaledBias[j] = float32(beta) * cp[0]
      else:
        for j in 0 ..< N: scaledBias[j] = float32(beta) * cp[j]
      sbPtr = cast[ptr UncheckedArray[float32]](addr scaledBias[0])

    var computedByBlas = false
    when defined(macosx) and not defined(tractNoAmx):
      for bi in 0 ..< batchCount:
        amxSgemmRowMajor(M, N, K, addr ap[bi * aMatElems], bp, addr dp[bi * M * N],
                         op.transA, op.transB, float32(alpha), 0.0'f32)
      computedByBlas = true
    when not defined(tractNoBlas):
      if not computedByBlas and systemBlasAvailable():
        sysblas.sysBlasPrepareMainThread(threadCount())
        for bi in 0 ..< batchCount:
          sysblas.sysSgemmRowMajor(M, N, K, addr ap[bi * aMatElems], bp,
                                   addr dp[bi * M * N], op.transA, op.transB,
                                   float32(alpha), 0.0'f32)
        computedByBlas = true

    if computedByBlas:
      if biasColVec or not applyC:
        var ejob = GemmEpiJob(dp: dp, bias: (if applyC: sbPtr else: nil),
                              totalRows: batchCount * M, N: N, act: op.fusedAct)
        if ejob.bias != nil or ejob.act == 3'u8:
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

    # Pure-Nim f32 Gemm: parallel 4x16 SIMD tiles with fused bias/GELU epilogue.
    var packedB: seq[float32] = @[]
    var bUse = bp
    if op.transB:
      packedB = newSeq[float32](K * N)
      let dstB = cast[ptr UncheckedArray[float32]](addr packedB[0])
      var tjob = TransposeBJob(src: bp, dst: dstB, K: K, N: N)
      if K * N >= 131_072 and threadCount() > 1:
        parallelFor(min((K + 31) div 32, threadCount()), transposeBChunk, addr tjob)
      else:
        transposeBChunk(addr tjob, 0, 1)
      bUse = dstB
    var aOffsStack, bOffsStack: array[64, int]
    var aHeapRaw, bHeapRaw: pointer = nil
    defer:
      if aHeapRaw != nil: dealloc(aHeapRaw)
      if bHeapRaw != nil: dealloc(bHeapRaw)
    var aOffsP: ptr UncheckedArray[int]
    var bOffsP: ptr UncheckedArray[int]
    if batchCount <= 64:
      aOffsP = cast[ptr UncheckedArray[int]](addr aOffsStack[0])
      bOffsP = cast[ptr UncheckedArray[int]](addr bOffsStack[0])
    else:
      aHeapRaw = alloc(batchCount * sizeof(int))
      bHeapRaw = alloc(batchCount * sizeof(int))
      aOffsP = cast[ptr UncheckedArray[int]](aHeapRaw)
      bOffsP = cast[ptr UncheckedArray[int]](bHeapRaw)
    for bi in 0 ..< batchCount: aOffsP[bi] = bi * aMatElems
    for bi in 0 ..< batchCount: bOffsP[bi] = 0
    let unitsPerBatch = ((N + 255) div 256) * ((M + 3) div 4)
    var pj = PureGemmJob(
      ap: ap, bp: bUse, dp: dp,
      aOffs: aOffsP,
      bOffs: bOffsP,
      M: M, N: N, K: K,
      aStrideM: (if op.transA: 1 else: K),
      aStrideK: (if op.transA: M else: 1),
      blocksPerBatch: unitsPerBatch,
      totalUnits: batchCount * unitsPerBatch,
      alpha: float32(alpha),
      bias: (if applyC and biasColVec: sbPtr else: nil),
      act: (if applyC and not biasColVec: 0'u8 else: op.fusedAct))
    runPureGemmF32(pj, int64(M) * int64(N) * int64(K) * int64(batchCount))
    if applyC and not biasColVec:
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