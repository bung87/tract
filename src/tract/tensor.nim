## Runtime tensors: a typed, dense, row-major n-dimensional array.
##
## Mirrors tract's `Tensor`: cheap-to-pass reference semantics, runtime dtype.
import errors, dtype

type
  Tensor* = ref object
    dtype*: DType
    shape*: seq[int]
    dataBytes: seq[byte]   ## owned raw little-endian element storage
    viewOwner: Tensor      ## non-nil for zero-copy views: owner of dataBytes

proc data*(t: Tensor): var seq[byte] {.inline.} =
  ## Raw element byte storage (owned by this tensor or its view owner).
  if t.viewOwner != nil:
    return t.viewOwner.dataBytes
  return t.dataBytes

proc shapeNumel*(shape: openArray[int]): int =
  result = 1
  for d in shape:
    check(d >= 0, "negative dimension in shape: " & $d)
    result *= d

proc numel*(t: Tensor): int =
  shapeNumel(t.shape)

proc rank*(t: Tensor): int = t.shape.len

proc elemSize*(t: Tensor): int = dtypeSize(t.dtype)

proc byteSize*(t: Tensor): int = numel(t) * dtypeSize(t.dtype)

proc newTensorView*(t: Tensor, shape: openArray[int]): Tensor =
  ## Zero-copy dense view of `t` with a reshaped `shape` (same element count and
  ## row-major element order). The view keeps the backing storage alive.
  check(t != nil, "cannot create a view of a nil tensor")
  check(shapeNumel(shape) == t.numel, "view shape changes element count")
  result = Tensor(dtype: t.dtype, shape: @shape)
  result.viewOwner = (if t.viewOwner != nil: t.viewOwner else: t)

proc rawPtr*(t: Tensor): pointer =
  if t.data.len == 0: nil else: addr t.data[0]

proc dataPtr*[T](t: Tensor): ptr UncheckedArray[T] =
  check(t.dtype == dtypeOf(T),
        "tensor dtype mismatch: expected " & $dtypeOf(T) & ", got " & $t.dtype)
  if t.data.len == 0: nil
  else: cast[ptr UncheckedArray[T]](addr t.data[0])

proc newTensor*(dtype: DType, shape: openArray[int], data: openArray[byte]): Tensor =
  ## Build a tensor taking ownership of a copy of `data`.
  let n = shapeNumel(shape)
  let need = n * dtypeSize(dtype)
  check(data.len == need,
        "tensor data size mismatch: shape " & $shape & " dtype " & $dtype &
        " needs " & $need & " bytes, got " & $data.len)
  result = Tensor(dtype: dtype, shape: @shape)
  if need > 0:
    result.data = newSeqUninit[byte](need)
    copyMem(addr result.data[0], unsafeAddr data[0], need)

proc fromRawBytes*(dtype: DType, shape: openArray[int], data: openArray[byte]): Tensor =
  newTensor(dtype, shape, data)

proc fromBytes*(dtype: DType, shape: openArray[int], data: openArray[byte]): Tensor =
  newTensor(dtype, shape, data)

proc newTensorZeroed*(dtype: DType, shape: openArray[int]): Tensor =
  let n = shapeNumel(shape) * dtypeSize(dtype)
  result = Tensor(dtype: dtype, shape: @shape)
  when defined(gcOrc) or defined(gcArc):
    result.data = newSeqUninit[byte](n)
    if n > 0:
      zeroMem(addr result.data[0], n)
  else:
    result.data = newSeq[byte](n)

proc newTensorRaw*(dtype: DType, shape: openArray[int]): Tensor =
  ## Allocation without any initialisation, even in safe builds. Only for
  ## kernels that are guaranteed to overwrite every output element before it
  ## is read (e.g. convolution and pooling).
  result = Tensor(dtype: dtype, shape: @shape)
  result.data = newSeqUninit[byte](shapeNumel(shape) * dtypeSize(dtype))

proc prepareOutputTensor*(dst: Tensor, dtype: DType, shape: openArray[int]): Tensor =
  ## Internal kernel helper: reuse caller-supplied storage when dtype, shape and
  ## capacity match; otherwise allocate an uninitialized output tensor.
  if dst != nil and dst.dtype == dtype and dst.shape.len == shape.len and
     dst.data.len >= shapeNumel(shape) * dtypeSize(dtype):
    var matches = true
    for i in 0 ..< shape.len:
      if dst.shape[i] != shape[i]:
        matches = false
        break
    if matches:
      return dst
  newTensorRaw(dtype, shape)

proc newTensorUninit*(dtype: DType, shape: openArray[int]): Tensor =
  ## Caller must fill every byte before reading. Elements start zeroed for
  ## safety unless `-d:tractUnsafeUninit` is defined.
  when defined(tractUnsafeUninit):
    result = Tensor(dtype: dtype, shape: @shape)
    result.data = newSeqUninit[byte](shapeNumel(shape) * dtypeSize(dtype))
  else:
    result = newTensorZeroed(dtype, shape)

proc fromSlice*[T](shape: openArray[int], data: openArray[T]): Tensor =
  ## Create a tensor from a slice of values, `T` determining the dtype.
  let n = shapeNumel(shape)
  check(n == data.len,
        "tensor data size mismatch: shape " & $shape & " needs " & $n &
        " elements, got " & $data.len)
  let esz = sizeof(T)
  check(esz == dtypeSize(dtypeOf(T)), "unexpected element size for " & $dtypeOf(T))
  result = Tensor(dtype: dtypeOf(T), shape: @shape)
  if n > 0:
    result.data = newSeqUninit[byte](n * esz)
    copyMem(addr result.data[0], unsafeAddr data[0], n * esz)

proc tensor*[T](shape: openArray[int], data: openArray[T]): Tensor =
  ## Alias for `fromSlice`.
  fromSlice(shape, data)

proc scalar*[T](v: T): Tensor =
  ## Rank-0 tensor holding a single value.
  let shape: seq[int] = @[]
  fromSlice(shape, @[v])

proc zeros*[T](shape: openArray[int]): Tensor =
  newTensorZeroed(dtypeOf(T), shape)

proc zeros*(dtype: DType, shape: openArray[int]): Tensor =
  newTensorZeroed(dtype, shape)

proc full*(dtype: DType, shape: openArray[int], value: float64): Tensor =
  result = newTensorZeroed(dtype, shape)
  let n = result.numel
  let raw = fromF64(dtype, value)
  let esz = dtypeSize(dtype)
  if n > 0:
    if esz == 8:
      let p = cast[ptr UncheckedArray[uint64]](addr result.data[0])
      for i in 0..<n: p[i] = raw
    elif esz == 4:
      let p = cast[ptr UncheckedArray[uint32]](addr result.data[0])
      for i in 0..<n: p[i] = uint32(raw)
    elif esz == 2:
      let p = cast[ptr UncheckedArray[uint16]](addr result.data[0])
      for i in 0..<n: p[i] = uint16(raw)
    else:
      for i in 0..<n: result.data[i] = byte(raw and 0xFF)

proc full*[T](shape: openArray[int], value: T): Tensor =
  result = newTensorZeroed(dtypeOf(T), shape)
  let n = result.numel
  if n > 0:
    let p = cast[ptr UncheckedArray[T]](addr result.data[0])
    for i in 0..<n: p[i] = value

proc ones*(dtype: DType, shape: openArray[int]): Tensor =
  full(dtype, shape, 1.0)

proc toSeq*[T](t: Tensor): seq[T] =
  ## Copy element values out of a tensor. Requires matching dtype.
  check(t.dtype == dtypeOf(T),
        "tensor dtype mismatch: expected " & $dtypeOf(T) & ", got " & $t.dtype)
  result = newSeq[T](t.numel)
  if result.len > 0:
    copyMem(addr result[0], addr t.data[0], result.len * sizeof(T))

proc toFloats*(t: Tensor): seq[float64] =
  ## Convert any tensor to float64 values (element order is row-major).
  let n = t.numel
  result = newSeq[float64](n)
  let dt = t.dtype
  if n == 0: return
  case dt
  of dtF32:
    let p = cast[ptr UncheckedArray[float32]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtF64:
    let p = cast[ptr UncheckedArray[float64]](addr t.data[0])
    for i in 0..<n: result[i] = p[i]
  of dtF16:
    let p = cast[ptr UncheckedArray[uint16]](addr t.data[0])
    for i in 0..<n: result[i] = float64(f16ToF32(p[i]))
  of dtBF16:
    let p = cast[ptr UncheckedArray[uint16]](addr t.data[0])
    for i in 0..<n: result[i] = float64(bf16ToF32(p[i]))
  of dtBool:
    let p = cast[ptr UncheckedArray[uint8]](addr t.data[0])
    for i in 0..<n: result[i] = (if p[i] != 0: 1.0 else: 0.0)
  of dtU8:
    let p = cast[ptr UncheckedArray[uint8]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtU16:
    let p = cast[ptr UncheckedArray[uint16]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtU32:
    let p = cast[ptr UncheckedArray[uint32]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtU64:
    let p = cast[ptr UncheckedArray[uint64]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtI8:
    let p = cast[ptr UncheckedArray[int8]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtI16:
    let p = cast[ptr UncheckedArray[int16]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtI32:
    let p = cast[ptr UncheckedArray[int32]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])
  of dtI64:
    let p = cast[ptr UncheckedArray[int64]](addr t.data[0])
    for i in 0..<n: result[i] = float64(p[i])

proc toF32*(t: Tensor): seq[float32] =
  ## Convenience for the most common case.
  if t.dtype == dtF32:
    return toSeq[float32](t)
  let f = t.toFloats()
  result = newSeq[float32](f.len)
  for i in 0..<f.len: result[i] = float32(f[i])

proc convertTo*(t: Tensor, to: DType): Tensor =
  ## Element-wise dtype conversion. Returns `t` itself when dtypes match.
  if t.dtype == to: return t
  let n = t.numel
  result = newTensorZeroed(to, t.shape)
  if n == 0: return
  let src = t.dtype
  # Fast paths for the most common conversions
  if src == dtF32 and to == dtF64:
    let sp = cast[ptr UncheckedArray[float32]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[float64]](addr result.data[0])
    for i in 0..<n: dp[i] = float64(sp[i])
    return
  if src == dtF64 and to == dtF32:
    let sp = cast[ptr UncheckedArray[float64]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr result.data[0])
    for i in 0..<n: dp[i] = float32(sp[i])
    return
  if src == dtF32 and to == dtF16:
    let sp = cast[ptr UncheckedArray[float32]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[uint16]](addr result.data[0])
    for i in 0..<n: dp[i] = f32ToF16(sp[i])
    return
  if src == dtF16 and to == dtF32:
    let sp = cast[ptr UncheckedArray[uint16]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr result.data[0])
    for i in 0..<n: dp[i] = f16ToF32(sp[i])
    return
  if src == dtF32 and to == dtBF16:
    let sp = cast[ptr UncheckedArray[float32]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[uint16]](addr result.data[0])
    for i in 0..<n: dp[i] = f32ToBf16(sp[i])
    return
  if src == dtBF16 and to == dtF32:
    let sp = cast[ptr UncheckedArray[uint16]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr result.data[0])
    for i in 0..<n: dp[i] = bf16ToF32(sp[i])
    return
  if src == dtF32 and to == dtI64:
    let sp = cast[ptr UncheckedArray[float32]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[int64]](addr result.data[0])
    for i in 0..<n: dp[i] = int64(sp[i])
    return
  if src == dtF32 and to == dtI32:
    let sp = cast[ptr UncheckedArray[float32]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[int32]](addr result.data[0])
    for i in 0..<n: dp[i] = int32(sp[i])
    return
  if src == dtI64 and to == dtI32:
    let sp = cast[ptr UncheckedArray[int64]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[int32]](addr result.data[0])
    for i in 0..<n: dp[i] = int32(sp[i])
    return
  if src == dtI32 and to == dtI64:
    let sp = cast[ptr UncheckedArray[int32]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[int64]](addr result.data[0])
    for i in 0..<n: dp[i] = int64(sp[i])
    return
  if src == dtI64 and to == dtF32:
    let sp = cast[ptr UncheckedArray[int64]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr result.data[0])
    for i in 0..<n: dp[i] = float32(sp[i])
    return
  if src == dtI32 and to == dtF32:
    let sp = cast[ptr UncheckedArray[int32]](addr t.data[0])
    let dp = cast[ptr UncheckedArray[float32]](addr result.data[0])
    for i in 0..<n: dp[i] = float32(sp[i])
    return
  if src == dtI64 and to == dtBool:
    let sp = cast[ptr UncheckedArray[int64]](addr t.data[0])
    for i in 0..<n: result.data[i] = (if sp[i] != 0: 1'u8 else: 0'u8)
    return
  if src == dtF32 and to == dtBool:
    let sp = cast[ptr UncheckedArray[float32]](addr t.data[0])
    for i in 0..<n: result.data[i] = (if sp[i] != 0.0'f32: 1'u8 else: 0'u8)
    return
  if src == dtBool and to == dtF32:
    let dp = cast[ptr UncheckedArray[float32]](addr result.data[0])
    for i in 0..<n: dp[i] = (if t.data[i] != 0: 1.0'f32 else: 0.0'f32)
    return
  # Generic path
  let sd = src
  let ssz = dtypeSize(sd)
  for i in 0..<n:
    var raw: uint64 = 0
    if i * ssz <= t.data.len - ssz:
      copyMem(addr raw, addr t.data[i * ssz], ssz)
    let v = toF64(sd, raw)
    let outRaw = fromF64(to, v)
    let dsz = dtypeSize(to)
    copyMem(addr result.data[i * dsz], addr outRaw, dsz)

proc `==`*(a, b: Tensor): bool =
  if a.isNil or b.isNil: return a.isNil and b.isNil
  if a.dtype != b.dtype or a.shape != b.shape: return false
  if a.data.len != b.data.len: return false
  for i in 0..<a.data.len:
    if a.data[i] != b.data[i]: return false
  true

proc allClose*(a, b: Tensor, atol = 1e-5'f64, rtol = 1e-5'f64): bool =
  ## Floating point tolerant comparison (also useful for tests).
  if a.dtype != b.dtype or a.shape != b.shape: return false
  if a.dtype.isFloat:
    let x = a.toFloats()
    let y = b.toFloats()
    for i in 0..<x.len:
      let diff = abs(x[i] - y[i])
      if diff > atol + rtol * abs(y[i]):
        return false
    return true
  else:
    return a == b

proc stridesFor*(shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  var s = 1
  for i in countdown(shape.len - 1, 0):
    result[i] = s
    s *= shape[i]

proc strides*(t: Tensor): seq[int] = stridesFor(t.shape)

proc reshape*(t: Tensor, shape: openArray[int]): Tensor =
  ## Returns a tensor with the same data in a new shape. One dimension may be
  ## `-1`, in which case it is inferred.
  var outShape = newSeq[int](shape.len)
  var known = 1
  var inferIdx = -1
  for i, d in shape:
    if d < 0:
      check(d == -1 and inferIdx < 0, "invalid reshape target: " & $shape)
      inferIdx = i
    else:
      outShape[i] = d
      known *= d
  let n = t.numel
  if inferIdx >= 0:
    check(known > 0 and n mod known == 0, "cannot infer reshape dimension for target " & $shape)
    outShape[inferIdx] = n div known
  check(shapeNumel(outShape) == n, "reshape changes element count: " & $t.shape & " -> " & $shape)
  result = Tensor(dtype: t.dtype, shape: outShape)
  if t.data.len > 0:
    result.data = newSeqUninit[byte](t.data.len)
    copyMem(addr result.data[0], unsafeAddr t.data[0], t.data.len)

proc flatten*(t: Tensor): Tensor =
  reshape(t, [t.numel])

proc `[]`*[T](t: Tensor, i: int): T =
  check(t.dtype == dtypeOf(T), "tensor dtype mismatch: expected " & $dtypeOf(T) & ", got " & $t.dtype)
  let n = t.numel
  check(i >= 0 and i < n, "tensor index out of bounds: " & $i & " (size " & $n & ")")
  let p = cast[ptr UncheckedArray[T]](addr t.data[0])
  p[i]

proc `[]=`*[T](t: Tensor, i: int, v: T) =
  check(t.dtype == dtypeOf(T), "tensor dtype mismatch: expected " & $dtypeOf(T) & ", got " & $t.dtype)
  let n = t.numel
  check(i >= 0 and i < n, "tensor index out of bounds: " & $i & " (size " & $n & ")")
  let p = cast[ptr UncheckedArray[T]](addr t.data[0])
  p[i] = v

proc flatIndex*(t: Tensor, indices: openArray[int]): int =
  check(indices.len == t.shape.len, "tensor rank mismatch: got " & $indices.len & " indices, rank " & $t.shape.len)
  var off = 0
  for i in 0..<indices.len:
    check(indices[i] >= 0 and indices[i] < t.shape[i],
          "tensor index out of bounds at axis " & $i & ": " & $indices[i])
    off = off * t.shape[i] + indices[i]
  off

proc at*[T](t: Tensor, indices: openArray[int]): T =
  let off = flatIndex(t, indices)
  let p = dataPtr[T](t)
  p[off]

proc fillSlot*(t: Tensor, offset: int, value: uint64) =
  ## Write a raw value (as produced by `fromF64`) at element `offset`.
  let esz = dtypeSize(t.dtype)
  let n = t.numel
  check(offset >= 0 and offset < n, "element offset out of bounds")
  copyMem(addr t.data[offset * esz], unsafeAddr value, esz)

proc getRawVal*(t: Tensor, offset: int): uint64 =
  let esz = dtypeSize(t.dtype)
  let n = t.numel
  check(offset >= 0 and offset < n, "element offset out of bounds")
  result = 0
  copyMem(addr result, addr t.data[offset * esz], esz)

proc dim*(t: Tensor, axis: int): int =
  let a = if axis < 0: axis + t.shape.len else: axis
  check(a >= 0 and a < t.shape.len, "axis out of range: " & $axis)
  t.shape[a]

# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

proc fmtElem(dt: DType, raw: uint64): string =
  case dt
  of dtF32: $cast[float32](uint32(raw))
  of dtF64: $cast[float64](raw)
  of dtF16: $f16ToF32(uint16(raw))
  of dtBF16: $bf16ToF32(uint16(raw))
  of dtBool: (if raw != 0: "true" else: "false")
  of dtI8: $cast[int8](uint8(raw))
  of dtI16: $cast[int16](uint16(raw))
  of dtI32: $cast[int32](uint32(raw))
  of dtI64: $cast[int64](raw)
  of dtU8, dtU16, dtU32, dtU64: $raw

proc fmtRec(t: Tensor, axis, base: int, strides: seq[int], budget: var int): string =
  if axis == t.shape.len:
    dec budget
    if budget < -8: return "..."
    let esz = dtypeSize(t.dtype)
    var raw: uint64 = 0
    copyMem(addr raw, addr t.data[base * esz], esz)
    return fmtElem(t.dtype, raw)
  result = "["
  for i in 0..<t.shape[axis]:
    if i > 0: result.add(", ")
    if budget < -8:
      result.add("...")
      break
    result.add fmtRec(t, axis + 1, base + i * strides[axis], strides, budget)
  result.add "]"

proc `$`*(t: Tensor): string =
  if t.isNil: return "Tensor(nil)"
  let prefix = "Tensor<" & $t.dtype & ">" & $t.shape
  if t.numel == 0:
    return prefix & "[]"
  var budget = 24
  let body = fmtRec(t, 0, 0, stridesFor(t.shape), budget)
  if t.shape.len == 0: prefix & " " & body else: prefix & " " & body
