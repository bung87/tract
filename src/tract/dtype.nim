## Element types supported by tensors, mirroring `tract`'s `DatumType`.
import std/strutils
import errors

type
  DType* = enum
    dtBool = "bool"
    dtU8 = "u8"
    dtU16 = "u16"
    dtU32 = "u32"
    dtU64 = "u64"
    dtI8 = "i8"
    dtI16 = "i16"
    dtI32 = "i32"
    dtI64 = "i64"
    dtF16 = "f16"
    dtBF16 = "bf16"
    dtF32 = "f32"
    dtF64 = "f64"

const AllDTypes* = {dtBool, dtU8, dtU16, dtU32, dtU64, dtI8, dtI16, dtI32, dtI64,
                    dtF16, dtBF16, dtF32, dtF64}

proc dtypeSize*(dt: DType): int =
  case dt
  of dtBool, dtU8, dtI8: 1
  of dtU16, dtI16, dtF16, dtBF16: 2
  of dtU32, dtI32, dtF32: 4
  of dtU64, dtI64, dtF64: 8

proc isFloat*(dt: DType): bool =
  dt in {dtF16, dtBF16, dtF32, dtF64}

proc isSigned*(dt: DType): bool =
  dt in {dtI8, dtI16, dtI32, dtI64}

proc isUnsigned*(dt: DType): bool =
  dt in {dtU8, dtU16, dtU32, dtU64}

proc isInt*(dt: DType): bool =
  dt.isSigned or dt.isUnsigned

proc isBool*(dt: DType): bool =
  dt == dtBool

proc parseDType*(s: string): DType =
  let t = s.strip.toLowerAscii
  case t
  of "bool": dtBool
  of "u8", "uint8": dtU8
  of "u16", "uint16": dtU16
  of "u32", "uint32": dtU32
  of "u64", "uint64": dtU64
  of "i8", "int8": dtI8
  of "i16", "int16": dtI16
  of "i32", "int32": dtI32
  of "i64", "int64": dtI64
  of "f16", "float16", "half": dtF16
  of "bf16", "bfloat16": dtBF16
  of "f32", "float32", "float": dtF32
  of "f64", "float64", "double": dtF64
  else:
    tractError("unknown datum type: " & s)

proc dtypeOf*[T](t: typedesc[T]): DType {.compileTime.} =
  when T is bool: dtBool
  elif T is uint8: dtU8
  elif T is uint16: dtU16
  elif T is uint32: dtU32
  elif T is uint64: dtU64
  elif T is int8: dtI8
  elif T is int16: dtI16
  elif T is int32: dtI32
  elif T is int64: dtI64
  elif T is float32: dtF32
  elif T is float64: dtF64
  else:
    {.error: "unsupported tensor element type".}

proc dtypeRank(dt: DType): int =
  ## Total order used for type promotion.
  case dt
  of dtBool: 0
  of dtU8: 1
  of dtI8: 2
  of dtU16: 3
  of dtI16: 4
  of dtU32: 5
  of dtI32: 6
  of dtU64: 7
  of dtI64: 8
  of dtF16: 9
  of dtBF16: 10
  of dtF32: 11
  of dtF64: 12

proc promoteDTypes*(a, b: DType): DType =
  ## Common type for mixed-dtype arithmetic (NumPy-like).
  if a == b: return a
  if a.isFloat and b.isFloat:
    return if dtypeRank(a) > dtypeRank(b): a else: b
  if a.isFloat: return a
  if b.isFloat: return b
  if a == dtBool: return b
  if b == dtBool: return a
  if a.isSigned != b.isSigned:
    # signed wins if it can represent the unsigned type, else widen
    let sd = if a.isSigned: a else: b
    let ud = if a.isSigned: b else: a
    if dtypeSize(sd) > dtypeSize(ud): return sd
    if dtypeSize(ud) >= 8: return (if ud == dtU64: dtF64 else: dtI64)
    return case dtypeSize(sd)
      of 1: dtI16
      of 2: dtI32
      else: dtI64
  return if dtypeRank(a) > dtypeRank(b): a else: b

# ---------------------------------------------------------------------------
# IEEE 754 half / bfloat16 conversions
# ---------------------------------------------------------------------------

proc f16ToF32*(h: uint16): float32 =
  let sign = uint32(h and 0x8000'u16) shl 16
  let exp = (h shr 10) and 0x1F'u16
  let mant = uint32(h and 0x3FF'u16)
  var bits: uint32
  if exp == 0:
    if mant == 0:
      bits = sign
    else:
      var e = 113'u32
      var m = mant
      while (m and 0x400'u32) == 0:
        m = m shl 1
        e -= 1
      bits = sign or (e shl 23) or ((m and 0x3FF'u32) shl 13)
  elif exp == 31:
    bits = sign or 0x7F800000'u32 or (mant shl 13)
  else:
    bits = sign or ((uint32(exp) + 112'u32) shl 23) or (mant shl 13)
  cast[float32](bits)

proc f32ToF16*(f: float32): uint16 =
  let bits = cast[uint32](f)
  let sign = uint16((bits shr 16) and 0x8000'u32)
  let exp = int((bits shr 23) and 0xFF'u32)
  let mant = bits and 0x7FFFFF'u32
  if exp == 255:
    if mant == 0:
      return sign or 0x7C00'u16
    var nanM = mant shr 13
    if nanM == 0: nanM = 1
    return sign or 0x7C00'u16 or uint16(nanM)
  var newExp = exp - 127 + 15
  if newExp >= 31:
    return sign or 0x7C00'u16
  if newExp <= 0:
    if newExp < -10:
      return sign
    var m = mant or 0x800000'u32
    let shift = 14 - newExp
    let half = 1'u32 shl (shift - 1)
    let rem = m and ((1'u32 shl shift) - 1)
    var q = m shr shift
    if rem > half or (rem == half and (q and 1'u32) == 1):
      q += 1
    return sign or uint16(q)
  var m10 = mant shr 13
  let rem = mant and 0x1FFF'u32
  if rem > 0x1000'u32 or (rem == 0x1000'u32 and (m10 and 1'u32) == 1):
    m10 += 1
    if m10 == 0x400'u32:
      m10 = 0
      newExp += 1
      if newExp >= 31:
        return sign or 0x7C00'u16
  sign or uint16(newExp shl 10) or uint16(m10)

proc bf16ToF32*(h: uint16): float32 =
  cast[float32](uint32(h) shl 16)

proc f32ToBf16*(f: float32): uint16 =
  let bits = cast[uint32](f)
  if (bits and 0x7FFFFFFF'u32) > 0x7F800000'u32:
    # NaN: keep quiet bit
    return uint16((bits shr 16) or 0x0040'u32)
  let rounding = 0x7FFF'u32 + ((bits shr 16) and 1'u32)
  uint16((bits + rounding) shr 16)

# ---------------------------------------------------------------------------
# Conversions between raw element storage (u16 for 16-bit floats, etc.)
# ---------------------------------------------------------------------------

proc toF64*(dt: DType, raw: uint64): float64 =
  ## Interpret `raw` as a value of `dt` and convert to float64.
  case dt
  of dtBool: (if raw != 0: 1.0 else: 0.0)
  of dtU8, dtU16, dtU32, dtU64: float64(raw)
  of dtI8: float64(cast[int8](uint8(raw)))
  of dtI16: float64(cast[int16](uint16(raw)))
  of dtI32: float64(cast[int32](uint32(raw)))
  of dtI64: float64(cast[int64](raw))
  of dtF16: float64(f16ToF32(uint16(raw)))
  of dtBF16: float64(bf16ToF32(uint16(raw)))
  of dtF32: float64(cast[float32](uint32(raw)))
  of dtF64: cast[float64](raw)

proc fromF64*(dt: DType, v: float64): uint64 =
  ## Convert a float64 into the raw in-memory representation of `dt`.
  case dt
  of dtBool: (if v != 0.0: 1'u64 else: 0'u64)
  of dtU8: uint64(uint8(clamp(v, 0.0, 255.0).int))
  of dtU16: uint64(uint16(clamp(v, 0.0, 65535.0).int))
  of dtU32: uint64(uint32(clamp(v, 0.0, 4294967295.0)))
  of dtU64: uint64(v)
  of dtI8: uint64(cast[uint8](int8(clamp(v, -128.0, 127.0).int)))
  of dtI16: uint64(cast[uint16](int16(clamp(v, -32768.0, 32767.0).int)))
  of dtI32: uint64(cast[uint32](int32(v)))
  of dtI64: uint64(int64(v))
  of dtF16: uint64(f32ToF16(float32(v)))
  of dtBF16: uint64(f32ToBf16(float32(v)))
  of dtF32: uint64(cast[uint32](float32(v)))
  of dtF64: cast[uint64](v)
