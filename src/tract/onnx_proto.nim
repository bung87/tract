## Minimal hand-written protobuf reader for the ONNX model format.
import std/[strutils, os, tables]
import errors, dtype, dim, tensor

type
  PReader = object
    data: ptr UncheckedArray[char]
    pos: int
    limit: int

  OnnxAttributeKind* = enum
    oaUndefined, oaFloat, oaInt, oaString, oaTensor, oaFloats, oaInts, oaStrings,
    oaGraph

  OnnxAttribute* = object
    name*: string
    kind*: OnnxAttributeKind
    f*: float32
    i*: int64
    s*: string
    t*: Tensor
    floats*: seq[float32]
    ints*: seq[int64]
    strings*: seq[string]
    g*: ref OnnxGraph

  OnnxNode* = object
    inputs*: seq[string]
    outputs*: seq[string]
    name*: string
    opType*: string
    domain*: string
    attrs*: seq[OnnxAttribute]

  OnnxValueInfo* = object
    name*: string
    hasType*: bool
    elemType*: DType
    hasShape*: bool
    dims*: seq[Dim]

  OnnxGraph* = object
    name*: string
    nodes*: seq[OnnxNode]
    initializers*: seq[tuple[name: string, tensor: Tensor]]
    inputs*, outputs*, valueInfos*: seq[OnnxValueInfo]

  OnnxModel* = object
    irVersion*: int64
    opsetVersion*: int64
    opsetDomain*: string
    graph*: OnnxGraph
    baseDir*: string

proc readVarint(r: var PReader): uint64 =
  var shift = 0
  result = 0
  while true:
    if r.pos >= r.limit: tractError("onnx: truncated varint")
    let b = ord(r.data[r.pos])
    inc r.pos
    result = result or (uint64(b and 0x7F) shl shift)
    if (b and 0x80) == 0: break
    inc shift, 7
    if shift >= 70: tractError("onnx: varint too long")

proc readFixed32(r: var PReader): uint32 =
  if r.pos + 4 > r.limit: tractError("onnx: truncated fixed32")
  when defined(littleEndian):
    copyMem(addr result, unsafeAddr r.data[r.pos], 4)
  else:
    for i in 0..<4:
      result = result or (uint32(ord(r.data[r.pos + i])) shl (8 * i))
  inc r.pos, 4

proc readFixed64(r: var PReader): uint64 =
  if r.pos + 8 > r.limit: tractError("onnx: truncated fixed64")
  when defined(littleEndian):
    copyMem(addr result, unsafeAddr r.data[r.pos], 8)
  else:
    for i in 0..<8:
      result = result or (uint64(ord(r.data[r.pos + i])) shl (8 * i))
  inc r.pos, 8

proc readLen(r: var PReader): int =
  let l = readVarint(r)
  if l > uint64(r.limit - r.pos): tractError("onnx: length-delimited field overruns buffer")
  int(l)

proc readString(r: var PReader): string =
  let l = readLen(r)
  result = newString(l)
  if l > 0: copyMem(addr result[0], unsafeAddr r.data[r.pos], l)
  inc r.pos, l

proc subReader(r: var PReader): PReader =
  let l = readLen(r)
  result = PReader(data: r.data, pos: r.pos, limit: r.pos + l)
  inc r.pos, l

proc readTag(r: var PReader): tuple[field, wire: int] =
  let tag = readVarint(r)
  (int(tag shr 3), int(tag and 7))

proc skipField(r: var PReader, wire: int) =
  case wire
  of 0: discard readVarint(r)
  of 1: discard readFixed64(r)
  of 2:
    let l = readLen(r)
    inc r.pos, l
  of 5: discard readFixed32(r)
  else: tractError("onnx: unsupported protobuf wire type " & $wire)

proc asInt32(u: uint64): int32 =
  cast[int32](uint32(u and 0xFFFFFFFF'u64))

proc countVarints(data: ptr UncheckedArray[char], first, stop: int): int =
  for i in first ..< stop:
    if (ord(data[i]) and 0x80) == 0: inc result

proc readPackedInt64(r: var PReader, wire: int, acc: var seq[int64]) =
  if wire == 2:
    let l = readLen(r)
    var sr = r
    sr.limit = r.pos + l
    inc r.pos, l
    let oldLen = acc.len
    acc.setLen(oldLen + countVarints(sr.data, sr.pos, sr.limit))
    var idx = oldLen
    while sr.pos < sr.limit:
      let v = cast[int64](readVarint(sr))
      acc[idx] = v
      inc idx
  elif wire == 0:
    acc.add cast[int64](readVarint(r))
  else:
    skipField(r, wire)

proc readPackedInt32(r: var PReader, wire: int, acc: var seq[int32]) =
  if wire == 2:
    let l = readLen(r)
    var sr = r
    sr.limit = r.pos + l
    inc r.pos, l
    let oldLen = acc.len
    acc.setLen(oldLen + countVarints(sr.data, sr.pos, sr.limit))
    var idx = oldLen
    while sr.pos < sr.limit:
      let v = asInt32(readVarint(sr))
      acc[idx] = v
      inc idx
  elif wire == 0:
    acc.add asInt32(readVarint(r))
  else:
    skipField(r, wire)

proc readPackedUint64(r: var PReader, wire: int, acc: var seq[uint64]) =
  if wire == 2:
    let l = readLen(r)
    var sr = r
    sr.limit = r.pos + l
    inc r.pos, l
    let oldLen = acc.len
    acc.setLen(oldLen + countVarints(sr.data, sr.pos, sr.limit))
    var idx = oldLen
    while sr.pos < sr.limit:
      let v = readVarint(sr)
      acc[idx] = v
      inc idx
  elif wire == 0:
    acc.add readVarint(r)
  else:
    skipField(r, wire)

proc readPackedFloat(r: var PReader, wire: int, acc: var seq[float32]) =
  if wire == 2:
    let l = readLen(r)
    if (l and 3) != 0: tractError("onnx: malformed packed float32 length")
    let n = l div 4
    let oldLen = acc.len
    acc.setLen(oldLen + n)
    when defined(littleEndian):
      if n > 0:
        copyMem(addr acc[oldLen], unsafeAddr r.data[r.pos], n * 4)
      inc r.pos, l
    else:
      var sr = r
      sr.limit = r.pos + l
      inc r.pos, l
      for i in 0..<n:
        acc[oldLen + i] = cast[float32](readFixed32(sr))
  elif wire == 5:
    acc.add cast[float32](readFixed32(r))
  else:
    skipField(r, wire)

proc readPackedDouble(r: var PReader, wire: int, acc: var seq[float64]) =
  if wire == 2:
    let l = readLen(r)
    if (l and 7) != 0: tractError("onnx: malformed packed float64 length")
    let n = l div 8
    let oldLen = acc.len
    acc.setLen(oldLen + n)
    when defined(littleEndian):
      if n > 0:
        copyMem(addr acc[oldLen], unsafeAddr r.data[r.pos], n * 8)
      inc r.pos, l
    else:
      var sr = r
      sr.limit = r.pos + l
      inc r.pos, l
      for i in 0..<n:
        acc[oldLen + i] = cast[float64](readFixed64(sr))
  elif wire == 1:
    acc.add cast[float64](readFixed64(r))
  else:
    skipField(r, wire)

# ---------------------------------------------------------------------------
# TensorProto
# ---------------------------------------------------------------------------

type
  RawTensor = object
    dims: seq[int64]
    dataType: int32
    rawData: string
    hasRaw: bool
    floatData: seq[float32]
    int32Data: seq[int32]
    int64Data: seq[int64]
    doubleData: seq[float64]
    uint64Data: seq[uint64]
    name: string
    externalData: seq[tuple[key, value: string]]
    dataLocation: int32

proc parseStringStringEntry(r: var PReader): tuple[key, value: string] =
  result.key = ""
  result.value = ""
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1: result.key = readString(r)
    of 2: result.value = readString(r)
    else: skipField(r, wire)

proc parseTensorProto(r: var PReader): RawTensor =
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1: readPackedInt64(r, wire, result.dims)
    of 2:
      if wire == 0: result.dataType = asInt32(readVarint(r))
      else: skipField(r, wire)
    of 4: readPackedFloat(r, wire, result.floatData)
    of 5: readPackedInt32(r, wire, result.int32Data)
    of 6: skipField(r, wire)  # string_data
    of 7: readPackedInt64(r, wire, result.int64Data)
    of 8: result.name = readString(r)
    of 9:
      result.rawData = readString(r)
      result.hasRaw = true
    of 10: readPackedDouble(r, wire, result.doubleData)
    of 11: readPackedUint64(r, wire, result.uint64Data)
    of 13:
      check(wire == 2, "onnx: malformed external_data")
      var sr = subReader(r)
      result.externalData.add parseStringStringEntry(sr)
    of 14:
      if wire == 0: result.dataLocation = asInt32(readVarint(r))
      else: skipField(r, wire)
    else:
      skipField(r, wire)

proc onnxDType*(code: int32): DType =
  ## Maps ONNX TensorProto.DataType to our DType.
  case code
  of 1: dtF32
  of 2: dtU8
  of 3: dtI8
  of 4: dtU16
  of 5: dtI16
  of 6: dtI32
  of 7: dtI64
  of 9: dtBool
  of 10: dtF16
  of 11: dtF64
  of 12: dtU32
  of 13: dtU64
  of 16: dtBF16
  of 8: tractError("onnx: STRING tensors are not supported")
  of 14, 15: tractError("onnx: complex tensors are not supported")
  else: tractError("onnx: unsupported ONNX data type code " & $code)

proc rawTensorToTensor(raw: RawTensor, baseDir: string,
                       extCache: var Table[string, string]): Tensor =
  let dt = onnxDType(raw.dataType)
  var shape = newSeq[int](raw.dims.len)
  for i, d in raw.dims:
    check(d >= 0, "onnx: negative dimension in tensor")
    shape[i] = int(d)
  let n = shapeNumel(shape)
  let esz = dtypeSize(dt)

  if n == 0:
    return newTensorZeroed(dt, shape)
  # external data
  if raw.hasRaw and raw.rawData.len > 0:
    check(raw.rawData.len >= n * esz,
          "onnx: raw_data too short for tensor " & raw.name & ": expected " &
          $(n * esz) & " bytes, got " & $raw.rawData.len)
    return newTensor(dt, shape, raw.rawData.toOpenArrayByte(0, n * esz - 1))
  if raw.dataLocation == 1:
    var location = ""
    var offset = 0
    var length = -1
    for kv in raw.externalData:
      if kv.key == "location": location = kv.value
      elif kv.key == "offset": offset = parseInt(kv.value)
      elif kv.key == "length": length = parseInt(kv.value)
    check(location.len > 0, "onnx: external tensor " & raw.name & " has no location")
    check(baseDir.len > 0, "onnx: external tensor data requires loading from a file path")
    let path = joinPath(baseDir, location)
    if path notin extCache:
      extCache[path] = readFile(path)
    let content = extCache[path]
    if length < 0: length = content.len - offset
    check(offset >= 0 and length >= n * esz and offset + length <= content.len,
          "onnx: external tensor data out of bounds for " & raw.name)
    return newTensor(dt, shape, content.toOpenArrayByte(offset, offset + n * esz - 1))

  # typed data fields
  result = newTensorZeroed(dt, shape)
  if n == 0: return
  case raw.dataType
  of 1:
    if raw.floatData.len > 0:
      check(raw.floatData.len == n, "onnx: FLOAT tensor value count mismatch")
      when defined(littleEndian):
        copyMem(addr result.data[0], unsafeAddr raw.floatData[0], n * esz)
      else:
        let p = cast[ptr UncheckedArray[float32]](addr result.data[0])
        for i in 0..<n: p[i] = raw.floatData[i]
      return
    elif raw.hasRaw: return
  of 11:
    if raw.doubleData.len > 0:
      check(raw.doubleData.len == n, "onnx: DOUBLE tensor value count mismatch")
      when defined(littleEndian):
        copyMem(addr result.data[0], unsafeAddr raw.doubleData[0], n * esz)
      else:
        let p = cast[ptr UncheckedArray[float64]](addr result.data[0])
        for i in 0..<n: p[i] = raw.doubleData[i]
      return
  of 7:
    if raw.int64Data.len > 0:
      check(raw.int64Data.len == n, "onnx: INT64 tensor value count mismatch")
      when defined(littleEndian):
        copyMem(addr result.data[0], unsafeAddr raw.int64Data[0], n * esz)
      else:
        let p = cast[ptr UncheckedArray[int64]](addr result.data[0])
        for i in 0..<n: p[i] = raw.int64Data[i]
      return
  of 6:
    if raw.int32Data.len > 0:
      check(raw.int32Data.len == n, "onnx: INT32 tensor value count mismatch")
      when defined(littleEndian):
        copyMem(addr result.data[0], unsafeAddr raw.int32Data[0], n * esz)
      else:
        let p = cast[ptr UncheckedArray[int32]](addr result.data[0])
        for i in 0..<n: p[i] = raw.int32Data[i]
      return
  of 2, 3, 9:
    if raw.int32Data.len == 0: return
    check(raw.int32Data.len == n, "onnx: 8-bit tensor value count mismatch")
    for i in 0..<n:
      result.data[i] = byte(uint32(raw.int32Data[i]) and 0xFF'u32)
    return
  of 4, 5, 10, 16:
    if raw.int32Data.len == 0: return
    check(raw.int32Data.len == n, "onnx: 16-bit tensor value count mismatch")
    let p = cast[ptr UncheckedArray[uint16]](addr result.data[0])
    for i in 0..<n:
      p[i] = uint16(uint32(raw.int32Data[i]) and 0xFFFF'u32)
    return
  of 12:
    if raw.uint64Data.len == 0: return
    check(raw.uint64Data.len == n, "onnx: UINT32 tensor value count mismatch")
    let p = cast[ptr UncheckedArray[uint32]](addr result.data[0])
    for i in 0..<n: p[i] = uint32(raw.uint64Data[i] and 0xFFFFFFFF'u64)
    return
  of 13:
    if raw.uint64Data.len == 0: return
    check(raw.uint64Data.len == n, "onnx: UINT64 tensor value count mismatch")
    when defined(littleEndian):
      copyMem(addr result.data[0], unsafeAddr raw.uint64Data[0], n * esz)
    else:
      let p = cast[ptr UncheckedArray[uint64]](addr result.data[0])
      for i in 0..<n: p[i] = raw.uint64Data[i]
    return
  else:
    tractError("onnx: unsupported tensor data type " & $raw.dataType)

# ---------------------------------------------------------------------------
# AttributeProto
# ---------------------------------------------------------------------------

proc parseGraph(r: var PReader, baseDir: string,
                extCache: var Table[string, string]): OnnxGraph

proc parseAttribute(r: var PReader, baseDir: string,
                    extCache: var Table[string, string]): OnnxAttribute =
  var tensorPresent = false
  var rawT: RawTensor
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1: result.name = readString(r)
    of 2:
      check(wire == 5, "onnx: malformed attribute float")
      result.f = cast[float32](readFixed32(r))
      result.kind = oaFloat
    of 3:
      if wire == 0:
        result.i = cast[int64](readVarint(r))
        result.kind = oaInt
      else: skipField(r, wire)
    of 4:
      result.s = readString(r)
      result.kind = oaString
    of 5:
      var sr = subReader(r)
      rawT = parseTensorProto(sr)
      tensorPresent = true
      result.kind = oaTensor
    of 6:
      check(wire == 2, "onnx: malformed graph attribute")
      var sr = subReader(r)
      let sub = parseGraph(sr, baseDir, extCache)
      result.g = new(OnnxGraph)
      result.g[] = sub
      result.kind = oaGraph
    of 7: readPackedFloat(r, wire, result.floats)
    of 8: readPackedInt64(r, wire, result.ints)
    of 9:
      check(wire == 2, "onnx: malformed attribute strings")
      result.strings.add readString(r)
    of 20:
      if wire == 0:
        let t = int(readVarint(r))
        if not tensorPresent and result.kind == oaUndefined:
          case t
          of 1: result.kind = oaFloat
          of 2: result.kind = oaInt
          of 3: result.kind = oaString
          of 4: result.kind = oaTensor
          of 6: result.kind = oaFloats
          of 7: result.kind = oaInts
          of 8: result.kind = oaStrings
          else: discard
      else: skipField(r, wire)
    else:
      skipField(r, wire)
  if tensorPresent:
    result.t = rawTensorToTensor(rawT, baseDir, extCache)
    result.kind = oaTensor
  if result.kind == oaUndefined:
    # Some ancient producers omit the type discriminator.
    if result.floats.len > 0: result.kind = oaFloats
    elif result.ints.len > 0: result.kind = oaInts
    elif result.strings.len > 0: result.kind = oaStrings
    elif result.s.len > 0: result.kind = oaString

proc parseNodeProto(r: var PReader, baseDir: string,
                    extCache: var Table[string, string]): OnnxNode =
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1: result.inputs.add readString(r)
    of 2: result.outputs.add readString(r)
    of 3: result.name = readString(r)
    of 4: result.opType = readString(r)
    of 5:
      check(wire == 2, "onnx: malformed node attribute")
      var sr = subReader(r)
      result.attrs.add parseAttribute(sr, baseDir, extCache)
    of 6: skipField(r, wire)   # doc_string
    of 7: result.domain = readString(r)
    else: skipField(r, wire)

# ---------------------------------------------------------------------------
# ValueInfoProto / TypeProto
# ---------------------------------------------------------------------------

proc parseDimension(r: var PReader): Dim =
  var hasValue = false
  var value: int64 = 0
  var hasParam = false
  var param = ""
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1:
      if wire == 0:
        value = cast[int64](readVarint(r))
        hasValue = true
      else: skipField(r, wire)
    of 2:
      param = readString(r)
      hasParam = true
    else: skipField(r, wire)
  if hasValue: dimConst(value)
  elif hasParam and param.len > 0: dimSym(param)
  else: dimUnknown()

proc parseShape(r: var PReader): seq[Dim] =
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1:
      check(wire == 2, "onnx: malformed shape dimension")
      var sr = subReader(r)
      result.add parseDimension(sr)
    else: skipField(r, wire)

proc parseTypeProto(r: var PReader, vi: var OnnxValueInfo) =
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1:
      # TypeProto.Tensor
      var sr = subReader(r)
      vi.hasType = true
      while sr.pos < sr.limit:
        let (tf, tw) = readTag(sr)
        case tf
        of 1:
          if tw == 0:
            let code = asInt32(readVarint(sr))
            vi.elemType = onnxDType(code)
          else: skipField(sr, tw)
        of 2:
          if tw == 2:
            var sh = subReader(sr)
            vi.hasShape = true
            vi.dims = parseShape(sh)
          else: skipField(sr, tw)
        else: skipField(sr, tw)
    of 4, 5, 7, 8, 9:
      # Non-tensor ValueInfo (e.g. sequence formal inputs in Loop subgraphs).
      skipField(r, wire)
    else:
      skipField(r, wire)

proc parseValueInfo(r: var PReader): OnnxValueInfo =
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1: result.name = readString(r)
    of 2:
      check(wire == 2, "onnx: malformed value info type")
      var sr = subReader(r)
      parseTypeProto(sr, result)
    else: skipField(r, wire)

proc parseOperatorSetId(r: var PReader): tuple[domain: string, version: int64] =
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1: result.domain = readString(r)
    of 2:
      if wire == 0: result.version = cast[int64](readVarint(r))
      else: skipField(r, wire)
    else: skipField(r, wire)

proc parseGraph(r: var PReader, baseDir: string,
                extCache: var Table[string, string]): OnnxGraph =
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1:
      check(wire == 2, "onnx: malformed node")
      var sr = subReader(r)
      result.nodes.add parseNodeProto(sr, baseDir, extCache)
    of 2: result.name = readString(r)
    of 5:
      check(wire == 2, "onnx: malformed initializer")
      var sr = subReader(r)
      let raw = parseTensorProto(sr)
      let t = rawTensorToTensor(raw, baseDir, extCache)
      result.initializers.add (raw.name, t)
    of 11:
      check(wire == 2, "onnx: malformed graph input")
      var sr = subReader(r)
      result.inputs.add parseValueInfo(sr)
    of 12:
      check(wire == 2, "onnx: malformed graph output")
      var sr = subReader(r)
      result.outputs.add parseValueInfo(sr)
    of 13:
      check(wire == 2, "onnx: malformed value_info")
      var sr = subReader(r)
      result.valueInfos.add parseValueInfo(sr)
    of 15:
      tractError("onnx: sparse initializers are not supported")
    else:
      skipField(r, wire)

proc separateDir(path: string): string =
  parentDir(path)

proc parseOnnxModel*(data: string, baseDir = ""): OnnxModel =
  ## Parse a serialized ONNX ModelProto. `baseDir` is used to resolve external
  ## tensor data files.
  result.baseDir = baseDir
  result.opsetVersion = 1
  result.opsetDomain = ""
  var graphPresent = false
  var extCache = initTable[string, string]()
  var r = PReader(pos: 0, limit: data.len)
  if data.len > 0:
    r.data = cast[ptr UncheckedArray[char]](unsafeAddr data[0])
  while r.pos < r.limit:
    let (field, wire) = readTag(r)
    case field
    of 1:
      if wire == 0: result.irVersion = cast[int64](readVarint(r))
      else: skipField(r, wire)
    of 2, 3: skipField(r, wire)  # producer_name, producer_version
    of 7:
      check(wire == 2, "onnx: malformed graph")
      var sr = subReader(r)
      result.graph = parseGraph(sr, baseDir, extCache)
      graphPresent = true
    of 8:
      check(wire == 2, "onnx: malformed opset import")
      var sr = subReader(r)
      let os = parseOperatorSetId(sr)
      if os.domain == "" or os.domain == "ai.onnx":
        result.opsetDomain = os.domain
        result.opsetVersion = os.version
    else:
      skipField(r, wire)
  if not graphPresent:
    tractError("onnx: model has no graph")

proc loadOnnxModel*(path: string): OnnxModel =
  if not fileExists(path):
    tractError("cannot open ONNX model '" & path & "': file does not exist")
  var data: string
  try:
    data = readFile(path)
  except IOError as e:
    tractError("cannot read ONNX model '" & path & "': " & e.msg)
  parseOnnxModel(data, separateDir(path))
