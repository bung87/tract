## Reading and writing NumPy `.npy` files (v1.0, v2.0 and v3.0).
import std/strutils
import errors, dtype, tensor

proc swapBytes(src: pointer, dst: pointer, n: int, esz: int) =
  let s = cast[ptr UncheckedArray[byte]](src)
  let d = cast[ptr UncheckedArray[byte]](dst)
  for i in 0..<n:
    for b in 0..<esz:
      d[i * esz + b] = s[i * esz + (esz - 1 - b)]

proc findKeyColon(header, key: string): int =
  let k1 = "'" & key & "'"
  let k2 = "\"" & key & "\""
  var idx = header.find(k1)
  if idx < 0: idx = header.find(k2)
  check(idx >= 0, "npy header: missing key " & key)
  let colon = header.find(':', idx + key.len + 2)
  check(colon >= 0, "npy header: malformed key " & key)
  colon

proc parseDescr(header: string): tuple[dtype: DType, bigEndian: bool] =
  let colon = findKeyColon(header, "descr")
  var i = colon + 1
  while i < header.len and header[i] in {' ', '\t', '\n', '\r'}: inc i
  check(i < header.len and header[i] in {'\'', '"'}, "npy header: malformed descr")
  let q = header[i]
  inc i
  let start = i
  while i < header.len and header[i] != q: inc i
  let descr = header[start ..< i]
  if descr.len < 2:
    tractError("npy header: unsupported descr " & descr)
  var endian = '='
  var typeCodePos = 0
  if descr[0] in {'<', '>', '|', '='}:
    endian = descr[0]
    typeCodePos = 1
  let kind = descr[typeCodePos]
  let sizeStr = descr[typeCodePos + 1 .. ^1]
  let size = parseInt(sizeStr)
  case kind
  of 'f':
    if size == 2: result.dtype = dtF16
    elif size == 4: result.dtype = dtF32
    elif size == 8: result.dtype = dtF64
    else: tractError("unsupported npy float size: " & descr)
  of 'i':
    if size == 1: result.dtype = dtI8
    elif size == 2: result.dtype = dtI16
    elif size == 4: result.dtype = dtI32
    elif size == 8: result.dtype = dtI64
    else: tractError("unsupported npy int size: " & descr)
  of 'u':
    if size == 1: result.dtype = dtU8
    elif size == 2: result.dtype = dtU16
    elif size == 4: result.dtype = dtU32
    elif size == 8: result.dtype = dtU64
    else: tractError("unsupported npy uint size: " & descr)
  of 'b':
    result.dtype = dtBool
  else:
    tractError("unsupported npy descr: " & descr)
  result.bigEndian = endian == '>'

proc parseNpy*(content: string, name = "<memory>"): Tensor =
  ## Parse `.npy` content already held in memory.
  check(content.len >= 10, "not a valid npy file (too short): " & name)
  check(content[0] == '\x93' and content[1..5] == "NUMPY", "not a valid npy file (bad magic): " & name)
  let major = ord(content[6])
  let minor = ord(content[7])
  var headerLen = 0
  var headerStart = 0
  if major == 1:
    headerLen = ord(content[8]) or (ord(content[9]) shl 8)
    headerStart = 10
  elif major in {2, 3}:
    check(content.len >= 12, "not a valid npy file (truncated header)")
    for i in 0..<4:
      headerLen = headerLen or (ord(content[8 + i]) shl (8 * i))
    headerStart = 12
  else:
    tractError("unsupported npy version " & $major & "." & $minor)
  check(headerStart + headerLen <= content.len, "npy file truncated in header: " & name)
  let header = content[headerStart ..< headerStart + headerLen]

  let (dt, bigEndian) = parseDescr(header)

  # fortran_order
  var fortran = false
  block:
    let colon = findKeyColon(header, "fortran_order")
    let tail = header[colon + 1 .. ^1].strip
    fortran = tail.startsWith("True")

  # shape
  var shape: seq[int]
  block:
    let colon = findKeyColon(header, "shape")
    var i = colon + 1
    while i < header.len and header[i] != '(': inc i
    check(i < header.len, "npy header: malformed shape")
    inc i
    var token = ""
    while i < header.len and header[i] != ')':
      if header[i] == ',':
        if token.strip.len > 0: shape.add parseInt(token.strip)
        token = ""
      else:
        token.add header[i]
      inc i
    if token.strip.len > 0: shape.add parseInt(token.strip)

  let n = shapeNumel(shape)
  let esz = dtypeSize(dt)
  let dataStart = headerStart + headerLen
  check(dataStart + n * esz <= content.len, "npy file truncated in data: " & name)

  result = newTensorZeroed(dt, shape)
  if n == 0: return

  let src = unsafeAddr content[dataStart]
  if not fortran:
    if bigEndian and esz > 1:
      swapBytes(src, addr result.data[0], n, esz)
    else:
      copyMem(addr result.data[0], src, n * esz)
  else:
    # Fortran order: first axis varies fastest.
    var fstrides = newSeq[int](shape.len)
    var acc = 1
    for i in 0..<shape.len:
      fstrides[i] = acc
      acc *= shape[i]
    let s = cast[ptr UncheckedArray[byte]](src)
    for cIdx in 0..<n:
      var rem = cIdx
      var fOff = 0
      for axis in countdown(shape.len - 1, 0):
        let coord = rem mod shape[axis]
        rem = rem div shape[axis]
        fOff += coord * fstrides[axis]
      for b in 0..<esz:
        let sb = if bigEndian: esz - 1 - b else: b
        result.data[cIdx * esz + b] = s[fOff * esz + sb]

proc npyDtypeDescr*(dt: DType): string =
  case dt
  of dtBool: "|b1"
  of dtU8: "|u1"
  of dtI8: "|i1"
  of dtU16: "<u2"
  of dtI16: "<i2"
  of dtF16: "<f2"
  of dtBF16: "<V2"   # not a standard numpy dtype; write raw 16-bit
  of dtU32: "<u4"
  of dtI32: "<i4"
  of dtF32: "<f4"
  of dtU64: "<u8"
  of dtI64: "<i8"
  of dtF64: "<f8"

proc npyHeader(t: Tensor): string =
  var parts: seq[string]
  for d in t.shape: parts.add $d
  var shapeStr: string
  if t.shape.len == 0:
    shapeStr = "()"
  elif t.shape.len == 1:
    shapeStr = "(" & parts[0] & ",)"
  else:
    shapeStr = "(" & parts.join(", ") & ")"
  var descr = npyDtypeDescr(t.dtype)
  if t.dtype == dtBF16:
    descr = "<u2"
  result = "{'descr': '" & descr & "', 'fortran_order': False, 'shape': " & shapeStr & ", }"

proc saveNpy*(t: Tensor, path: string) =
  var header = npyHeader(t)
  # pad so that total header size (magic+version+len field+header) is a multiple of 64
  var preamble = 10
  var major = 1'u8
  let total = preamble + header.len + 1
  let pad = (64 - (total mod 64)) mod 64
  header.add repeat(' ', pad)
  header.add '\n'
  if 10 + header.len > 65535:
    major = 2
    preamble = 12
  var outStr = newStringOfCap(preamble + header.len + t.data.len)
  outStr.add '\x93'
  outStr.add "NUMPY"
  outStr.add char(major)
  outStr.add char(0)
  if major == 1:
    let hl = uint16(header.len)
    outStr.add char(hl and 0xFF)
    outStr.add char((hl shr 8) and 0xFF)
  else:
    let hl = uint32(header.len)
    for i in 0..<4:
      outStr.add char((hl shr (8 * i)) and 0xFF)
  outStr.add header
  let base = outStr.len
  outStr.setLen(base + t.data.len)
  if t.data.len > 0:
    copyMem(addr outStr[base], addr t.data[0], t.data.len)
  writeFile(path, outStr)

proc loadNpy*(path: string): Tensor =
  parseNpy(readFile(path), path)
