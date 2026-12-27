## CPU kernels for shape/array manipulation, padding, gathering and resize.
import std/[math, algorithm]
import errors, dtype, tensor, op, shapes, eval_math, parallel

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc decodeCoords*(flat: int, shape: openArray[int], coords: var seq[int]) =
  var rem = flat
  for i in countdown(shape.len - 1, 0):
    coords[i] = rem mod shape[i]
    rem = rem div shape[i]

proc intsOf*(t: Tensor): seq[int64] =
  ## Exact integer view for int tensors; float tensors are truncated.
  let n = t.numel
  result = newSeq[int64](n)
  if n == 0: return
  case t.dtype
  of dtI64:
    let p = cast[ptr UncheckedArray[int64]](addr t.data[0])
    for i in 0..<n: result[i] = p[i]
  of dtI32:
    let p = cast[ptr UncheckedArray[int32]](addr t.data[0])
    for i in 0..<n: result[i] = int64(p[i])
  of dtI16:
    let p = cast[ptr UncheckedArray[int16]](addr t.data[0])
    for i in 0..<n: result[i] = int64(p[i])
  of dtI8:
    let p = cast[ptr UncheckedArray[int8]](addr t.data[0])
    for i in 0..<n: result[i] = int64(p[i])
  of dtU8:
    let p = cast[ptr UncheckedArray[uint8]](addr t.data[0])
    for i in 0..<n: result[i] = int64(p[i])
  of dtU16:
    let p = cast[ptr UncheckedArray[uint16]](addr t.data[0])
    for i in 0..<n: result[i] = int64(p[i])
  of dtU32:
    let p = cast[ptr UncheckedArray[uint32]](addr t.data[0])
    for i in 0..<n: result[i] = int64(p[i])
  of dtBool:
    for i in 0..<n: result[i] = (if t.data[i] != 0: 1 else: 0)
  else:
    let f = t.toFloats()
    for i in 0..<n: result[i] = int64(f[i])

proc unarySameShape*(x: Tensor, outDType: DType, shape: seq[int] = @[]): Tensor =
  ## Copy `x` into a new tensor (used for reshape-like ops).
  let sh = if shape.len == 0 and x.shape.len > 0: x.shape else: shape
  result = Tensor(dtype: outDType, shape: sh)
  if x.data.len > 0:
    result.data = newSeqUninit[byte](x.data.len)
    copyMem(addr result.data[0], unsafeAddr x.data[0], x.data.len)

# ---------------------------------------------------------------------------
# Reshape family
# ---------------------------------------------------------------------------

proc reshapeView(x: Tensor, outShape: seq[int]): Tensor =
  newTensorView(x, outShape)

proc evalReshape*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let shapeVals = intsOf(inputs[1])
  var outShape = newSeq[int](shapeVals.len)
  var inferIdx = -1
  var known = 1
  for i, v in shapeVals:
    if v == 0 and not op.allowzero:
      check(i < x.shape.len, "Reshape: 0 at axis " & $i & " but input rank is " & $x.shape.len)
      outShape[i] = x.shape[i]
      known *= outShape[i]
    elif v == -1:
      check(inferIdx < 0, "Reshape: at most one -1 dimension")
      inferIdx = i
    elif v < 0:
      tractError("Reshape: invalid target dimension " & $v)
    else:
      outShape[i] = int(v)
      known *= outShape[i]
  if inferIdx >= 0:
    check(known > 0 and x.numel mod known == 0,
          "Reshape: cannot reshape " & $x.shape & " into " & $shapeVals)
    outShape[inferIdx] = x.numel div known
  check(shapeNumel(outShape) == x.numel,
        "Reshape: cannot reshape " & $x.shape & " into " & $shapeVals)
  reshapeView(x, outShape)

proc evalFlatten*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let axis = normalizeFlattenAxis(if op.hasAxis: op.axis else: 1, x.shape.len)
  let a = prodInts(x.shape[0 ..< axis])
  let b = prodInts(x.shape[axis ..< x.shape.len])
  reshapeView(x, @[a, b])

proc evalSqueeze*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  var axes: seq[int]
  if inputs.len > 1 and not inputs[1].isNil:
    let raw = intsOf(inputs[1])
    if raw.len > 0:
      var rax: seq[int]
      for v in raw: rax.add int(v)
      axes = normalizeAxes(rax, x.shape.len)
    else:
      for i, d in x.shape:
        if d == 1: axes.add i
  else:
    for i, d in x.shape:
      if d == 1: axes.add i
  var outShape: seq[int]
  for i, d in x.shape:
    if i in axes:
      check(d == 1, "Squeeze: axis " & $i & " has dimension " & $d & " != 1")
    else:
      outShape.add d
  reshapeView(x, outShape)

proc evalUnsqueeze*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let raw = intsOf(inputs[1])
  let outRank = x.shape.len + raw.len
  var axes: seq[int]
  for a in raw: axes.add normalizeAxis(int(a), outRank)
  for i in 0..<axes.len:
    for j in i + 1 ..< axes.len:
      check(axes[i] != axes[j], "Unsqueeze: duplicate axis " & $axes[i])
  var outShape: seq[int]
  var src = 0
  for i in 0..<outRank:
    if i in axes: outShape.add 1
    else:
      outShape.add x.shape[src]
      inc src
  reshapeView(x, outShape)

type TransposeBlocksJob = object
  src, dst: pointer
  esz, blockElems: int
  outerCount, outerBlocks: int
  outOuterShape, inOuterStrides: ptr UncheckedArray[int]

proc transposeBlocksBand(j: ptr TransposeBlocksJob, o0, o1: int) =
  if o0 >= o1: return
  var coords: array[32, int]
  let outerCount = j.outerCount
  # Decode starting outer coordinates once per chunk (no per-element div/mod).
  var rem = o0
  for ax in countdown(outerCount - 1, 0):
    coords[ax] = rem mod j.outOuterShape[ax]
    rem = rem div j.outOuterShape[ax]
  var inBlockOff = 0
  for ax in 0 ..< outerCount:
    inBlockOff += coords[ax] * j.inOuterStrides[ax]
  let blockElems = j.blockElems
  let blockBytes = blockElems * j.esz
  if j.esz == 4:
    let src = cast[ptr UncheckedArray[float32]](j.src)
    let dst = cast[ptr UncheckedArray[float32]](j.dst)
    for oi in o0 ..< o1:
      let outBase = oi * blockElems
      for e in 0 ..< blockElems:
        dst[outBase + e] = src[inBlockOff + e]
      if oi + 1 < o1:
        for ax in countdown(outerCount - 1, 0):
          inc coords[ax]
          inBlockOff += j.inOuterStrides[ax]
          if coords[ax] < j.outOuterShape[ax]: break
          let over = coords[ax]
          coords[ax] = 0
          inBlockOff -= over * j.inOuterStrides[ax]
  else:
    let src = cast[ptr UncheckedArray[byte]](j.src)
    let dst = cast[ptr UncheckedArray[byte]](j.dst)
    for oi in o0 ..< o1:
      let outByteOff = oi * blockBytes
      let inByteOff = inBlockOff * j.esz
      copyMem(addr dst[outByteOff], addr src[inByteOff], blockBytes)
      if oi + 1 < o1:
        for ax in countdown(outerCount - 1, 0):
          inc coords[ax]
          inBlockOff += j.inOuterStrides[ax]
          if coords[ax] < j.outOuterShape[ax]: break
          let over = coords[ax]
          coords[ax] = 0
          inBlockOff -= over * j.inOuterStrides[ax]

proc transposeBlocksRange(arg: pointer, lo, hi: int) {.nimcall, gcsafe.} =
  transposeBlocksBand(cast[ptr TransposeBlocksJob](arg), lo, hi)

const T2DTile = 32

type Transpose2DJob[T] = object
  src, dst: ptr UncheckedArray[T]
  rows, cols, tr0, tr1: int

proc transpose2DChunkBody[T](j: ptr Transpose2DJob[T], trA, trB: int) =
  let cols = j.cols
  let rows = j.rows
  let totalTileCols = (cols + T2DTile - 1) div T2DTile
  for tr in trA ..< trB:
    let r0 = tr * T2DTile
    let r1 = min(rows, r0 + T2DTile)
    for tc in 0 ..< totalTileCols:
      let c0 = tc * T2DTile
      let c1 = min(cols, c0 + T2DTile)
      for c in c0 ..< c1:
        let dstBase = c * rows
        for r in r0 ..< r1:
          j.dst[dstBase + r] = j.src[r * cols + c]

proc transpose2DRange[T](arg: pointer, lo, hi: int) {.nimcall, gcsafe.} =
  transpose2DChunkBody[T](cast[ptr Transpose2DJob[T]](arg), lo, hi)

proc transpose2DF32(src, dst: ptr UncheckedArray[float32], rows, cols: int) =
  var job = Transpose2DJob[float32](src: src, dst: dst, rows: rows, cols: cols)
  let totalTiles = (rows + T2DTile - 1) div T2DTile
  if rows * cols >= 262_144 and totalTiles >= 4 and threadCount() > 1:
    parallelRange(totalTiles, 4, transpose2DRange[float32], addr job)
    return
  transpose2DChunkBody[float32](addr job, 0, totalTiles)

type TransposeGenericJob = object
  src, dst: pointer
  esz, n: int
  rank: int
  outShape, inStrPerm: ptr UncheckedArray[int]

proc transposeGenericRange(j: ptr TransposeGenericJob, i0, i1: int) =
  let rank = j.rank
  var idx: array[32, int]
  var inOff = 0
  if i0 > 0:
    var rem = i0
    for ax in countdown(rank - 1, 0):
      idx[ax] = rem mod j.outShape[ax]
      rem = rem div j.outShape[ax]
    for ax in 0 ..< rank:
      inOff += idx[ax] * j.inStrPerm[ax]
  else:
    for ax in 0 ..< rank: idx[ax] = 0
  if j.esz == 4:
    let src = cast[ptr UncheckedArray[float32]](j.src)
    let dst = cast[ptr UncheckedArray[float32]](j.dst)
    for i in i0 ..< i1:
      dst[i] = src[inOff]
      for ax in countdown(rank - 1, 0):
        inc idx[ax]
        inOff += j.inStrPerm[ax]
        if idx[ax] < j.outShape[ax]: break
        let over = idx[ax]
        idx[ax] = 0
        inOff -= over * j.inStrPerm[ax]
  else:
    let src = cast[ptr UncheckedArray[byte]](j.src)
    let dst = cast[ptr UncheckedArray[byte]](j.dst)
    for i in i0 ..< i1:
      copyMem(addr dst[i * j.esz], addr src[inOff * j.esz], j.esz)
      for ax in countdown(rank - 1, 0):
        inc idx[ax]
        inOff += j.inStrPerm[ax]
        if idx[ax] < j.outShape[ax]: break
        let over = idx[ax]
        idx[ax] = 0
        inOff -= over * j.inStrPerm[ax]

proc transposeGenericRangeCb(arg: pointer, lo, hi: int) {.nimcall, gcsafe.} =
  transposeGenericRange(cast[ptr TransposeGenericJob](arg), lo, hi)

proc evalTranspose*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let rank = x.shape.len
  var perm: seq[int]
  if op.hasAxes and op.axes.len > 0:
    perm = op.axes
  else:
    for i in countdown(rank - 1, 0): perm.add i
  check(perm.len == rank, "Transpose: perm length mismatch")
  var outShape = newSeq[int](rank)
  var isIdentity = true
  for i, p in perm:
    check(p >= 0 and p < rank, "Transpose: axis out of range")
    outShape[i] = x.shape[p]
    if p != i: isIdentity = false
  if isIdentity or rank <= 1:
    return x
  result = newTensorRaw(x.dtype, outShape)
  let n = x.numel
  if n == 0: return
  let esz = dtypeSize(x.dtype)
  let inStr = stridesFor(x.shape)

  # Longest contiguous suffix shared between input and output layouts.
  var blockRank = 0
  while blockRank < rank and perm[rank - 1 - blockRank] == rank - 1 - blockRank:
    inc blockRank
  let outerCount = rank - blockRank
  var blockElems = 1
  for i in rank - blockRank ..< rank: blockElems *= x.shape[i]

  if blockRank >= 1 and outerCount <= 32:
    let outerBlocks = max(1, n div blockElems)
    var outOuterShape = newSeq[int](outerCount)
    var inOuterStrides = newSeq[int](outerCount)
    for ax in 0 ..< outerCount:
      outOuterShape[ax] = outShape[ax]
      inOuterStrides[ax] = inStr[perm[ax]]
    var job = TransposeBlocksJob(
      src: addr x.data[0], dst: addr result.data[0], esz: esz,
      blockElems: blockElems, outerCount: outerCount, outerBlocks: outerBlocks,
      outOuterShape: (if outerCount > 0: cast[ptr UncheckedArray[int]](addr outOuterShape[0]) else: nil),
      inOuterStrides: (if outerCount > 0: cast[ptr UncheckedArray[int]](addr inOuterStrides[0]) else: nil))
    if outerBlocks >= 16 and n >= 262_144 and threadCount() > 1:
      parallelRange(outerBlocks, 8, transposeBlocksRange, addr job)
      return
    transposeBlocksBand(addr job, 0, outerBlocks)
    return

  if rank == 2 and esz == 4:
    let src = cast[ptr UncheckedArray[float32]](addr x.data[0])
    let dst = cast[ptr UncheckedArray[float32]](addr result.data[0])
    transpose2DF32(src, dst, x.shape[0], x.shape[1])
    return

  if rank <= 32:
    var outShapeArr = newSeq[int](rank)
    var inStrPerm = newSeq[int](rank)
    for ax in 0 ..< rank:
      outShapeArr[ax] = outShape[ax]
      inStrPerm[ax] = inStr[perm[ax]]
    var job = TransposeGenericJob(
      src: addr x.data[0], dst: addr result.data[0], esz: esz, n: n, rank: rank,
      outShape: cast[ptr UncheckedArray[int]](addr outShapeArr[0]),
      inStrPerm: cast[ptr UncheckedArray[int]](addr inStrPerm[0]))
    if n >= 262_144 and threadCount() > 1:
      parallelRange(n, 32_768, transposeGenericRangeCb, addr job)
      return
    transposeGenericRange(addr job, 0, n)
    return

  # Very high-rank fallback with dynamic coords (rare).
  let src = cast[ptr UncheckedArray[byte]](addr x.data[0])
  let dst = cast[ptr UncheckedArray[byte]](addr result.data[0])
  var coords = newSeq[int](rank)
  var inOff = 0
  for i in 0 ..< n:
    copyMem(addr dst[i * esz], addr src[inOff * esz], esz)
    for ax in countdown(rank - 1, 0):
      inc coords[ax]
      inOff += inStr[perm[ax]]
      if coords[ax] < outShape[ax]: break
      let over = coords[ax]
      coords[ax] = 0
      inOff -= over * inStr[perm[ax]]

# ---------------------------------------------------------------------------
# Concat / Split
# ---------------------------------------------------------------------------

proc evalConcat*(op: Op, inputs: openArray[Tensor]): Tensor =
  var present: seq[Tensor]
  for t in inputs:
    if not t.isNil: present.add t
  check(present.len >= 1, "Concat: needs at least one input")
  let rank = present[0].shape.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  var dt = present[0].dtype
  for t in present: dt = promoteDTypes(dt, t.dtype)
  var outShape = present[0].shape
  var sumAxis = 0
  for t in present:
    check(t.shape.len == rank, "Concat: input rank mismatch")
    sumAxis += t.shape[axis]
  outShape[axis] = sumAxis
  result = newTensorRaw(dt, outShape)
  let esz = dtypeSize(dt)
  let outer = prodInts(outShape[0 ..< axis])
  let inner = prodInts(outShape[axis + 1 ..< rank])
  let dst = cast[ptr UncheckedArray[byte]](addr result.data[0])
  var offset = 0
  for t0 in present:
    let t = if t0.dtype == dt: t0 else: t0.convertTo(dt)
    let chunk = t.shape[axis] * inner
    if chunk > 0:
      let src = cast[ptr UncheckedArray[byte]](addr t.data[0])
      for o in 0..<outer:
        copyMem(addr dst[(o * sumAxis + offset) * inner * esz],
                addr src[(o * t.shape[axis]) * inner * esz],
                chunk * esz)
    offset += t.shape[axis]

proc evalSplit*(op: Op, inputs: openArray[Tensor], nOutputs: int): seq[Tensor] =
  let x = inputs[0]
  let rank = x.shape.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  var splits: seq[int]
  if inputs.len > 1 and not inputs[1].isNil:
    for v in intsOf(inputs[1]): splits.add int(v)
    check(splits.len == nOutputs, "Split: split sizes count mismatch")
  else:
    let d = x.shape[axis]
    check(d mod nOutputs == 0, "Split: axis dimension " & $d & " not divisible by " & $nOutputs)
    for i in 0..<nOutputs: splits.add d div nOutputs
  var total = 0
  for s in splits:
    check(s >= 0, "Split: negative split size")
    total += s
  check(total == x.shape[axis], "Split: split sizes sum " & $total & " != axis dim " & $x.shape[axis])
  let esz = dtypeSize(x.dtype)
  let outer = prodInts(x.shape[0 ..< axis])
  let inner = prodInts(x.shape[axis + 1 ..< rank])
  let src = if x.numel > 0: cast[ptr UncheckedArray[byte]](addr x.data[0]) else: nil
  var offset = 0
  result = @[]
  for s in splits:
    var shape = x.shape
    shape[axis] = s
    var outT = newTensorUninit(x.dtype, shape)
    if s > 0 and outer > 0 and inner > 0:
      let dst = cast[ptr UncheckedArray[byte]](addr outT.data[0])
      for o in 0..<outer:
        copyMem(addr dst[(o * s) * inner * esz],
                addr src[(o * x.shape[axis] + offset) * inner * esz],
                s * inner * esz)
    result.add outT
    offset += s

# ---------------------------------------------------------------------------
# Slice / Gather
# ---------------------------------------------------------------------------

proc evalSlice*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let rank = x.shape.len
  let starts = intsOf(inputs[1])
  let ends = intsOf(inputs[2])
  check(starts.len == ends.len, "Slice: starts/ends length mismatch")
  var rawAxes: seq[int64]
  if inputs.len > 3 and not inputs[3].isNil: rawAxes = intsOf(inputs[3])
  var axes: seq[int]
  if rawAxes.len > 0:
    var rax: seq[int]
    for v in rawAxes: rax.add int(v)
    axes = normalizeAxes(rax, rank)
  else:
    for i in 0..<starts.len: axes.add i
  check(axes.len == starts.len, "Slice: axes length mismatch")
  var steps: seq[int64]
  if inputs.len > 4 and not inputs[4].isNil:
    steps = intsOf(inputs[4])
    check(steps.len == starts.len, "Slice: steps length mismatch")
  else:
    for i in 0..<starts.len: steps.add 1
  var first = newSeq[int](rank)
  var stepArr = newSeq[int](rank)
  var outShape = x.shape
  for i in 0..<rank:
    first[i] = 0
    stepArr[i] = 1
  for i in 0..<axes.len:
    let ax = axes[i]
    let r = computeSliceAxis(x.shape[ax], starts[i], ends[i], steps[i])
    first[ax] = r.first
    stepArr[ax] = int(steps[i])
    outShape[ax] = r.count
  result = newTensorRaw(x.dtype, outShape)
  let n = result.numel
  if n == 0 or x.numel == 0: return
  let esz = dtypeSize(x.dtype)
  let inStr = stridesFor(x.shape)
  let src = cast[ptr UncheckedArray[byte]](addr x.data[0])
  let dst = cast[ptr UncheckedArray[byte]](addr result.data[0])
  var coords = newSeq[int](rank)
  for i in 0..<n:
    decodeCoords(i, outShape, coords)
    var inOff = 0
    for ax in 0..<rank:
      let c = first[ax] + coords[ax] * stepArr[ax]
      inOff += c * inStr[ax]
    copyMem(addr dst[i * esz], addr src[inOff * esz], esz)

proc evalGather*(op: Op, inputs: openArray[Tensor]): Tensor =
  let data = inputs[0]
  let indices = inputs[1]
  let rank = data.shape.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: op.gatherAxis, rank)
  let idxVals = intsOf(indices)
  let outShape = data.shape[0 ..< axis] & indices.shape & data.shape[axis + 1 ..< rank]
  result = newTensorRaw(data.dtype, outShape)
  if result.numel == 0: return
  let esz = dtypeSize(data.dtype)
  let outer = prodInts(data.shape[0 ..< axis])
  let axisDim = data.shape[axis]
  let inner = prodInts(data.shape[axis + 1 ..< rank])
  let idxCount = indices.numel
  let src = cast[ptr UncheckedArray[byte]](addr data.data[0])
  let dst = cast[ptr UncheckedArray[byte]](addr result.data[0])
  for o in 0..<outer:
    for j in 0..<idxCount:
      var idx = int(idxVals[j])
      if idx < 0: idx += axisDim
      check(idx >= 0 and idx < axisDim, "Gather: index " & $idxVals[j] &
            " out of range for axis dimension " & $axisDim)
      let inOff = (o * axisDim + idx) * inner * esz
      let outOff = (o * idxCount + j) * inner * esz
      copyMem(addr dst[outOff], addr src[inOff], inner * esz)

# ---------------------------------------------------------------------------
# Pad / Tile / Expand
# ---------------------------------------------------------------------------

proc reflectIndex(p: int, dim: int): int =
  if dim <= 1: return 0
  let period = 2 * (dim - 1)
  var m = floorMod(p, period)
  if m >= dim: m = period - m
  m

proc fillPattern(dst: ptr byte, totalBytes, esz: int, pat: array[8, byte]) =
  case esz
  of 1:
    let p = cast[ptr UncheckedArray[byte]](dst)
    for i in 0 ..< totalBytes: p[i] = pat[0]
  of 2:
    var v: uint16
    copyMem(addr v, unsafeAddr pat[0], 2)
    let p = cast[ptr UncheckedArray[uint16]](dst)
    for i in 0 ..< totalBytes div 2: p[i] = v
  of 4:
    var v: uint32
    copyMem(addr v, unsafeAddr pat[0], 4)
    let p = cast[ptr UncheckedArray[uint32]](dst)
    for i in 0 ..< totalBytes div 4: p[i] = v
  of 8:
    var v: uint64
    copyMem(addr v, unsafeAddr pat[0], 8)
    let p = cast[ptr UncheckedArray[uint64]](dst)
    for i in 0 ..< totalBytes div 8: p[i] = v
  else:
    let p = cast[ptr UncheckedArray[byte]](dst)
    for i in 0 ..< totalBytes div esz:
      for b in 0 ..< esz: p[i * esz + b] = pat[b]

proc evalPad*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let rank = x.shape.len
  let rawPads = intsOf(inputs[1])
  var axes: seq[int]
  if inputs.len > 3 and not inputs[3].isNil:
    let rawAxes = intsOf(inputs[3])
    if rawAxes.len > 0:
      var rax: seq[int]
      for v in rawAxes: rax.add int(v)
      axes = normalizeAxes(rax, rank)
    else:
      for i in 0..<rank: axes.add i
  else:
    for i in 0..<rank: axes.add i
  check(rawPads.len == 2 * axes.len, "Pad: pads length mismatch")
  var padB = newSeq[int](rank)
  var padE = newSeq[int](rank)
  for i, ax in axes:
    padB[ax] = int(rawPads[i])
    padE[ax] = int(rawPads[axes.len + i])
  var outShape = newSeq[int](rank)
  for i in 0..<rank:
    outShape[i] = x.shape[i] + padB[i] + padE[i]
    check(outShape[i] >= 0, "Pad: negative output dimension on axis " & $i)
  result = newTensorRaw(x.dtype, outShape)
  let n = result.numel
  if n == 0: return
  let esz = dtypeSize(x.dtype)
  let inStr = stridesFor(x.shape)
  let src = if x.numel > 0: cast[ptr UncheckedArray[byte]](addr x.data[0]) else: nil
  let dst = cast[ptr UncheckedArray[byte]](addr result.data[0])
  let mode = if op.mode.len > 0: op.mode else: "constant"
  check(mode in ["constant", "reflect", "edge"], "Pad: unsupported mode " & mode)
  var constRaw: uint64 = 0
  var constBytes: array[8, byte]
  if mode == "constant" and inputs.len > 2 and not inputs[2].isNil:
    var cv = inputs[2]
    if cv.dtype != x.dtype: cv = cv.convertTo(x.dtype)
    check(cv.numel == 1, "Pad: constant_value must be a scalar")
    constRaw = cv.getRawVal(0)
  if mode == "constant":
    for b in 0..<esz: constBytes[b] = byte((constRaw shr (8 * b)) and 0xFF)
    var lastPadAx = -1
    for ax in 0..<rank:
      if padB[ax] != 0 or padE[ax] != 0: lastPadAx = ax
    if lastPadAx < 0:
      copyMem(addr dst[0], addr src[0], n * esz)
      return result
    var inner = 1
    for ax in lastPadAx + 1 ..< rank: inner *= outShape[ax]
    var outer = 1
    for ax in 0 ..< lastPadAx: outer *= outShape[ax]
    let srcDim = x.shape[lastPadAx]
    let outDim = outShape[lastPadAx]
    var segP = newSeqOfCap[int](srcDim + 1)
    var segLen = newSeqOfCap[int](srcDim + 1)
    var p = 0
    while p < outDim:
      let sc = p - padB[lastPadAx]
      if sc >= 0 and sc < srcDim:
        let startP = p
        while p < outDim:
          let sc2 = p - padB[lastPadAx]
          if sc2 < 0 or sc2 >= srcDim: break
          inc p
        segP.add startP
        segLen.add p - startP
      else:
        inc p
    let rowBytes = outDim * inner * esz
    let innerBytes = inner * esz
    var oCoords = newSeq[int](lastPadAx)
    for o in 0 ..< outer:
      let baseOff = o * rowBytes
      var rem = o
      for ax in countdown(lastPadAx - 1, 0):
        oCoords[ax] = rem mod outShape[ax]
        rem = rem div outShape[ax]
      var srcOff = 0
      var outerValid = true
      for ax in 0 ..< lastPadAx:
        let sc = oCoords[ax] - padB[ax]
        if sc < 0 or sc >= x.shape[ax]:
          outerValid = false
          break
        srcOff += sc * inStr[ax]
      if not outerValid or segP.len == 0:
        fillPattern(addr dst[baseOff], rowBytes, esz, constBytes)
        continue
      var curP = 0
      for s in 0 ..< segP.len:
        let p0 = segP[s]
        if p0 > curP:
          fillPattern(addr dst[baseOff + curP * innerBytes],
                      (p0 - curP) * innerBytes, esz, constBytes)
        let sElemOff = (srcOff + (p0 - padB[lastPadAx]) * inner) * esz
        copyMem(addr dst[baseOff + p0 * innerBytes], addr src[sElemOff],
                segLen[s] * innerBytes)
        curP = p0 + segLen[s]
      if curP < outDim:
        fillPattern(addr dst[baseOff + curP * innerBytes],
                    (outDim - curP) * innerBytes, esz, constBytes)
    return result
  var coords = newSeq[int](rank)
  for i in 0..<n:
    decodeCoords(i, outShape, coords)
    var valid = true
    var inOff = 0
    for ax in 0..<rank:
      if x.shape[ax] == 0:
        valid = false
        break
      var ic = coords[ax] - padB[ax]
      if ic < 0 or ic >= x.shape[ax]:
        case mode
        of "constant":
          valid = false
          break
        of "edge":
          ic = clamp(ic, 0, x.shape[ax] - 1)
        of "reflect":
          ic = reflectIndex(ic, x.shape[ax])
        else: discard
      inOff += ic * inStr[ax]
    if valid:
      copyMem(addr dst[i * esz], addr src[inOff * esz], esz)
    else:
      if mode == "constant":
        copyMem(addr dst[i * esz], addr constBytes[0], esz)
      else:
        zeroMem(addr dst[i * esz], esz)

proc evalTile*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let reps = intsOf(inputs[1])
  check(reps.len == x.shape.len, "Tile: repeats length mismatch")
  var outShape = newSeq[int](x.shape.len)
  for i in 0..<x.shape.len:
    check(reps[i] >= 0, "Tile: negative repeat")
    outShape[i] = x.shape[i] * int(reps[i])
  result = newTensorRaw(x.dtype, outShape)
  let n = result.numel
  if n == 0: return
  let esz = dtypeSize(x.dtype)
  let inStr = stridesFor(x.shape)
  let src = cast[ptr UncheckedArray[byte]](addr x.data[0])
  let dst = cast[ptr UncheckedArray[byte]](addr result.data[0])
  var coords = newSeq[int](x.shape.len)
  var inCoords = newSeq[int](x.shape.len)
  for i in 0..<n:
    decodeCoords(i, outShape, coords)
    var inOff = 0
    for ax in 0..<x.shape.len:
      inCoords[ax] = if x.shape[ax] == 0: 0 else: coords[ax] mod x.shape[ax]
      inOff += inCoords[ax] * inStr[ax]
    copyMem(addr dst[i * esz], addr src[inOff * esz], esz)

proc evalExpand*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let targetRaw = intsOf(inputs[1])
  var target = newSeq[int](targetRaw.len)
  for i, v in targetRaw: target[i] = int(v)
  let outShape = broadcastShapes(x.shape, target)
  result = newTensorRaw(x.dtype, outShape)
  let n = result.numel
  if n == 0: return
  let esz = dtypeSize(x.dtype)
  let xStr = broadcastStrides(x.shape, outShape)
  let src = cast[ptr UncheckedArray[byte]](addr x.data[0])
  let dst = cast[ptr UncheckedArray[byte]](addr result.data[0])
  let rank = outShape.len
  var idx = newSeq[int](rank)
  var off = 0
  for i in 0..<n:
    copyMem(addr dst[i * esz], addr src[off * esz], esz)
    for ax in countdown(rank - 1, 0):
      inc idx[ax]
      off += xStr[ax]
      if idx[ax] < outShape[ax]: break
      let over = idx[ax]
      idx[ax] = 0
      off -= over * xStr[ax]

# ---------------------------------------------------------------------------
# Shape / ConstantOfShape / Range / Cast / Identity / Dropout
# ---------------------------------------------------------------------------

proc evalShape*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let rank = x.shape.len
  var start = if op.hasShapeStart: op.shapeStart else: 0
  var stop = if op.hasShapeEnd: op.shapeEnd else: rank
  if start < 0: start += rank
  if stop < 0: stop += rank
  start = clamp(start, 0, rank)
  stop = clamp(stop, 0, rank)
  let length = max(0, stop - start)
  var vals = newSeq[int64](length)
  for i in 0..<length: vals[i] = x.shape[start + i].int64
  fromSlice([length], vals)

proc evalConstantOfShape*(op: Op, inputs: openArray[Tensor]): Tensor =
  let shapeVals = intsOf(inputs[0])
  var shape = newSeq[int](shapeVals.len)
  for i, v in shapeVals: shape[i] = int(v)
  var dt = dtF32
  var raw: uint64 = 0
  if not op.value.isNil:
    dt = op.value.dtype
    if op.value.numel > 0: raw = op.value.getRawVal(0)
  result = newTensorZeroed(dt, shape)
  let n = result.numel
  if n == 0: return
  let esz = dtypeSize(dt)
  if raw == 0: return
  for i in 0..<n:
    copyMem(addr result.data[i * esz], addr raw, esz)

proc evalRange*(op: Op, inputs: openArray[Tensor]): Tensor =
  let start = inputs[0].toFloats()[0]
  let limit = inputs[1].toFloats()[0]
  let delta = inputs[2].toFloats()[0]
  check(delta != 0.0, "Range: delta cannot be zero")
  let dt = promoteDTypes(inputs[0].dtype, promoteDTypes(inputs[1].dtype, inputs[2].dtype))
  let n = max(0, int(ceil((limit - start) / delta)))
  result = newTensorUninit(dt, [n])
  for i in 0..<n:
    let v = start + float64(i) * delta
    let raw = fromF64(dt, v)
    copyMem(addr result.data[i * dtypeSize(dt)], addr raw, dtypeSize(dt))

proc evalCast*(op: Op, inputs: openArray[Tensor]): Tensor =
  inputs[0].convertTo(op.toDType)

# ---------------------------------------------------------------------------
# Resize / Upsample
# ---------------------------------------------------------------------------

proc coordinateToIndex(coord, inLen, outLen: float64, mode: string): float64 =
  case mode
  of "half_pixel": (coord + 0.5) / (outLen / inLen) - 0.5
  of "half_pixel_symmetric":
    let adjustment = outLen / inLen
    let center = inLen / 2.0
    let offset = center * (1.0 - adjustment)
    if outLen > 0:
      (coord + 0.5) / adjustment - 0.5 + offset
    else: 0.0
  of "pytorch_half_pixel":
    if outLen > 1.0: (coord + 0.5) / (outLen / inLen) - 0.5 else: 0.0
  of "align_corners":
    if outLen > 1.0: coord * (inLen - 1.0) / (outLen - 1.0) else: 0.0
  of "asymmetric": coord / (outLen / inLen)
  of "tf_half_pixel_for_nn": (coord + 0.5) / (outLen / inLen)
  else:
    tractError("Resize: unsupported coordinate_transformation_mode " & mode)

type
  Tap = object
    idx: int
    weight: float64

proc axisTaps(inLen, outLen: int, mode, coordMode, nearestMode: string,
              excludeOutside: bool, taps: var seq[seq[Tap]]) =
  taps = newSeq[seq[Tap]](outLen)
  if coordMode == "tf_crop_and_resize":
    tractError("Resize: tf_crop_and_resize (ROI) is not supported")
  for o in 0..<outLen:
    let c = coordinateToIndex(float64(o), float64(inLen), float64(outLen), coordMode)
    if mode == "nearest":
      var idx: float64
      case nearestMode
      of "round_prefer_floor":
        let fl = floor(c)
        idx = if c - fl <= 0.5: fl else: fl + 1.0
      of "round_prefer_ceil":
        idx = floor(c + 0.5)
      of "floor": idx = floor(c)
      of "ceil": idx = ceil(c)
      else: tractError("Resize: unsupported nearest_mode " & nearestMode)
      let i = clamp(int(idx), 0, inLen - 1)
      taps[o] = @[Tap(idx: i, weight: 1.0)]
    elif mode == "linear":
      let lo = int(floor(c))
      let frac = c - float64(lo)
      let hi = lo + 1
      let loIn = lo >= 0 and lo < inLen
      let hiIn = hi >= 0 and hi < inLen
      var wLo = 1.0 - frac
      var wHi = frac
      if excludeOutside:
        if not loIn: wLo = 0.0
        if not hiIn: wHi = 0.0
        let total = wLo + wHi
        if total != 0.0:
          wLo /= total
          wHi /= total
        else:
          let i = clamp(lo, 0, inLen - 1)
          taps[o] = @[Tap(idx: i, weight: 1.0)]
          continue
      var t: seq[Tap]
      if wLo != 0.0:
        t.add Tap(idx: clamp(lo, 0, inLen - 1), weight: wLo)
      if wHi != 0.0:
        t.add Tap(idx: clamp(hi, 0, inLen - 1), weight: wHi)
      taps[o] = t
    else:
      tractError("Resize: unsupported mode " & mode)

proc resizeAxis[T](x: Tensor, axis, outLen: int, mode, coordMode, nearestMode: string,
                   excludeOutside: bool): Tensor =
  let shape = x.shape
  let inLen = shape[axis]
  let outer = prodInts(shape[0 ..< axis])
  let inner = prodInts(shape[axis + 1 ..< shape.len])
  var outShape = shape
  outShape[axis] = outLen
  result = newTensorRaw(x.dtype, outShape)
  let n = result.numel
  if n == 0: return
  var taps: seq[seq[Tap]]
  axisTaps(inLen, outLen, mode, coordMode, nearestMode, excludeOutside, taps)
  let xp = cast[ptr UncheckedArray[T]](addr x.data[0])
  let op64 = cast[ptr UncheckedArray[T]](addr result.data[0])
  for o in 0..<outer:
    let inBase = o * inLen * inner
    let outBase = o * outLen * inner
    for j in 0..<inner:
      for k in 0..<outLen:
        var acc = 0.0
        for t in taps[k]:
          acc += t.weight * float64(xp[inBase + t.idx * inner + j])
        op64[outBase + k * inner + j] = T(acc)

proc evalResize*(op: Op, inputs: openArray[Tensor]): Tensor =
  var x = inputs[0]
  let rank = x.shape.len
  var axes: seq[int]
  if op.hasAxes and op.axes.len > 0:
    axes = normalizeAxes(op.axes, rank)
  else:
    for i in 0..<rank: axes.add i
  var outSizes = newSeq[int](axes.len)
  # sizes input (index 3) has precedence
  var haveSizes = false
  if inputs.len > 3 and not inputs[3].isNil:
    let sv = intsOf(inputs[3])
    if sv.len > 0:
      check(sv.len == axes.len, "Resize: sizes length mismatch")
      for i in 0..<axes.len: outSizes[i] = int(sv[i])
      haveSizes = true
  var scales: seq[float64]
  if not haveSizes:
    var scaleT: Tensor = nil
    if inputs.len > 2 and not inputs[2].isNil: scaleT = inputs[2]
    elif inputs.len == 2 and not inputs[1].isNil: scaleT = inputs[1]
    if scaleT.isNil: tractError("Resize: neither scales nor sizes provided")
    scales = scaleT.toFloats()
    check(scales.len == axes.len, "Resize: scales length mismatch")
    for i in 0..<axes.len:
      check(scales[i] > 0.0, "Resize: scales must be positive")
      outSizes[i] = int(floor(float64(x.shape[axes[i]]) * scales[i] + 1e-9))
  let mode = if op.mode.len > 0: op.mode else: "nearest"
  check(mode in ["nearest", "linear"], "Resize: unsupported mode " & mode)
  let coordMode = if op.coordMode.len > 0: op.coordMode else: "half_pixel"
  let nearestMode = if op.nearestMode.len > 0: op.nearestMode else: "round_prefer_floor"
  var dt = x.dtype
  let back = dt in {dtF16, dtBF16}
  if back:
    x = x.convertTo(dtF32)
    dt = dtF32
  var cur = x
  for i, ax in axes:
    if cur.shape[ax] == outSizes[i]: continue
    var next = newTensorUninit(dt, cur.shape)  # placeholder shape, replaced below
    withNumericType(dt):
      next = resizeAxis[Elem](cur, ax, outSizes[i], mode, coordMode, nearestMode, op.excludeOutside)
    cur = next
  if back:
    return cur.convertTo(inputs[0].dtype)
  cur

proc evalScatterND*(op: Op, inputs: openArray[Tensor]): Tensor =
  let data = inputs[0]
  let idx = inputs[1]
  let updates = inputs[2]
  let rank = data.shape.len
  let idxRank = idx.shape.len
  check(idxRank >= 1, "ScatterND: indices must have rank >= 1")
  let indexDepth = idx.shape[^1]
  check(indexDepth >= 1 and indexDepth <= rank,
        "ScatterND: invalid index depth " & $indexDepth & " for data rank " & $rank)
  let outerCount = prodInts(idx.shape[0 ..< idxRank - 1])
  let sliceLen = prodInts(data.shape[indexDepth ..< rank])
  check(updates.numel == outerCount * sliceLen,
        "ScatterND: updates size mismatch: expected " &
        $(outerCount * sliceLen) & ", got " & $updates.numel)
  result = fromRawBytes(data.dtype, data.shape, data.data)
  let elemSize = dtypeSize(data.dtype)
  let dStrides = strides(data)
  let indices = intsOf(idx)
  let copyBytes = sliceLen * elemSize
  for q in 0 ..< outerCount:
    var base = 0
    for k in 0 ..< indexDepth:
      var iv = int(indices[q * indexDepth + k])
      if iv < 0: iv += data.shape[k]
      check(iv >= 0 and iv < data.shape[k],
            "ScatterND: index " & $iv & " out of bounds on axis " & $k)
      base += iv * dStrides[k]
    check(op.mode in ["", "none"],
          "ScatterND: unsupported reduction '" & op.mode & "'")
    if copyBytes > 0:
      copyMem(addr result.data[base * elemSize],
              unsafeAddr updates.data[q * copyBytes], copyBytes)


proc evalGatherElements*(op: Op, inputs: openArray[Tensor]): Tensor =
  check(inputs.len >= 2 and not inputs[0].isNil and not inputs[1].isNil,
        "GatherElements: requires data and indices")
  let data = inputs[0]
  let idx = inputs[1]
  let rank = data.shape.len
  check(rank >= 1 and idx.shape.len == rank,
        "GatherElements: data and indices must have the same non-zero rank")
  check(idx.dtype in {dtI32, dtI64},
        "GatherElements: indices must be int32 or int64")
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  for d in 0 ..< rank:
    if d != axis:
      check(idx.shape[d] <= data.shape[d],
            "GatherElements: non-axis index dimension " & $d &
            " exceeds data dimension")

  result = newTensorRaw(data.dtype, idx.shape)
  let n = idx.numel
  if n == 0: return
  let indices = intsOf(idx)
  let elemSize = dtypeSize(data.dtype)
  let dStrides = strides(data)
  var coords = newSeq[int](rank)
  for i in 0 ..< n:
    decodeCoords(i, idx.shape, coords)
    var target = int(indices[i])
    if target < 0: target += data.shape[axis]
    check(target >= 0 and target < data.shape[axis],
          "GatherElements: index " & $target & " out of bounds on axis " & $axis)
    var flat = 0
    for d in 0 ..< rank:
      let c = if d == axis: target else: coords[d]
      flat += c * dStrides[d]
    copyMem(addr result.data[i * elemSize],
            unsafeAddr data.data[flat * elemSize], elemSize)


proc evalScatterElements*(op: Op, inputs: openArray[Tensor]): Tensor =
  let data = inputs[0]
  let idx = inputs[1]
  let updates = inputs[2]
  check(op.mode in ["", "none"],
        "ScatterElements: unsupported reduction '" & op.mode & "'")
  let rank = data.shape.len
  check(idx.shape.len == rank and updates.shape == idx.shape,
        "ScatterElements: indices and updates must share data rank")
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  let indices = intsOf(idx)
  let elemSize = dtypeSize(data.dtype)
  let dStrides = strides(data)
  result = fromRawBytes(data.dtype, data.shape, data.data)
  let n = idx.numel
  var coords = newSeq[int](rank)
  for i in 0 ..< n:
    decodeCoords(i, idx.shape, coords)
    var target = int(indices[i])
    if target < 0: target += data.shape[axis]
    check(target >= 0 and target < data.shape[axis],
          "ScatterElements: index " & $target & " out of bounds on axis " & $axis)
    var flat = 0
    for d in 0 ..< rank:
      let c = if d == axis: target else: coords[d]
      check(c < data.shape[d], "ScatterElements: non-axis index out of bounds")
      flat += c * dStrides[d]
    if elemSize > 0:
      copyMem(addr result.data[flat * elemSize], unsafeAddr updates.data[i * elemSize],
              elemSize)


{.pop.}