## Shape helpers shared by shape inference and runtime evaluation.
import errors, dim

proc normalizeAxis*(axis, rank: int): int =
  ## Normalize a possibly negative axis against `rank` existing axes.
  var a = axis
  if a < 0: a += rank
  check(a >= 0 and a < rank,
        "axis " & $axis & " out of range for rank " & $rank)
  a

proc normalizeFlattenAxis*(axis, rank: int): int =
  ## Flatten's axis may equal rank (everything goes to the first group).
  var a = axis
  if a < 0: a += rank
  check(a >= 0 and a <= rank, "flatten axis " & $axis & " out of range for rank " & $rank)
  a

proc normalizeAxes*(axes: openArray[int], rank: int): seq[int] =
  ## Normalize a list of axes; duplicates are rejected.
  result = newSeq[int](axes.len)
  for i, ax in axes:
    result[i] = normalizeAxis(ax, rank)
  for i in 0..<result.len:
    for j in i + 1 ..< result.len:
      check(result[i] != result[j], "duplicate axis " & $result[i] & " in axes " & $axes)

proc sortUniqueAxes(axes: seq[int]): seq[int] =
  result = axes
  for i in 0..<result.len:
    for j in i + 1 ..< result.len:
      if result[j] < result[i]: swap(result[i], result[j])

proc prodDims*(dims: openArray[Dim]): Dim =
  result = dimConst(1)
  for d in dims: result = result * d

proc prodInts*(dims: openArray[int]): int =
  result = 1
  for d in dims: result *= d

proc broadcastDims*(a, b: seq[Dim]): seq[Dim] =
  ## Right-aligned NumPy broadcasting on symbolic dimension vectors.
  let n = max(a.len, b.len)
  result = newSeq[Dim](n)
  for i in 0..<n:
    let da = if i < n - a.len: dimConst(1) else: a[i - (n - a.len)]
    let db = if i < n - b.len: dimConst(1) else: b[i - (n - b.len)]
    if da.isConst and da.value == 1:
      result[i] = db
    elif db.isConst and db.value == 1:
      result[i] = da
    elif da.isConst and db.isConst:
      check(da.value == db.value, "cannot broadcast dimensions " & $da & " and " & $db)
      result[i] = da
    else:
      result[i] = da.max(db)

proc inferBroadcastLen*(nA, nB: int): int =
  ## Runtime length of a broadcast axis.
  if nA == nB: nA
  elif nA == 1: nB
  elif nB == 1: nA
  else: -1

proc broadcastShapes*(a, b: openArray[int]): seq[int] =
  ## Runtime (concrete) shape broadcasting.
  let n = max(a.len, b.len)
  result = newSeq[int](n)
  for i in 0..<n:
    let da = if i < n - a.len: 1 else: a[i - (n - a.len)]
    let db = if i < n - b.len: 1 else: b[i - (n - b.len)]
    if da == db: result[i] = da
    elif da == 1: result[i] = db
    elif db == 1: result[i] = da
    else:
      tractError("cannot broadcast shapes " & $a & " and " & $b)

proc computeSliceAxis*(dim: int, startIn, endIn, step: int64): tuple[first: int, count: int] =
  ## ONNX / Python slice bounds along one axis of concrete length `dim`.
  check(step != 0, "slice step cannot be zero")
  let endIsNone = endIn == high(int64) or endIn == low(int64) or
                  endIn == low(int64) + 1 or endIn == 2147483647'i64
  var s = startIn
  var e = endIn
  if s < 0: s += dim.int64
  if not endIsNone and e < 0: e += dim.int64
  if step > 0:
    let first = clamp(s, 0'i64, dim.int64)
    let last = if endIsNone: dim.int64 else: clamp(e, 0'i64, dim.int64)
    if last <= first: return (int(first), 0)
    return (int(first), int((last - first - 1) div step + 1))
  else:
    let first = clamp(s, -1'i64, dim.int64 - 1)
    let last = if endIsNone: -1'i64 else: clamp(e, -1'i64, dim.int64 - 1)
    if first <= last: return (int(first), 0)
    return (int(first), int((first - last - 1) div (-step) + 1))

proc broadcastStrides*(inShape, outShape: openArray[int]): seq[int] =
  ## Row-major strides for reading `inShape` as broadcast to `outShape`.
  check(inShape.len <= outShape.len, "cannot broadcast shape " & $inShape & " to " & $outShape)
  result = newSeq[int](outShape.len)
  var stride = 1
  for i in countdown(outShape.len - 1, 0):
    let di = i - (outShape.len - inShape.len)
    if di < 0:
      result[i] = 0
    else:
      check(inShape[di] == outShape[i] or inShape[di] == 1,
            "cannot broadcast shape " & $inShape & " to " & $outShape)
      if inShape[di] == 1: result[i] = 0
      else: result[i] = stride
      stride *= inShape[di]
