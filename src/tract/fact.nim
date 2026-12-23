## Facts describe a tensor's element type and (possibly symbolic) shape.
## The textual format mirrors tract: `"1,3,224,224,f32"`.
import std/strutils
import errors, dtype, dim

type
  Fact* = object
    dtype*: DType
    ## For small integer tensors (e.g. shape vectors), the symbolic values of
    ## their elements in row-major order. `hasDimVals` distinguishes tracked
    ## values from an untracked tensor (where `dimVals` is empty).
    hasDimVals*: bool
    dimVals*: seq[Dim]
    dims*: seq[Dim]

proc factWithDims*(dtype: DType, dims: openArray[Dim]): Fact =
  Fact(dtype: dtype, dims: @dims)

proc fact*(dtype: DType, dims: openArray[int]): Fact =
  result.dtype = dtype
  result.dims = newSeq[Dim](dims.len)
  for i, d in dims: result.dims[i] = dimConst(d.int64)

proc fact*(dtype: DType): Fact =
  ## Scalar fact (rank 0).
  Fact(dtype: dtype, dims: @[])

proc `$`*(f: Fact): string =
  var parts: seq[string]
  for d in f.dims: parts.add $d
  parts.add $f.dtype
  parts.join(",")

proc toStr*(f: Fact): string = $f

proc rank*(f: Fact): int = f.dims.len

proc dim*(f: Fact, axis: int): Dim =
  let a = if axis < 0: axis + f.dims.len else: axis
  check(a >= 0 and a < f.dims.len, "fact axis out of range: " & $axis)
  f.dims[a]

proc isFullyConcrete*(f: Fact): bool =
  for d in f.dims:
    if not d.isConst: return false
  true

proc concreteShape*(f: Fact): seq[int] =
  result = newSeq[int](f.dims.len)
  for i, d in f.dims:
    result[i] = d.toInt("dimension")

proc numel*(f: Fact): int =
  var n = 1
  for d in f.dims: n *= d.toInt("dimension")
  n

proc parseFactDims(tokens: seq[string]): seq[Dim] =
  result = @[]
  for tok in tokens:
    let t = tok.strip
    if t.len == 0:
      continue
    result.add parseDimToken(t)

proc parseFact*(s: string): Fact =
  ## Parse a fact spec like `"1,3,224,224,f32"` or `"N,3,H,W,f32"`.
  let tokens = s.split(',')
  check(tokens.len >= 1, "empty fact specification")
  var dtypeToken = tokens[^1].strip
  var dimTokens: seq[string]
  try:
    result.dtype = parseDType(dtypeToken)
    dimTokens = @(tokens[0 ..< tokens.len - 1])
  except TractError:
    # Be forgiving and accept a shape-only spec with an implicit f32 dtype.
    result.dtype = dtF32
    dimTokens = @tokens
  result.dims = parseFactDims(dimTokens)

proc parseShape*(s: string): seq[Dim] =
  ## Parse a comma separated shape, e.g. `"1,3,224,224"` or `"N,3,H,W"`.
  let tokens = s.split(',')
  var clean: seq[string]
  for t in tokens:
    if t.strip.len > 0: clean.add t.strip
  result = parseFactDims(clean)

proc dimsStr*(f: Fact): string =
  var parts: seq[string]
  for d in f.dims: parts.add $d
  parts.join("x")

proc withDType*(f: Fact, dt: DType): Fact =
  result = f
  result.dtype = dt
