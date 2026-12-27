## Shape and dtype inference for every operator. `inferOp` takes the output
## facts and, when available, the constant values of the inputs.
import std/[math, sequtils]
import errors, dtype, dim, fact, op, shapes, tensor

type
  InputInfo* = object
    present*: bool
    fact*: Fact
    value*: Tensor   ## non-nil when the input is statically known

proc info*(f: Fact, v: Tensor = nil): InputInfo =
  InputInfo(present: true, fact: f, value: v)

proc trackTensorDimVals*(t: Tensor): tuple[ok: bool, vals: seq[Dim]] =
  if t.isNil or t.numel > 4096 or
     t.dtype notin {dtI64, dtI32, dtI16, dtI8, dtU8, dtU16, dtU32, dtU64}:
    return (false, @[])
  let f = t.toFloats()
  result.ok = true
  result.vals = newSeq[Dim](f.len)
  for i, v in f: result.vals[i] = dimConst(int64(v))

proc infoOf(v: Tensor): InputInfo =
  ## Input info for a known constant tensor.
  var ds: seq[Dim]
  for s in v.shape: ds.add dimConst(s.int64)
  let tv = trackTensorDimVals(v)
  let f = Fact(dtype: v.dtype, dims: ds, hasDimVals: tv.ok, dimVals: tv.vals)
  InputInfo(present: true, fact: f, value: v)

proc missingInfo(): InputInfo = InputInfo(present: false)

proc has(inputs: openArray[InputInfo], i: int): bool =
  i < inputs.len and inputs[i].present

proc reqFact(op: Op, inputs: openArray[InputInfo], i: int): Fact =
  if not has(inputs, i):
    tractError(opName(op) & ": missing required input #" & $i)
  inputs[i].fact

proc constInts(op: Op, inputs: openArray[InputInfo], i: int, what: string): seq[int64] =
  let v = inputs[i].value
  if v.isNil:
    tractError(opName(op) & ": " & what & " must be a constant")
  let f = v.toFloats()
  result = newSeq[int64](f.len)
  for j in 0..<f.len:
    result[j] = int64(f[j])

proc constIntsIfPresent(op: Op, inputs: openArray[InputInfo], i: int, what: string): seq[int64] =
  if not has(inputs, i) or inputs[i].value.isNil:
    return @[]
  constInts(op, inputs, i, what)

proc knownInts(op: Op, inputs: openArray[InputInfo], i: int, what: string): tuple[known: bool, vals: seq[int64]] =
  if not has(inputs, i): return (false, @[])
  if not inputs[i].value.isNil:
    return (true, constInts(op, inputs, i, what))
  if inputs[i].fact.hasDimVals:
    var vals = newSeq[int64](inputs[i].fact.dimVals.len)
    for j, d in inputs[i].fact.dimVals:
      if not d.isConst: return (false, @[])
      vals[j] = d.value
    return (true, vals)
  result = (false, @[])

proc scalarInt(op: Op, inputs: openArray[InputInfo], i: int, what: string): int64 =
  let v = constInts(op, inputs, i, what)
  check(v.len == 1, opName(op) & ": " & what & " must hold exactly one value")
  v[0]

proc requireConst(d: Dim, what: string): int =
  if not d.isConst:
    tractError(what & " must be a concrete dimension, got " & $d)
  int(d.value)

proc checkRankAtLeast(op: Op, f: Fact, r: int, what = "input"): void =
  check(f.dims.len >= r, opName(op) & ": " & what & " must have rank >= " & $r &
        ", got shape " & $f.dims)

proc rankCheck(op: Op, f: Fact, r: int, what = "input"): void =
  check(f.dims.len == r, opName(op) & ": " & what & " must have rank " & $r &
        ", got shape " & $f.dims)

# ---------------------------------------------------------------------------
# Element-wise
# ---------------------------------------------------------------------------

proc inferUnary(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  var dt = x.dtype
  if op.kind == okNot: dt = dtBool
  @[Fact(dtype: dt, dims: x.dims)]

proc inferBinary(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let a = reqFact(op, inputs, 0)
  let b = reqFact(op, inputs, 1)
  let dims = broadcastDims(a.dims, b.dims)
  var dt: DType
  if op.kind in {okEqual, okGreater, okGreaterOrEqual, okLess, okLessOrEqual,
                 okAnd, okOr, okXor}:
    dt = dtBool
  else:
    dt = promoteDTypes(a.dtype, b.dtype)
  @[Fact(dtype: dt, dims: dims)]

proc inferVariadic(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  check(inputs.len >= 1, opName(op) & ": needs at least one input")
  var dims = reqFact(op, inputs, 0).dims
  var dt = reqFact(op, inputs, 0).dtype
  for i in 1..<inputs.len:
    if not inputs[i].present: continue
    let f = inputs[i].fact
    dims = broadcastDims(dims, f.dims)
    dt = promoteDTypes(dt, f.dtype)
  @[Fact(dtype: dt, dims: dims)]

proc inferWhere(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let c = reqFact(op, inputs, 0)
  let x = reqFact(op, inputs, 1)
  let y = reqFact(op, inputs, 2)
  var dims = broadcastDims(c.dims, x.dims)
  dims = broadcastDims(dims, y.dims)
  @[Fact(dtype: promoteDTypes(x.dtype, y.dtype), dims: dims)]

# ---------------------------------------------------------------------------
# Softmax
# ---------------------------------------------------------------------------

proc inferSoftmax(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  if op.fusedAdd:
    discard reqFact(op, inputs, 1)
  let axis = if op.hasAxis: normalizeAxis(op.axis, x.dims.len) else: x.dims.len - 1
  discard axis
  @[x]

# ---------------------------------------------------------------------------
# MatMul / Gemm
# ---------------------------------------------------------------------------

proc matMulOutDims(op: Op, a, b: seq[Dim]): seq[Dim] =
  check(a.len >= 1 and b.len >= 1, opName(op) & ": inputs must have rank >= 1")
  var ad = a
  var bd = b
  var aWasVec = false
  var bWasVec = false
  if ad.len == 1:
    ad = @[dimConst(1)] & ad
    aWasVec = true
  if bd.len == 1:
    bd = bd & @[dimConst(1)]
    bWasVec = true
  let ka = ad[^1]
  let kb = bd[^2]
  if ka.isConst and kb.isConst:
    check(ka.value == kb.value, opName(op) & ": contracting dimensions mismatch: " &
          $ka & " and " & $kb)
  let batch = broadcastDims(ad[0 ..< ad.len - 2], bd[0 ..< bd.len - 2])
  result = batch
  if not aWasVec: result.add ad[^2]
  if not bWasVec: result.add bd[^1]

proc inferMatMul(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let a = reqFact(op, inputs, 0)
  let b = reqFact(op, inputs, 1)
  let dims = matMulOutDims(op, a.dims, b.dims)
  @[Fact(dtype: promoteDTypes(a.dtype, b.dtype), dims: dims)]

proc inferGemm(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  ## `Gemm` from ONNX always has rank-2 A and B. Optimizer-fused Gemm nodes may
  ## also carry leading batch dimensions on A (preserving MatMul output rank).
  let a = reqFact(op, inputs, 0)
  let b = reqFact(op, inputs, 1)
  check(a.dims.len >= 2, "Gemm: A must have rank >= 2")
  rankCheck(op, b, 2, "B")
  let aLast2 = a.dims.len - 2
  let kA = if op.transA: a.dims[aLast2] else: a.dims[aLast2 + 1]
  let kB = if op.transB: b.dims[1] else: b.dims[0]
  if kA.isConst and kB.isConst:
    check(kA.value == kB.value, "Gemm: contracting dimensions mismatch: " & $kA & " and " & $kB)
  let m = if op.transA: a.dims[aLast2 + 1] else: a.dims[aLast2]
  let n = if op.transB: b.dims[0] else: b.dims[1]
  var dt = promoteDTypes(a.dtype, b.dtype)
  if has(inputs, 2) and inputs[2].present:
    dt = promoteDTypes(dt, inputs[2].fact.dtype)
  var outDims: seq[Dim]
  for i in 0 ..< aLast2: outDims.add a.dims[i]
  outDims.add m
  outDims.add n
  @[Fact(dtype: dt, dims: outDims)]

# ---------------------------------------------------------------------------
# Convolution / pooling
# ---------------------------------------------------------------------------

proc spatialAttrs(op: Op, spatial: int): tuple[strides, dilations, pads: seq[int], autoPad: string] =
  result.strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  result.dilations = if op.dilations.len > 0: op.dilations else: newSeqWith(spatial, 1)
  result.pads = if op.pads.len == 2 * spatial: op.pads else: newSeqWith(2 * spatial, 0)
  result.autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  check(result.strides.len == spatial, opName(op) & ": strides length mismatch")
  check(result.dilations.len == spatial, opName(op) & ": dilations length mismatch")
  for s in result.strides: check(s > 0, opName(op) & ": strides must be positive")
  for d in result.dilations: check(d > 0, opName(op) & ": dilations must be positive")

proc convSpatialOutDim(op: Op, inDim: Dim, k, stride, dilation, padBegin, padEnd: int,
                       autoPad: string, ceilMode = false): Dim =
  if autoPad in ["SAME_UPPER", "SAME_LOWER"]:
    return ceilDivConst(inDim, stride.int64)
  elif autoPad == "VALID":
    let effK = dilation * (k - 1) + 1
    return (inDim - effK) div stride + 1
  let effK = dilation * (k - 1) + 1
  if ceilMode:
    # ceil((in + pb + pe - effK) / stride) + 1
    let num = inDim + padBegin + padEnd - effK
    return ((num + (stride - 1)) div stride) + 1
  (inDim + padBegin + padEnd - effK) div stride + 1

proc inferConv(op: Op, inputs: openArray[InputInfo], transposed: bool): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let w = reqFact(op, inputs, 1)
  check(x.dims.len >= 3, opName(op) & ": input must have rank >= 3, got " & $x.dims)
  let spatial = x.dims.len - 2
  check(w.dims.len == x.dims.len, opName(op) & ": weight rank mismatch: input " &
        $x.dims & ", weight " & $w.dims)
  var kernel = op.kernelShape
  if kernel.len == 0:
    kernel = newSeq[int](spatial)
    for i in 0..<spatial:
      kernel[i] = requireConst(w.dims[2 + i], opName(op) & ": kernel dimension")
  check(kernel.len == spatial, opName(op) & ": kernel_shape length mismatch")
  let (strides, dilations, pads, autoPad) = spatialAttrs(op, spatial)
  let group = if op.group > 0: op.group else: 1
  var dt = promoteDTypes(x.dtype, w.dtype)
  if has(inputs, 2) and inputs[2].present:
    dt = promoteDTypes(dt, inputs[2].fact.dtype)
  var outDims: seq[Dim]
  if not transposed:
    outDims = @[x.dims[0], w.dims[0]]
    for i in 0..<spatial:
      outDims.add convSpatialOutDim(op, x.dims[2 + i], kernel[i], strides[i], dilations[i],
                                    pads[i], pads[spatial + i], autoPad)
  else:
    let outCh = if group == 1: w.dims[1] else: w.dims[1] * group
    outDims = @[x.dims[0], outCh]
    if op.outputShape.len == spatial:
      for i in 0..<spatial:
        outDims.add dimConst(op.outputShape[i].int64)
    else:
      for i in 0..<spatial:
        let inDim = x.dims[2 + i]
        var od: Dim
        if autoPad in ["SAME_UPPER", "SAME_LOWER"]:
          od = inDim * strides[i]
        elif autoPad == "VALID":
          let effK = dilations[i] * (kernel[i] - 1) + 1
          od = (inDim - 1) * strides[i] + effK
        else:
          let outPad = if i < op.outputPadding.len: op.outputPadding[i] else: 0
          let effK = dilations[i] * (kernel[i] - 1) + 1
          od = (inDim - 1) * strides[i] + effK - pads[i] - pads[spatial + i] + outPad
        outDims.add od
  @[Fact(dtype: dt, dims: outDims)]

proc inferPool(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  check(x.dims.len >= 3, opName(op) & ": input must have rank >= 3, got " & $x.dims)
  let spatial = x.dims.len - 2
  if op.kind in {okGlobalAveragePool, okGlobalMaxPool}:
    var dims = @[x.dims[0], x.dims[1]]
    for i in 0..<spatial: dims.add dimConst(1)
    return @[Fact(dtype: x.dtype, dims: dims)]
  var kernel = op.kernelShape
  check(kernel.len == spatial, opName(op) & ": kernel_shape must have " & $spatial &
        " entries, got " & $kernel)
  let (strides, dilations0, pads, autoPad) = spatialAttrs(op, spatial)
  let dilations = if op.kind == okMaxPool: dilations0 else: newSeqWith(spatial, 1)
  var outDims = @[x.dims[0], x.dims[1]]
  for i in 0..<spatial:
    outDims.add convSpatialOutDim(op, x.dims[2 + i], kernel[i], strides[i], dilations[i],
                                  pads[i], pads[spatial + i], autoPad, op.ceilMode)
  result = @[Fact(dtype: x.dtype, dims: outDims)]

# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

proc inferBatchNorm(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  check(x.dims.len >= 2, "BatchNormalization: input rank must be >= 2")
  @[x]

proc inferLayerNorm(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  if op.fusedAdd:
    check(has(inputs, 3) and inputs[3].present,
          "LayerNormalization: fusedAdd requires a 4th residual input")
    let bDims = broadcastDims(x.dims, inputs[3].fact.dims)
    return @[Fact(dtype: x.dtype, dims: bDims)]
  if op.hasAxis:
    discard normalizeAxis(op.axis, x.dims.len)
  @[x]

proc inferLSTM(op: Op, inputs: openArray[InputInfo], nOutputs: int): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let w = reqFact(op, inputs, 1)
  check(x.dims.len == 3, "LSTM: X must be rank 3")
  check(w.dims.len == 3, "LSTM: W must be rank 3")
  let hDim = dimConst(requireConst(w.dims[1], "LSTM 4*H") div 4)
  let yDims = @[x.dims[0], w.dims[0], x.dims[1], hDim]
  var res: seq[Fact] = @[]
  if nOutputs >= 1: res.add Fact(dtype: x.dtype, dims: yDims)
  let stateDims = @[w.dims[0], x.dims[1], hDim]
  if nOutputs >= 2: res.add Fact(dtype: x.dtype, dims: stateDims)
  if nOutputs >= 3: res.add Fact(dtype: x.dtype, dims: stateDims)
  result = res

# ---------------------------------------------------------------------------
# Array / shape manipulation
# ---------------------------------------------------------------------------

proc inferReshape(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  if inputs[1].value.isNil:
    var outDims: seq[Dim] = @[]
    if inputs[1].fact.hasDimVals:
      for i, orig in inputs[1].fact.dimVals:
        if orig.isConst and orig.value == 0 and not op.allowzero:
          check(i < x.dims.len, "Reshape: 0 axis out of range")
          outDims.add x.dims[i]
        elif orig.isConst and orig.value == -1:
          outDims.add dimSym("rs_infer_" & op.name)
        else:
          outDims.add orig
    else:
      let sf = inputs[1].fact
      check(sf.dims.len == 1 and sf.dims[0].isConst,
            "Reshape: cannot infer output rank from shape fact " & $sf.dims)
      for i in 0 ..< int(sf.dims[0].value):
        outDims.add dimSym("rs_dim_" & $i & "_" & op.name)
    return @[Fact(dtype: x.dtype, dims: outDims)]
  let shapeVals = constInts(op, inputs, 1, "shape")
  var outDims = newSeq[Dim](shapeVals.len)
  var inferIdx = -1
  var knownProd = dimConst(1)
  for i, v in shapeVals:
    if v == 0 and not op.allowzero:
      check(i < x.dims.len, "Reshape: 0 at axis " & $i & " but input rank is " & $x.dims.len)
      outDims[i] = x.dims[i]
      knownProd = knownProd * outDims[i]
    elif v == -1:
      check(inferIdx < 0, "Reshape: at most one -1 dimension is allowed")
      inferIdx = i
    elif v < 0:
      tractError("Reshape: invalid target dimension " & $v)
    else:
      outDims[i] = dimConst(v)
      knownProd = knownProd * outDims[i]
  let total = prodDims(x.dims)
  if inferIdx >= 0:
    outDims[inferIdx] = total div knownProd
    # validate concrete shapes where possible
    if outDims[inferIdx].isConst and knownProd.isConst and total.isConst:
      check(knownProd.value * outDims[inferIdx].value == total.value,
            "Reshape: cannot reshape " & $x.dims & " into " & $shapeVals)
  else:
    if total.isConst and knownProd.isConst:
      check(total.value == knownProd.value,
            "Reshape: cannot reshape " & $x.dims & " into " & $shapeVals)
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferFlatten(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let axis = normalizeFlattenAxis(if op.hasAxis: op.axis else: 1, x.dims.len)
  let a = prodDims(x.dims[0 ..< axis])
  let b = prodDims(x.dims[axis ..< x.dims.len])
  @[Fact(dtype: x.dtype, dims: @[a, b])]

proc inferSqueeze(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  var axes: seq[int]
  if has(inputs, 1) and inputs[1].present:
    var raw: seq[int]
    for v in constIntsIfPresent(op, inputs, 1, "axes"): raw.add int(v)
    axes = normalizeAxes(raw, rank)
  else:
    for i, d in x.dims:
      if d.isConst and d.value == 1: axes.add i
  var outDims: seq[Dim]
  for i, d in x.dims:
    if i in axes:
      if d.isConst:
        check(d.value == 1, "Squeeze: axis " & $i & " has dimension " & $d & " != 1")
    else:
      outDims.add d
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferUnsqueeze(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let raw = constInts(op, inputs, 1, "axes")
  let outRank = x.dims.len + raw.len
  var axes: seq[int]
  for a in raw:
    axes.add normalizeAxis(int(a), outRank)
  for i in 0..<axes.len:
    for j in i + 1 ..< axes.len:
      check(axes[i] != axes[j], "Unsqueeze: duplicate axis " & $axes[i])
  var outDims: seq[Dim]
  var src = 0
  for i in 0..<outRank:
    if i in axes: outDims.add dimConst(1)
    else:
      outDims.add x.dims[src]
      inc src
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferTranspose(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  var perm: seq[int]
  if op.hasAxes and op.axes.len > 0:
    check(op.axes.len == rank, "Transpose: perm length " & $op.axes.len & " != rank " & $rank)
    perm = op.axes
  else:
    for i in countdown(rank - 1, 0): perm.add i
  var seen = newSeq[bool](rank)
  for p in perm:
    check(p >= 0 and p < rank, "Transpose: invalid permutation entry " & $p)
    check(not seen[p], "Transpose: duplicate permutation entry " & $p)
    seen[p] = true
  var outDims = newSeq[Dim](rank)
  for i, p in perm: outDims[i] = x.dims[p]
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferConcat(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  var presentInputs: seq[InputInfo]
  for inp in inputs:
    if inp.present: presentInputs.add inp
  check(presentInputs.len >= 1, "Concat: needs at least one input")
  let rank = presentInputs[0].fact.dims.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  var sumAxis = dimConst(0)
  var dt = presentInputs[0].fact.dtype
  var outDims = presentInputs[0].fact.dims
  for k, inp in presentInputs:
    let f = inp.fact
    check(f.dims.len == rank, "Concat '" & op.name & "': input rank mismatch: expected " &
          $rank & " got " & $f.dims & " at input " & $k)
    dt = promoteDTypes(dt, f.dtype)
    for i in 0..<rank:
      if i == axis:
        sumAxis = sumAxis + f.dims[i]
      elif f.dims[i].isConst and outDims[i].isConst:
        check(f.dims[i].value == outDims[i].value,
              "Concat: incompatible dimension at axis " & $i & ": " &
              $outDims[i] & " vs " & $f.dims[i])
  outDims[axis] = sumAxis
  @[Fact(dtype: dt, dims: outDims)]

proc inferSplit(op: Op, inputs: openArray[InputInfo], nOutputs: int): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  check(nOutputs >= 1, "Split: must have at least one output")
  var splits: seq[int]
  if has(inputs, 1) and inputs[1].present:
    for v in constInts(op, inputs, 1, "split"): splits.add int(v)
    check(splits.len == nOutputs, "Split: split sizes count " & $splits.len &
          " != outputs " & $nOutputs)
  else:
    let d = x.dims[axis]
    check(d.isConst, "Split: axis dimension must be concrete when split sizes are omitted")
    check(d.value mod nOutputs == 0, "Split: axis dimension " & $d.value &
          " is not divisible by " & $nOutputs)
    let each = int(d.value div nOutputs)
    for i in 0..<nOutputs: splits.add each
  result = @[]
  var total = 0
  for s in splits:
    total += s
    var dims = x.dims
    dims[axis] = dimConst(s.int64)
    result.add Fact(dtype: x.dtype, dims: dims)
  if x.dims[axis].isConst:
    check(total == x.dims[axis].value, "Split: sum of split sizes " & $total &
          " != axis dimension " & $x.dims[axis].value)

proc inferSlice(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  let startsInfo = knownInts(op, inputs, 1, "starts")
  let endsInfo = knownInts(op, inputs, 2, "ends")
  let axesInfo = knownInts(op, inputs, 3, "axes")
  let stepsInfo = knownInts(op, inputs, 4, "steps")
  if not startsInfo.known or not endsInfo.known:
    let rawAxes = if axesInfo.known: axesInfo.vals else: @[]
    var axes: seq[int]
    if rawAxes.len > 0:
      var ax: seq[int]
      for v in rawAxes: ax.add int(v)
      axes = normalizeAxes(ax, rank)
    else:
      check(inputs[1].fact.dims.len == 1 and inputs[1].fact.dims[0].isConst,
            "Slice: cannot infer sliced axis count from non-constant starts")
      for i in 0 ..< int(inputs[1].fact.dims[0].value): axes.add i
    var outDims = x.dims
    for ax in axes:
      outDims[ax] = dimSym("slice_dim_" & $ax & "_" & op.name)
    return @[Fact(dtype: x.dtype, dims: outDims)]
  let starts = startsInfo.vals
  let ends = endsInfo.vals
  check(starts.len == ends.len, "Slice: starts and ends length mismatch")
  let rawAxes = if has(inputs, 3) and inputs[3].present and axesInfo.known:
                  axesInfo.vals
                else: @[]
  var axes: seq[int]
  if rawAxes.len > 0:
    var ax: seq[int]
    for v in rawAxes: ax.add int(v)
    axes = normalizeAxes(ax, rank)
  else:
    for i in 0..<starts.len: axes.add i
  check(axes.len == starts.len, "Slice: axes length mismatch")
  let rawSteps = if has(inputs, 4) and inputs[4].present and stepsInfo.known:
                   stepsInfo.vals
                 else: @[]
  var steps: seq[int64]
  if rawSteps.len > 0:
    check(rawSteps.len == starts.len, "Slice: steps length mismatch")
    steps = rawSteps
  else:
    for i in 0..<starts.len: steps.add 1
  var outDims = x.dims
  for i in 0..<axes.len:
    let ax = axes[i]
    let d = x.dims[ax]
    let step = steps[i]
    check(step != 0, "Slice: step cannot be zero")
    if d.isConst:
      let dim = int(d.value)
      let r = computeSliceAxis(dim, starts[i], ends[i], step)
      outDims[ax] = dimConst(r.count.int64)
    else:
      let endIsNone = ends[i] == high(int64) or ends[i] == low(int64) or
                      ends[i] == low(int64) + 1 or ends[i] == 2147483647'i64
      if step == 1 and starts[i] == 0 and endIsNone:
        outDims[ax] = d
      elif step > 0 and starts[i] >= 0:
        if endIsNone:
          outDims[ax] = ((d - starts[i]) + (step - 1)) div step
        else:
          outDims[ax] = (d.min(dimConst(ends[i])) - starts[i] + (step - 1)) div step
      else:
        outDims[ax] = dimSym("slice_sym_" & $ax & "_" & op.name)
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferGather(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let data = reqFact(op, inputs, 0)
  let idx = reqFact(op, inputs, 1)
  let rank = data.dims.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: op.gatherAxis, rank)
  var outDims: seq[Dim]
  for i in 0..<axis: outDims.add data.dims[i]
  for d in idx.dims: outDims.add d
  for i in axis + 1 ..< rank: outDims.add data.dims[i]
  @[Fact(dtype: data.dtype, dims: outDims)]

proc inferGatherElements(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let data = reqFact(op, inputs, 0)
  let idx = reqFact(op, inputs, 1)
  let rank = data.dims.len
  check(rank >= 1 and idx.dims.len == rank,
        "GatherElements: data and indices must have the same non-zero rank")
  check(idx.dtype in {dtI32, dtI64},
        "GatherElements: indices must be int32 or int64")
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  for d in 0 ..< rank:
    if d != axis and idx.dims[d].isConst and data.dims[d].isConst:
      check(idx.dims[d].value <= data.dims[d].value,
            "GatherElements: non-axis index dimension " & $d &
            " exceeds data dimension")
  @[Fact(dtype: data.dtype, dims: idx.dims)]

proc stftIntScalarDim(op: Op, inputs: openArray[InputInfo], i: int, what: string): Dim =
  let f = reqFact(op, inputs, i)
  check(f.dtype in {dtI32, dtI64}, "STFT: " & what & " must be int32 or int64")
  let scalarShape = f.dims.len == 0 or
    (f.dims.len == 1 and (not f.dims[0].isConst or f.dims[0].value == 1))
  check(scalarShape, "STFT: " & what & " must be a scalar")
  if not inputs[i].value.isNil:
    let v = scalarInt(op, inputs, i, what)
    check(v > 0, "STFT: " & what & " must be positive")
    return dimConst(v)
  result = dimSym("stft_" & what & "_" & op.name & "_" & $i)

proc inferSTFT(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let signal = reqFact(op, inputs, 0)
  let rank = signal.dims.len
  check(signal.dtype in {dtF16, dtBF16, dtF32, dtF64},
        "STFT: signal must be a floating point tensor")
  check(rank in {1, 2, 3}, "STFT: signal must have rank 1, 2 or 3")
  if rank == 3 and signal.dims[2].isConst:
    check(int(signal.dims[2].value) in {1, 2},
          "STFT: rank-3 signal last dimension must be 1 or 2")

  let signalDim = if rank == 1: signal.dims[0] else: signal.dims[1]
  let stepDim = stftIntScalarDim(op, inputs, 1, "frame_step")
  let hasWindow = has(inputs, 2)
  let hasFrameLength = has(inputs, 3)
  if hasFrameLength:
    check(inputs[3].fact.dtype == inputs[1].fact.dtype,
          "STFT: frame_step and frame_length must have the same dtype")
  var nDim = signalDim
  if hasFrameLength:
    nDim = stftIntScalarDim(op, inputs, 3, "frame_length")
  elif hasWindow:
    nDim = inputs[2].fact.dims[0]

  if hasWindow:
    let wf = inputs[2].fact
    check(wf.dtype == signal.dtype, "STFT: window dtype must match signal dtype")
    check(wf.dims.len == 1, "STFT: window must be rank 1")
    let wDim = wf.dims[0]
    if wDim.isConst: check(wDim.value > 0, "STFT: window length must be positive")
    if hasFrameLength and wDim.isConst and nDim.isConst:
      check(wDim.value == nDim.value,
            "STFT: window length must equal frame_length")

  if nDim.isConst and signalDim.isConst:
    check(nDim.value <= signalDim.value,
          "STFT: frame_length must not exceed signal length")

  let framesDim = (signalDim - nDim) div stepDim + 1
  let binsDim = if op.onesided: nDim div 2 + 1 else: nDim
  var outDims: seq[Dim]
  if rank > 1: outDims.add signal.dims[0]
  outDims.add framesDim
  outDims.add binsDim
  outDims.add dimConst(2)
  @[Fact(dtype: signal.dtype, dims: outDims)]

proc inferPad(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  var axes: seq[int]
  if has(inputs, 3) and inputs[3].present:
    let rawAxes = constIntsIfPresent(op, inputs, 3, "axes")
    if rawAxes.len > 0:
      var ax: seq[int]
      for v in rawAxes: ax.add int(v)
      axes = normalizeAxes(ax, rank)
    else:
      for i in 0..<rank: axes.add i
  else:
    for i in 0..<rank: axes.add i
  var padVals: seq[Dim] = @[]
  if has(inputs, 1) and inputs[1].present and not inputs[1].value.isNil:
    for v in constInts(op, inputs, 1, "pads"): padVals.add dimConst(v)
  elif has(inputs, 1) and inputs[1].fact.hasDimVals:
    padVals = inputs[1].fact.dimVals
  else:
    for i in 0 ..< 2 * axes.len: padVals.add dimSym("pad_v_" & $i & "_" & op.name)
  check(padVals.len == 2 * axes.len, "Pad: pads length " & $padVals.len &
        " != 2 * axes (" & $(2 * axes.len) & ")")
  var outDims = x.dims
  for i, ax in axes:
    let nd = x.dims[ax] + padVals[i] + padVals[axes.len + i]
    if nd.isConst: check(nd.value >= 0, "Pad: negative output dimension on axis " & $ax)
    outDims[ax] = nd
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferTile(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let reps = constInts(op, inputs, 1, "repeats")
  check(reps.len == x.dims.len, "Tile: repeats length mismatch")
  var outDims = x.dims
  for i in 0..<x.dims.len:
    outDims[i] = x.dims[i] * int(reps[i])
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferExpand(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  var targetDims: seq[Dim]
  if has(inputs, 1) and not inputs[1].value.isNil:
    for v in constInts(op, inputs, 1, "shape"): targetDims.add dimConst(v)
  elif has(inputs, 1) and inputs[1].fact.hasDimVals:
    targetDims = inputs[1].fact.dimVals
  else:
    let sf = reqFact(op, inputs, 1)
    check(sf.dims.len == 1 and sf.dims[0].isConst,
          "Expand '" & op.name & "': cannot infer target rank from shape fact " &
          $sf.dims & " for x dims " & $x.dims)
    for i in 0 ..< int(sf.dims[0].value):
      targetDims.add dimSym("exp_dim_" & $i & "_" & op.name)
  @[Fact(dtype: x.dtype, dims: broadcastDims(x.dims, targetDims))]

proc inferShape(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  var start = if op.hasShapeStart: op.shapeStart else: 0
  var stop = if op.hasShapeEnd: op.shapeEnd else: rank
  if start < 0: start += rank
  if stop < 0: stop += rank
  start = clamp(start, 0, rank)
  stop = clamp(stop, 0, rank)
  let length = max(0, stop - start)
  @[Fact(dtype: dtI64, dims: @[dimConst(length.int64)])]

proc inferConstantOfShape(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  var dt = dtF32
  if not op.value.isNil: dt = op.value.dtype
  var dims: seq[Dim]
  if has(inputs, 0) and not inputs[0].value.isNil:
    for v in constInts(op, inputs, 0, "shape"): dims.add dimConst(v)
  elif has(inputs, 0) and inputs[0].fact.hasDimVals:
    dims = inputs[0].fact.dimVals
  else:
    let sf = reqFact(op, inputs, 0)
    check(sf.dims.len == 1 and sf.dims[0].isConst,
          "ConstantOfShape: cannot infer output rank from shape fact " & $sf.dims)
    let nDims = int(sf.dims[0].value)
    for i in 0 ..< nDims: dims.add dimSym("cs_dim_" & $i & "_" & op.name)
  var totalDim = dimConst(1)
  for d in dims: totalDim = totalDim * d
  var hasVals = false
  var vals: seq[Dim] = @[]
  if totalDim.isConst and totalDim.value <= 4096 and not op.value.isNil:
    let fillVal = int64(op.value.toFloats()[0])
    hasVals = true
    vals = newSeq[Dim](int(totalDim.value))
    for i in 0 ..< vals.len: vals[i] = dimConst(fillVal)
  @[Fact(dtype: dt, dims: dims, hasDimVals: hasVals, dimVals: vals)]

proc scalarDimInput(op: Op, inputs: openArray[InputInfo], i: int,
                    what: string): tuple[ok: bool, d: Dim] =
  if has(inputs, i):
    if not inputs[i].value.isNil:
      return (true, dimConst(scalarInt(op, inputs, i, what)))
    if inputs[i].fact.hasDimVals and inputs[i].fact.dimVals.len == 1:
      return (true, inputs[i].fact.dimVals[0])
  result = (false, nil)

proc inferRange(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let sf = reqFact(op, inputs, 0)
  let lf = reqFact(op, inputs, 1)
  let df = reqFact(op, inputs, 2)
  let dt = promoteDTypes(sf.dtype, promoteDTypes(lf.dtype, df.dtype))
  let sD = scalarDimInput(op, inputs, 0, "start")
  let lD = scalarDimInput(op, inputs, 1, "limit")
  let dD = scalarDimInput(op, inputs, 2, "delta")
  var nDim = dimSym("range_len_" & op.name)
  if sD.ok and lD.ok and dD.ok:
    check(not dD.d.isConst or dD.d.value != 0, "Range: delta cannot be zero")
    if dD.d.isConst and dD.d.value > 0:
      nDim = (lD.d - sD.d + dimConst(dD.d.value - 1)) div dD.d
  @[Fact(dtype: dt, dims: @[nDim])]

proc inferCast(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  @[Fact(dtype: op.toDType, dims: x.dims)]

proc inferDropout(op: Op, inputs: openArray[InputInfo], nOutputs: int): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  result = @[x]
  if nOutputs >= 2:
    result.add Fact(dtype: dtBool, dims: x.dims)
  if nOutputs > 2:
    tractError("Dropout: unsupported extra outputs")

proc inferResize(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  var axes: seq[int]
  if op.hasAxes and op.axes.len > 0:
    axes = normalizeAxes(op.axes, rank)
  else:
    for i in 0..<rank: axes.add i
  var outDims = x.dims
  # sizes input (index 3)
  if has(inputs, 3) and inputs[3].present and not inputs[3].value.isNil:
    let sizes = constInts(op, inputs, 3, "sizes")
    check(sizes.len == axes.len, "Resize: sizes length " & $sizes.len &
          " != axes " & $axes.len)
    for i, ax in axes: outDims[ax] = dimConst(sizes[i])
    return @[Fact(dtype: x.dtype, dims: outDims)]
  # scales input: index 2 for Resize >= 11, index 1 for Upsample / Resize 10
  var scalesInfo = -1
  if has(inputs, 2) and inputs[2].present and not inputs[2].value.isNil:
    scalesInfo = 2
  elif inputs.len == 2 and has(inputs, 1) and not inputs[1].value.isNil:
    scalesInfo = 1
  if scalesInfo < 0:
    tractError("Resize: neither scales nor sizes are constant")
  let scalesT = inputs[scalesInfo].value
  let scales = scalesT.toFloats()
  check(scales.len == axes.len, "Resize: scales length " & $scales.len &
        " != axes " & $axes.len)
  for i, ax in axes:
    let scale = scales[i]
    check(scale > 0.0, "Resize: scales must be positive")
    let d = x.dims[ax]
    if d.isConst:
      let outVal = int(floor(float64(d.value) * scale + 1e-9))
      outDims[ax] = dimConst(outVal.int64)
    else:
      let rounded = round(scale)
      if abs(scale - rounded) < 1e-12 and rounded >= 1.0:
        outDims[ax] = d * int(rounded)
      else:
        outDims[ax] = dimSym("resize_dim_" & $ax & "_" & op.name)
  @[Fact(dtype: x.dtype, dims: outDims)]

# ---------------------------------------------------------------------------
# Reductions / indexing
# ---------------------------------------------------------------------------

proc inferArgMinMax(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, rank)
  var outDims: seq[Dim]
  for i in 0..<rank:
    if i == axis:
      if op.keepDims: outDims.add dimConst(1)
    else:
      outDims.add x.dims[i]
  @[Fact(dtype: dtI64, dims: outDims)]

proc inferReduce(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  var axesRaw: seq[int64]
  if has(inputs, 1) and inputs[1].present:
    axesRaw = constIntsIfPresent(op, inputs, 1, "axes")
  if axesRaw.len == 0:
    if op.noopWithEmptyAxes:
      return @[x]
    for i in 0..<rank: axesRaw.add i.int64
  var axes: seq[int]
  for a in axesRaw: axes.add normalizeAxis(int(a), rank)
  var outDims: seq[Dim]
  for i in 0..<rank:
    if i in axes:
      if op.keepDims: outDims.add dimConst(1)
    else:
      outDims.add x.dims[i]
  @[Fact(dtype: x.dtype, dims: outDims)]

proc inferCumSum(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  @[x]

proc inferTopK(op: Op, inputs: openArray[InputInfo], nOutputs: int): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let rank = x.dims.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: -1, rank)
  var outDims = x.dims
  let kd = scalarDimInput(op, inputs, 1, "K")
  if kd.ok:
    outDims[axis] = kd.d
  else:
    outDims[axis] = dimSym("topk_k_" & op.name)
  let valsFact = Fact(dtype: x.dtype, dims: outDims)
  let idxFact = Fact(dtype: dtI64, dims: outDims)
  if nOutputs <= 1: return @[valsFact]
  result = @[valsFact, idxFact]
  for i in 2..<nOutputs: result.add idxFact

proc inferQuantizeLinear(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  var dt = dtU8
  if has(inputs, 2) and inputs[2].present:
    dt = inputs[2].fact.dtype
  @[Fact(dtype: dt, dims: x.dims)]

proc inferDequantizeLinear(op: Op, inputs: openArray[InputInfo]): seq[Fact] =
  let x = reqFact(op, inputs, 0)
  let scale = reqFact(op, inputs, 1)
  @[Fact(dtype: scale.dtype, dims: x.dims)]

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

proc applyDimVals(op: Op, inputs: openArray[InputInfo], res: var seq[Fact]) =
  ## Track element values of small integer vectors so shape arithmetic stays
  ## symbolic and vector lengths stay concrete across inference passes.
  if res.len != 1 or inputs.len == 0: return
  case op.kind
  of okCast, okIdentity, okReshape, okSqueeze, okUnsqueeze, okRound, okFloor, okCeil:
    if inputs[0].present and inputs[0].fact.hasDimVals:
      res[0].dimVals = inputs[0].fact.dimVals
      res[0].hasDimVals = true
  of okSlice:
    if inputs[0].present and inputs[0].fact.hasDimVals and
       inputs[0].fact.dims.len == 1 and not inputs[1].value.isNil and
       not inputs[2].value.isNil:
      let src = inputs[0].fact.dimVals
      let starts = constInts(op, inputs, 1, "starts")
      let ends = constInts(op, inputs, 2, "ends")
      let ax = if has(inputs, 3) and not inputs[3].value.isNil:
                 int(constInts(op, inputs, 3, "axes")[0]) else: 0
      let stepVal = if has(inputs, 4) and not inputs[4].value.isNil:
                      constInts(op, inputs, 4, "steps")[0] else: 1
      if normalizeAxis(ax, 1) == 0 and starts.len == 1:
        let r = computeSliceAxis(src.len, starts[0], ends[0], stepVal)
        if r.count >= 0 and r.count <= 4096:
          var vals: seq[Dim] = @[]
          for k in 0 ..< r.count:
            vals.add src[r.first + k * int(stepVal)]
          res[0].dimVals = vals
          res[0].hasDimVals = true
  of okTranspose:
    if inputs[0].present and inputs[0].fact.hasDimVals and op.hasAxes:
      var dimsOk = true
      var inDims: seq[int] = @[]
      for d in inputs[0].fact.dims:
        if d.isConst: inDims.add int(d.value) else: dimsOk = false
      if dimsOk and inDims.len == op.axes.len and inDims.len >= 1:
        let src = inputs[0].fact.dimVals
        let n = src.len
        if n <= 4096:
          var outDims = newSeq[int](inDims.len)
          var inStrides = newSeq[int](inDims.len)
          var st = 1
          for k in countdown(inDims.len - 1, 0):
            inStrides[k] = st
            st *= inDims[k]
          for i, p in op.axes: outDims[i] = inDims[p]
          var vals = newSeq[Dim](n)
          var oc = newSeq[int](inDims.len)
          for j in 0 ..< n:
            var rem = j
            for k in countdown(inDims.len - 1, 0):
              oc[k] = rem mod outDims[k]
              rem = rem div outDims[k]
            var inFlat = 0
            for i in 0 ..< inDims.len:
              inFlat += oc[i] * inStrides[op.axes[i]]
            vals[j] = src[inFlat]
          res[0].dimVals = vals
          res[0].hasDimVals = true
  of okAdd, okSub, okMul:
    if inputs[0].present and inputs[1].present and
       inputs[0].fact.hasDimVals and inputs[1].fact.hasDimVals:
      let a = inputs[0].fact.dimVals
      let b = inputs[1].fact.dimVals
      let vals = block:
        let kind = op.kind
        var outV: seq[Dim] = @[]
        if (a.len == b.len or a.len == 1 or b.len == 1) and max(a.len, b.len) <= 4096:
          outV = newSeq[Dim](max(a.len, b.len))
          for i in 0 ..< outV.len:
            let va = if a.len == 1: a[0] else: a[i]
            let vb = if b.len == 1: b[0] else: b[i]
            outV[i] = case kind
              of okAdd: va + vb
              of okSub: va - vb
              else: va * vb
        outV
      if vals.len > 0 or (a.len == 1 and b.len == 1):
        res[0].dimVals = vals
        res[0].hasDimVals = true
  of okClip:
    if inputs[0].present and inputs[0].fact.hasDimVals:
      var vals = inputs[0].fact.dimVals
      let minD = scalarDimInput(op, inputs, 1, "min")
      let maxD = scalarDimInput(op, inputs, 2, "max")
      if (not minD.ok or minD.d.isConst) and (not maxD.ok or maxD.d.isConst):
        for i in 0 ..< vals.len:
          if minD.ok: vals[i] = vals[i].max(minD.d)
          if maxD.ok: vals[i] = vals[i].min(maxD.d)
        res[0].dimVals = vals
        res[0].hasDimVals = true
  of okReduceMax:
    if inputs[0].present and inputs[0].fact.hasDimVals and
       inputs[0].fact.dims.len == 1 and inputs[0].fact.dimVals.len in 1 .. 256:
      var m = inputs[0].fact.dimVals[0]
      for i in 1 ..< inputs[0].fact.dimVals.len:
        m = m.max(inputs[0].fact.dimVals[i])
      res[0].dimVals = @[m]
      res[0].hasDimVals = true
  of okShape:
    if inputs[0].present:
      let dims = inputs[0].fact.dims
      let rank = dims.len
      var start = if op.hasShapeStart: op.shapeStart else: 0
      var stop = if op.hasShapeEnd: op.shapeEnd else: rank
      if start < 0: start += rank
      if stop < 0: stop += rank
      start = clamp(start, 0, rank)
      stop = clamp(stop, 0, rank)
      res[0].dimVals = dims[start ..< stop]
      res[0].hasDimVals = true
  of okGather:
    if inputs[0].present and inputs[0].fact.hasDimVals and
       inputs[0].fact.dims.len == 1 and has(inputs, 1) and
       not inputs[1].value.isNil:
      let axis = normalizeAxis(if op.hasAxis: op.axis else: op.gatherAxis, 1)
      if axis == 0:
        let src = inputs[0].fact.dimVals
        var vals: seq[Dim] = @[]
        for iv in constInts(op, inputs, 1, "indices"):
          var idx = int(iv)
          if idx < 0: idx += src.len
          check(idx >= 0 and idx < src.len, "Gather: index out of bounds for dimVals")
          vals.add src[idx]
        res[0].dimVals = vals
        res[0].hasDimVals = true
  of okConcat:
    let rank = inputs[0].fact.dims.len
    let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, max(1, rank))
    if axis == 0 and rank == 1:
      var vals: seq[Dim] = @[]
      var ok = true
      for inp in inputs:
        if not inp.present or not inp.fact.hasDimVals or inp.fact.dims.len != 1:
          ok = false
          break
        vals.add inp.fact.dimVals
      if ok:
        res[0].dimVals = vals
        res[0].hasDimVals = true
  of okWhere:
    if inputs[0].present and inputs[1].present and inputs[2].present:
      var totalDim = dimConst(1)
      for d in res[0].dims: totalDim = totalDim * d
      if totalDim.isConst and totalDim.value >= 1 and totalDim.value <= 4096:
        let n = int(totalDim.value)
        let d1 = inputs[1].fact.hasDimVals
        let d2 = inputs[2].fact.hasDimVals
        let n1 = if d1: inputs[1].fact.dimVals.len else: 0
        let n2 = if d2: inputs[2].fact.dimVals.len else: 0
        if (not d1 or n1 == n or n1 == 1) and (not d2 or n2 == n or n2 == 1):
          var vals = newSeq[Dim](n)
          for i in 0 ..< n:
            let a = if d1: (if n1 == 1: inputs[1].fact.dimVals[0] else: inputs[1].fact.dimVals[i])
                    else: dimSym("where_a_" & $i & "_" & op.name)
            let b = if d2: (if n2 == 1: inputs[2].fact.dimVals[0] else: inputs[2].fact.dimVals[i])
                    else: dimSym("where_b_" & $i & "_" & op.name)
            vals[i] = if a == b: a else: dimSym("where_v_" & $i & "_" & op.name)
          res[0].dimVals = vals
          res[0].hasDimVals = true
  else:
    discard

proc inferOp*(op: Op, inputs: openArray[InputInfo], nOutputs: int): seq[Fact] =
  ## Compute output facts for `op` given input facts/values.
  case op.kind
  of okConst:
    let v = op.value
    var ds: seq[Dim]
    for s in v.shape: ds.add dimConst(s.int64)
    let tv = trackTensorDimVals(v)
    return @[Fact(dtype: v.dtype, dims: ds, hasDimVals: tv.ok, dimVals: tv.vals)]
  of okSource:
    tractError("Source op has no inferred fact; its fact must be supplied")
  of okAdd, okSub, okMul, okDiv, okPow, okMax, okMin, okMod, okPRelu,
     okEqual, okGreater, okGreaterOrEqual, okLess, okLessOrEqual,
     okAnd, okOr, okXor:
    result = inferBinary(op, inputs)
  of okSum, okMean:
    result = inferVariadic(op, inputs)
  of okWhere:
    result = inferWhere(op, inputs)
  of okNeg, okAbs, okReciprocal, okSqrt, okExp, okLog, okCeil, okFloor, okRound, okSign,
     okSin, okCos, okTan, okAsin, okAcos, okAtan, okSinh, okCosh, okSigmoid, okTanh,
     okRelu, okLeakyRelu, okElu, okSelu, okHardSigmoid, okHardSwish, okSoftplus,
     okSoftsign, okGelu, okMish, okSilu, okErf, okNot:
    result = inferUnary(op, inputs)
  of okClip, okIdentity:
    result = @[reqFact(op, inputs, 0)]
  of okIsNaN:
    let x = reqFact(op, inputs, 0)
    check(x.dtype in {dtF16, dtBF16, dtF32, dtF64},
          "IsNaN: input must be a floating point tensor")
    result = @[Fact(dtype: dtBool, dims: x.dims)]
  of okSoftmax, okLogSoftmax:
    result = inferSoftmax(op, inputs)
  of okMatMul:
    result = inferMatMul(op, inputs)
  of okGemm:
    result = inferGemm(op, inputs)
  of okConv:
    result = inferConv(op, inputs, false)
  of okConvTranspose:
    result = inferConv(op, inputs, true)
  of okMaxPool, okAveragePool, okGlobalAveragePool, okGlobalMaxPool:
    result = inferPool(op, inputs)
    if op.kind == okMaxPool and nOutputs >= 2:
      let outF = result[0]
      result = @[outF, Fact(dtype: dtI64, dims: outF.dims)]
      if nOutputs > 2: tractError("MaxPool: unsupported extra outputs")
  of okBatchNorm:
    result = inferBatchNorm(op, inputs)
  of okLayerNorm:
    result = inferLayerNorm(op, inputs)
  of okReshape:
    result = inferReshape(op, inputs)
  of okFlatten:
    result = inferFlatten(op, inputs)
  of okSqueeze:
    result = inferSqueeze(op, inputs)
  of okUnsqueeze:
    result = inferUnsqueeze(op, inputs)
  of okTranspose:
    result = inferTranspose(op, inputs)
  of okConcat:
    result = inferConcat(op, inputs)
  of okSplit:
    result = inferSplit(op, inputs, nOutputs)
  of okSlice:
    result = inferSlice(op, inputs)
  of okGather:
    result = inferGather(op, inputs)
  of okGatherElements:
    result = inferGatherElements(op, inputs)
  of okPad:
    result = inferPad(op, inputs)
  of okTile:
    result = inferTile(op, inputs)
  of okExpand:
    result = inferExpand(op, inputs)
  of okShape:
    result = inferShape(op, inputs)
  of okConstantOfShape:
    result = inferConstantOfShape(op, inputs)
  of okRange:
    result = inferRange(op, inputs)
  of okCast:
    result = inferCast(op, inputs)
  of okDropout:
    result = inferDropout(op, inputs, nOutputs)
  of okResize:
    result = inferResize(op, inputs)
  of okArgMax, okArgMin:
    result = inferArgMinMax(op, inputs)
  of okReduceSum, okReduceMean, okReduceMax, okReduceMin, okReduceProd,
     okReduceL1, okReduceL2, okReduceLogSum, okReduceLogSumExp, okReduceSumSquare:
    result = inferReduce(op, inputs)
  of okCumSum:
    result = inferCumSum(op, inputs)
  of okTopK:
    result = inferTopK(op, inputs, nOutputs)
  of okQuantizeLinear:
    result = inferQuantizeLinear(op, inputs)
  of okDequantizeLinear:
    result = inferDequantizeLinear(op, inputs)
  of okInstanceNorm, okScatterND, okScatterElements:
    result = @[reqFact(op, inputs, 0)]
  of okSTFT:
    result = inferSTFT(op, inputs)
  of okLSTM:
    result = inferLSTM(op, inputs, nOutputs)
  of okRandomNormalLike, okRandomUniformLike:
    let x = reqFact(op, inputs, 0)
    let dt = if op.toDType == dtBool: dtF32 else: op.toDType
    result = @[Fact(dtype: dt, dims: x.dims)]
  of okIf, okLoop:
    tractError("control-flow facts are computed by inferModelFacts")
  applyDimVals(op, inputs, result)
  if result.len != nOutputs:
    tractError(opName(op) & ": expected " & $nOutputs & " outputs, inferred " & $result.len)
