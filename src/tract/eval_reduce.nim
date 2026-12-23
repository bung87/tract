## CPU kernels for reductions, args, cumulative sums, TopK and quantization.
import std/math
import errors, dtype, tensor, op, shapes, eval_math, eval_array

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc evalReduce*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let rank = x0.shape.len
  var axesRaw: seq[int64]
  if inputs.len > 1 and not inputs[1].isNil:
    axesRaw = intsOf(inputs[1])
  if axesRaw.len == 0:
    if op.noopWithEmptyAxes:
      return x0
    for i in 0..<rank: axesRaw.add i.int64
  var redAxes: seq[int]
  for a in axesRaw: redAxes.add normalizeAxis(int(a), rank)
  # sort reduced axes ascending for deterministic traversal
  for i in 0..<redAxes.len:
    for j in i + 1 ..< redAxes.len:
      if redAxes[j] < redAxes[i]: swap(redAxes[i], redAxes[j])
  var outShape: seq[int]
  for i in 0..<rank:
    if i in redAxes:
      if op.keepDims: outShape.add 1
    else:
      outShape.add x0.shape[i]
  var x = x0
  var dt = x0.dtype
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  var outp = newTensorUninit(dt, outShape)
  let outNumel = outp.numel
  var redShape: seq[int]
  for a in redAxes: redShape.add x.shape[a]
  let redTotal = prodInts(redShape)
  # map: for each input axis, its coordinate source:
  #   reduced -> comes from red coords, otherwise from output coords
  var nonRedAxes: seq[int]
  for i in 0..<rank:
    if i notin redAxes: nonRedAxes.add i
  let inStr = stridesFor(x.shape)
  let nRed = redAxes.len
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    var outCoords = newSeq[int](outShape.len)
    var redCoords = newSeq[int](nRed)
    for oFlat in 0..<outNumel:
      decodeCoords(oFlat, outShape, outCoords)
      var baseOff = 0
      var oi = 0
      for ai in 0..<rank:
        if ai in redAxes:
          if op.keepDims: inc oi
        else:
          baseOff += outCoords[oi] * inStr[ai]
          inc oi
      when Elem is SomeFloat:
        var acc = 0.0
        var prodAcc = 1.0
        var best = 0.0
        for rFlat in 0..<redTotal:
          decodeCoords(rFlat, redShape, redCoords)
          var inOff = baseOff
          for j in 0..<nRed:
            inOff += redCoords[j] * inStr[redAxes[j]]
          let v = float64(xp[inOff])
          case op.kind
          of okReduceSum, okReduceMean: acc += v
          of okReduceSumSquare, okReduceL2: acc += v * v
          of okReduceL1: acc += abs(v)
          of okReduceProd: prodAcc *= v
          of okReduceMax:
            if rFlat == 0 or v > best or v != v: best = v
          of okReduceMin:
            if rFlat == 0 or v < best or v != v: best = v
          else: discard
        var res: float64
        case op.kind
        of okReduceSum: res = acc
        of okReduceMean: res = acc / float64(redTotal)
        of okReduceSumSquare: res = acc
        of okReduceL2: res = sqrt(acc)
        of okReduceL1: res = acc
        of okReduceProd: res = prodAcc
        of okReduceMax, okReduceMin: res = best
        of okReduceLogSum:
          var s = 0.0
          for rFlat in 0..<redTotal:
            decodeCoords(rFlat, redShape, redCoords)
            var inOff = baseOff
            for j in 0..<nRed: inOff += redCoords[j] * inStr[redAxes[j]]
            s += float64(xp[inOff])
          res = ln(s)
        of okReduceLogSumExp:
          var mx = -Inf
          for rFlat in 0..<redTotal:
            decodeCoords(rFlat, redShape, redCoords)
            var inOff = baseOff
            for j in 0..<nRed: inOff += redCoords[j] * inStr[redAxes[j]]
            let v = float64(xp[inOff])
            if rFlat == 0 or v > mx: mx = v
          var s = 0.0
          for rFlat in 0..<redTotal:
            decodeCoords(rFlat, redShape, redCoords)
            var inOff = baseOff
            for j in 0..<nRed: inOff += redCoords[j] * inStr[redAxes[j]]
            s += exp(float64(xp[inOff]) - mx)
          res = mx + ln(s)
        else: res = 0.0
        op64[oFlat] = Elem(res)
      else:
        var accI = 0'i64
        var prodI = 1'i64
        var bestI = 0'i64
        for rFlat in 0..<redTotal:
          decodeCoords(rFlat, redShape, redCoords)
          var inOff = baseOff
          for j in 0..<nRed:
            inOff += redCoords[j] * inStr[redAxes[j]]
          let v = int64(xp[inOff])
          case op.kind
          of okReduceSum, okReduceMean: accI += v
          of okReduceSumSquare, okReduceL2, okReduceL1: accI += (if v < 0: -v else: v)
          of okReduceProd: prodI *= v
          of okReduceMax:
            if rFlat == 0 or v > bestI: bestI = v
          of okReduceMin:
            if rFlat == 0 or v < bestI: bestI = v
          else: discard
        var resI: int64
        case op.kind
        of okReduceSum: resI = accI
        of okReduceMean: resI = floorDiv(accI, int64(redTotal))
        of okReduceSumSquare, okReduceL2, okReduceL1: resI = accI
        of okReduceProd: resI = prodI
        of okReduceMax, okReduceMin: resI = bestI
        else: resI = 0
        op64[oFlat] = Elem(resI)
  if x0.dtype != dt:
    return outp.convertTo(x0.dtype)
  outp

proc evalArgMinMax*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let axis = normalizeAxis(if op.hasAxis: op.axis else: 0, x0.shape.len)
  let isMax = op.kind == okArgMax
  let outer = prodInts(x0.shape[0 ..< axis])
  let axisDim = x0.shape[axis]
  let inner = prodInts(x0.shape[axis + 1 ..< x0.shape.len])
  check(axisDim > 0, opName(op) & ": cannot reduce over an empty axis")
  var outShape: seq[int]
  for i, d in x0.shape:
    if i == axis:
      if op.keepDims: outShape.add 1
    else: outShape.add d
  result = newTensorUninit(dtI64, outShape)
  var x = x0
  var dt = x0.dtype
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[int64]](addr result.data[0])
    for o in 0..<outer:
      let oBase = o * axisDim * inner
      for j in 0..<inner:
        var bestIdx = 0
        var bestVal = xp[oBase + j]
        for k in 1..<axisDim:
          let v = xp[oBase + k * inner + j]
          if isMax:
            if v > bestVal or (op.selectLastIndex and v == bestVal):
              bestVal = v
              bestIdx = k
          else:
            if v < bestVal or (op.selectLastIndex and v == bestVal):
              bestVal = v
              bestIdx = k
        op64[o * inner + j] = int64(bestIdx)

proc evalCumSum*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let axisVals = intsOf(inputs[1])
  check(axisVals.len == 1, "CumSum: axis must be a scalar")
  let axis = normalizeAxis(int(axisVals[0]), x.shape.len)
  let outer = prodInts(x.shape[0 ..< axis])
  let axisDim = x.shape[axis]
  let inner = prodInts(x.shape[axis + 1 ..< x.shape.len])
  result = newTensorUninit(x.dtype, x.shape)
  let n = x.numel
  if n == 0: return
  withNumericType(x.dtype):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr result.data[0])
    for o in 0..<outer:
      for j in 0..<inner:
        let lineBase = o * axisDim * inner + j
        var acc = Elem(0)
        if not op.reverse:
          for k in 0..<axisDim:
            let pos = lineBase + k * inner
            if op.exclusive:
              op64[pos] = acc
              acc += xp[pos]
            else:
              acc += xp[pos]
              op64[pos] = acc
        else:
          for k in countdown(axisDim - 1, 0):
            let pos = lineBase + k * inner
            if op.exclusive:
              op64[pos] = acc
              acc += xp[pos]
            else:
              acc += xp[pos]
              op64[pos] = acc

proc evalTopK*(op: Op, inputs: openArray[Tensor], nOutputs: int): seq[Tensor] =
  let x = inputs[0]
  let rank = x.shape.len
  let axis = normalizeAxis(if op.hasAxis: op.axis else: -1, rank)
  let kVals = intsOf(inputs[1])
  check(kVals.len == 1, "TopK: K must be a scalar")
  let K = int(kVals[0])
  check(K >= 0 and K <= x.shape[axis], "TopK: K=" & $K & " out of range for axis dimension " & $x.shape[axis])
  let outer = prodInts(x.shape[0 ..< axis])
  let axisDim = x.shape[axis]
  let inner = prodInts(x.shape[axis + 1 ..< rank])
  var outShape = x.shape
  outShape[axis] = K
  var vals = newTensorUninit(x.dtype, outShape)
  var idxs = newTensorUninit(dtI64, outShape)
  let largest = op.largest
  withNumericType(x.dtype):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let vp = cast[ptr UncheckedArray[Elem]](addr vals.data[0])
    let ip = cast[ptr UncheckedArray[int64]](addr idxs.data[0])
    var used = newSeq[bool](axisDim)
    for o in 0..<outer:
      for j in 0..<inner:
        for u in 0..<axisDim: used[u] = false
        let inBase = o * axisDim * inner + j
        for kk in 0..<K:
          var bestJ = -1
          for jj in 0..<axisDim:
            if used[jj]: continue
            if bestJ < 0:
              bestJ = jj
            else:
              let vj = xp[inBase + jj * inner]
              let vb = xp[inBase + bestJ * inner]
              if largest:
                if vj > vb: bestJ = jj
              else:
                if vj < vb: bestJ = jj
          if bestJ < 0: break
          used[bestJ] = true
          let outPos = (o * K + kk) * inner + j
          vp[outPos] = xp[inBase + bestJ * inner]
          ip[outPos] = int64(bestJ)
  result = @[vals]
  if nOutputs >= 2: result.add idxs

proc evalQuantizeLinear*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let scaleVals = inputs[1].toFloats()
  let hasZp = inputs.len > 2 and not inputs[2].isNil
  var zpVals: seq[float64]
  var outDt = dtU8
  if hasZp:
    outDt = inputs[2].dtype
    zpVals = inputs[2].toFloats()
  else:
    zpVals = @[0.0]
  let rank = x.shape.len
  let axis = if op.hasAxis: normalizeAxis(op.axis, rank) else: 1
  let scaleNum = scaleVals.len
  check(scaleNum == 1 or (axis < rank and scaleNum == x.shape[axis]),
        "QuantizeLinear: scale size " & $scaleNum & " does not match axis dimension")
  let inner = if axis < rank: prodInts(x.shape[axis + 1 ..< rank]) else: 1
  let axisDim = if axis < rank: x.shape[axis] else: 1
  let xf = x.toFloats()
  result = newTensorUninit(outDt, x.shape)
  let osz = dtypeSize(outDt)
  let n = x.numel
  for i in 0..<n:
    var si = 0
    if scaleNum > 1:
      si = (i div inner) mod axisDim
    let zp = if hasZp: (if zpVals.len > 1: zpVals[si] else: zpVals[0]) else: 0.0
    let q = roundHalfEven(xf[i] / scaleVals[si]) + zp
    let raw = fromF64(outDt, q)
    copyMem(addr result.data[i * osz], addr raw, osz)

proc evalDequantizeLinear*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x = inputs[0]
  let scaleT = inputs[1]
  let outDt = scaleT.dtype
  let scaleVals = scaleT.toFloats()
  let hasZp = inputs.len > 2 and not inputs[2].isNil
  var zpVals: seq[float64]
  if hasZp: zpVals = inputs[2].toFloats()
  let rank = x.shape.len
  let axis = if op.hasAxis: normalizeAxis(op.axis, rank) else: 1
  let scaleNum = scaleVals.len
  check(scaleNum == 1 or (axis < rank and scaleNum == x.shape[axis]),
        "DequantizeLinear: scale size mismatch")
  let inner = if axis < rank: prodInts(x.shape[axis + 1 ..< rank]) else: 1
  let axisDim = if axis < rank: x.shape[axis] else: 1
  result = newTensorUninit(outDt, x.shape)
  let osz = dtypeSize(outDt)
  let n = x.numel
  let xdt = x.dtype
  let xsz = dtypeSize(xdt)
  for i in 0..<n:
    var raw: uint64 = 0
    copyMem(addr raw, addr x.data[i * xsz], xsz)
    let xv = toF64(xdt, raw)
    var si = 0
    if scaleNum > 1:
      si = (i div inner) mod axisDim
    let zp = if hasZp: (if zpVals.len > 1: zpVals[si] else: zpVals[0]) else: 0.0
    let y = (xv - zp) * scaleVals[si]
    let outRaw = fromF64(outDt, y)
    copyMem(addr result.data[i * osz], addr outRaw, osz)


{.pop.}