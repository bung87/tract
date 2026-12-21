## CPU kernels for convolution, transposed convolution, pooling and
## normalization layers.
import std/[math, sequtils]
import errors, dtype, tensor, op, shapes
import eval_math

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

type
  SpatialSpec = object
    kernel, strides, dilations, padB, padE, outSp: seq[int]

proc computeOutDim(inDim, k, stride, dilation, pb, pe: int, autoPad: string, ceilMode: bool): int =
  let effK = dilation * (k - 1) + 1
  if autoPad in ["SAME_UPPER", "SAME_LOWER"]:
    return (inDim + stride - 1) div stride
  elif autoPad == "VALID":
    return floorDiv(inDim - effK, stride) + 1
  elif ceilMode:
    # ceil((inDim + pb + pe - effK) / stride) + 1
    let num = inDim + pb + pe - effK
    return floorDiv(num + stride - 1, stride) + 1
  else:
    return floorDiv(inDim + pb + pe - effK, stride) + 1

proc resolveSpec(op: Op, inSp: seq[int], kernel, strides, dilations, pads: seq[int],
                 autoPad: string, ceilMode = false): SpatialSpec =
  let spatial = inSp.len
  result.kernel = kernel
  result.strides = strides
  result.dilations = dilations
  result.padB = newSeq[int](spatial)
  result.padE = newSeq[int](spatial)
  result.outSp = newSeq[int](spatial)
  for i in 0..<spatial:
    var pb = if pads.len == 2 * spatial: pads[i] else: 0
    var pe = if pads.len == 2 * spatial: pads[spatial + i] else: 0
    if autoPad in ["SAME_UPPER", "SAME_LOWER"]:
      let inDim = inSp[i]
      let outDim = (inDim + strides[i] - 1) div strides[i]
      let effK = dilations[i] * (kernel[i] - 1) + 1
      let total = max((outDim - 1) * strides[i] + effK - inDim, 0)
      if autoPad == "SAME_UPPER":
        pb = total div 2
        pe = total - pb
      else:
        pe = total div 2
        pb = total - pe
    elif autoPad == "VALID":
      pb = 0
      pe = 0
    result.padB[i] = pb
    result.padE[i] = pe
    result.outSp[i] = computeOutDim(inSp[i], kernel[i], strides[i], dilations[i],
                                    pb, pe, autoPad, ceilMode)

proc checkSpec(op: Op, spec: SpatialSpec, spatial: int): void =
  check(spec.kernel.len == spatial, opName(op) & ": kernel_shape length mismatch")
  check(spec.strides.len == spatial, opName(op) & ": strides length mismatch")
  check(spec.dilations.len == spatial, opName(op) & ": dilations length mismatch")
  check(spec.padB.len == spatial, opName(op) & ": pads length mismatch")
  for k in spec.kernel: check(k > 0, opName(op) & ": kernel values must be positive")
  for s in spec.strides: check(s > 0, opName(op) & ": strides must be positive")
  for d in spec.dilations: check(d > 0, opName(op) & ": dilations must be positive")

# ---------------------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------------------

proc conv2dKernel[T](xp, wp, bp, outp: ptr UncheckedArray[T],
                     xShape, wShape, outShape: seq[int], group: int,
                     padB, strides, dilations: seq[int]) =
  let N = xShape[0]
  let IC = xShape[1]
  let IH = xShape[2]
  let IW = xShape[3]
  let OC = wShape[0]
  let KH = wShape[2]
  let KW = wShape[3]
  let OH = outShape[2]
  let OW = outShape[3]
  let sh = strides[0]
  let sw = strides[1]
  let dh = dilations[0]
  let dw = dilations[1]
  let pbH = padB[0]
  let pbW = padB[1]
  let icPerGroup = IC div group
  let ocPerGroup = OC div group
  let outPlane = OH * OW
  let inPlane = IH * IW
  # initialise with bias (or zero)
  for n in 0..<N:
    for oc in 0..<OC:
      let b = if bp != nil: bp[oc] else: T(0)
      let base = (n * OC + oc) * outPlane
      for i in 0..<outPlane: outp[base + i] = b
  for n in 0..<N:
    for g in 0..<group:
      for oc0 in 0..<ocPerGroup:
        let oc = g * ocPerGroup + oc0
        let outBase = (n * OC + oc) * outPlane
        let wOCBase = oc * icPerGroup * KH * KW
        for ic0 in 0..<icPerGroup:
          let ic = g * icPerGroup + ic0
          let xCBase = (n * IC + ic) * inPlane
          let wICBase = wOCBase + ic0 * KH * KW
          for kh in 0..<KH:
            let khOff = kh * dh - pbH
            var ohStart = 0
            if khOff < 0: ohStart = (-khOff + sh - 1) div sh
            let maxOh = (IH - 1 - khOff) div sh
            var ohEnd = OH
            if maxOh + 1 < ohEnd: ohEnd = maxOh + 1
            if ohStart >= ohEnd: continue
            for kw in 0..<KW:
              let w = wp[wICBase + kh * KW + kw]
              let base = kw * dw - pbW
              var owStart = 0
              if base < 0: owStart = (-base + sw - 1) div sw
              let maxOw = (IW - 1 - base) div sw
              var owEnd = OW
              if maxOw + 1 < owEnd: owEnd = maxOw + 1
              if owStart >= owEnd: continue
              let xColBase = xCBase + owStart * sw + base
              let oColBase = outBase + owStart
              for oh in ohStart..<ohEnd:
                let ih = oh * sh + khOff
                var xOff = xColBase + ih * IW
                var oOff = oColBase + oh * OW
                var cnt = owEnd - owStart
                while cnt > 0:
                  outp[oOff] = outp[oOff] + w * xp[xOff]
                  xOff += sw
                  inc oOff
                  dec cnt

proc decodeIndex(flat: int, shape: seq[int], coords: var seq[int]) =
  var rem = flat
  for i in countdown(shape.len - 1, 0):
    coords[i] = rem mod shape[i]
    rem = rem div shape[i]

proc convNdKernel[T](xp, wp, bp, outp: ptr UncheckedArray[T],
                     xShape, wShape, outShape: seq[int], group: int,
                     padB, strides, dilations: seq[int]) =
  let spatial = xShape.len - 2
  let N = xShape[0]
  let IC = xShape[1]
  let OC = outShape[1]
  let kSp = wShape[2 ..< wShape.len]
  let outSp = outShape[2 ..< outShape.len]
  let inSp = xShape[2 ..< xShape.len]
  let kNum = prodInts(kSp)
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(outSp)
  let inSpStr = stridesFor(inSp)
  let icPerGroup = IC div group
  let ocPerGroup = OC div group
  for n in 0..<N:
    for oc in 0..<OC:
      let b = if bp != nil: bp[oc] else: T(0)
      let base = (n * OC + oc) * outSpNum
      for i in 0..<outSpNum: outp[base + i] = b
  var kpos = newSeq[int](spatial)
  var opos = newSeq[int](spatial)
  var ipos = newSeq[int](spatial)
  for n in 0..<N:
    for oc in 0..<OC:
      let g = oc div ocPerGroup
      let outBase = (n * OC + oc) * outSpNum
      for ic0 in 0..<icPerGroup:
        let ic = g * icPerGroup + ic0
        let xBase = (n * IC + ic) * inSpNum
        for kFlat in 0..<kNum:
          decodeIndex(kFlat, kSp, kpos)
          let w = wp[(oc * icPerGroup + ic0) * kNum + kFlat]
          for oFlat in 0..<outSpNum:
            decodeIndex(oFlat, outSp, opos)
            var valid = true
            var inOff = 0
            for d in 0..<spatial:
              let p = opos[d] * strides[d] - padB[d] + kpos[d] * dilations[d]
              if p < 0 or p >= inSp[d]:
                valid = false
                break
              inOff += p * inSpStr[d]
            if valid:
              outp[outBase + oFlat] += w * xp[xBase + inOff]

proc evalConv*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let w0 = inputs[1]
  let hasBias = inputs.len > 2 and not inputs[2].isNil
  var dt = promoteDTypes(x0.dtype, w0.dtype)
  if hasBias: dt = promoteDTypes(dt, inputs[2].dtype)
  let outDt = dt
  var x = if x0.dtype == dt: x0 else: x0.convertTo(dt)
  var w = if w0.dtype == dt: w0 else: w0.convertTo(dt)
  var bias: Tensor = nil
  if hasBias: bias = if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt)
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    w = w.convertTo(dtF32)
    if hasBias: bias = bias.convertTo(dtF32)
    dt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "Conv: input rank must be >= 3")
  let group = if op.group > 0: op.group else: 1
  let IC = x.shape[1]
  let OC = w.shape[0]
  check(IC mod group == 0 and OC mod group == 0,
        "Conv: channels (" & $IC & ", " & $OC & ") not divisible by group " & $group)
  var kernel = op.kernelShape
  if kernel.len == 0:
    kernel = w.shape[2 ..< w.shape.len]
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = if op.dilations.len > 0: op.dilations else: newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  let spec = resolveSpec(op, inSp, kernel, strides, dilations, pads, autoPad)
  checkSpec(op, spec, spatial)
  check(w.shape.len == x.shape.len, "Conv: weight rank mismatch")
  check(w.shape[1] == IC div group, "Conv: weight input channels " & $w.shape[1] &
        " != " & $(IC div group))
  if hasBias:
    check(bias.numel == OC, "Conv: bias length " & $bias.numel & " != output channels " & $OC)
  var outShape = @[x.shape[0], OC] & spec.outSp
  for d in outShape: check(d >= 0, "Conv: negative output dimension")
  var outp = newTensorUninit(dt, outShape)
  if outp.numel == 0:
    return (if outDt != dt: outp.convertTo(outDt) else: outp)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let wp = cast[ptr UncheckedArray[Elem]](addr w.data[0])
    let bp = if hasBias: cast[ptr UncheckedArray[Elem]](addr bias.data[0]) else: nil
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    if spatial == 2:
      conv2dKernel[Elem](xp, wp, bp, op64, x.shape, w.shape, outShape, group,
                         spec.padB, spec.strides, spec.dilations)
    else:
      convNdKernel[Elem](xp, wp, bp, op64, x.shape, w.shape, outShape, group,
                         spec.padB, spec.strides, spec.dilations)
  if outDt != dt:
    outp = outp.convertTo(outDt)
  outp

# ---------------------------------------------------------------------------
# Transposed convolution
# ---------------------------------------------------------------------------

proc evalConvTranspose*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let w0 = inputs[1]
  let hasBias = inputs.len > 2 and not inputs[2].isNil
  var dt = promoteDTypes(x0.dtype, w0.dtype)
  if hasBias: dt = promoteDTypes(dt, inputs[2].dtype)
  let outDt = dt
  var x = if x0.dtype == dt: x0 else: x0.convertTo(dt)
  var w = if w0.dtype == dt: w0 else: w0.convertTo(dt)
  var bias: Tensor = nil
  if hasBias: bias = if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt)
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    w = w.convertTo(dtF32)
    if hasBias: bias = bias.convertTo(dtF32)
    dt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "ConvTranspose: input rank must be >= 3")
  let group = if op.group > 0: op.group else: 1
  let N = x.shape[0]
  let IC = x.shape[1]
  let OCg = w.shape[1]
  let OC = OCg * group
  check(w.shape[0] == IC, "ConvTranspose: weight input channels mismatch")
  check(IC mod group == 0, "ConvTranspose: input channels not divisible by group")
  let ICg = IC div group
  var kernel = op.kernelShape
  if kernel.len == 0: kernel = w.shape[2 ..< w.shape.len]
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = if op.dilations.len > 0: op.dilations else: newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  var padB = newSeq[int](spatial)
  var padE = newSeq[int](spatial)
  var outSp = newSeq[int](spatial)
  for i in 0..<spatial:
    let effK = dilations[i] * (kernel[i] - 1) + 1
    var pb = if pads.len == 2 * spatial: pads[i] else: 0
    var pe = if pads.len == 2 * spatial: pads[spatial + i] else: 0
    if op.outputShape.len == spatial:
      outSp[i] = op.outputShape[i]
    elif autoPad in ["SAME_UPPER", "SAME_LOWER"]:
      let outD = inSp[i] * strides[i]
      let total = max((inSp[i] - 1) * strides[i] + effK - outD, 0)
      if autoPad == "SAME_UPPER":
        pb = total div 2; pe = total - pb
      else:
        pe = total div 2; pb = total - pe
      outSp[i] = outD
    elif autoPad == "VALID":
      outSp[i] = (inSp[i] - 1) * strides[i] + effK
    else:
      let outPad = if i < op.outputPadding.len: op.outputPadding[i] else: 0
      outSp[i] = (inSp[i] - 1) * strides[i] + effK - pb - pe + outPad
    padB[i] = pb
    padE[i] = pe
  if hasBias:
    check(bias.numel == OC, "ConvTranspose: bias length mismatch")
  var outShape = @[N, OC] & outSp
  var outp = newTensorUninit(dt, outShape)
  if outp.numel == 0:
    return (if outDt != dt: outp.convertTo(outDt) else: outp)
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(outSp)
  let kSp = w.shape[2 ..^ 1]
  let kNum = prodInts(kSp)
  let outStr = stridesFor(outSp)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let wp = cast[ptr UncheckedArray[Elem]](addr w.data[0])
    let bp = if hasBias: cast[ptr UncheckedArray[Elem]](addr bias.data[0]) else: nil
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    for n in 0..<N:
      for oc in 0..<OC:
        let b = if hasBias: bp[oc] else: Elem(0)
        let base = (n * OC + oc) * outSpNum
        for i in 0..<outSpNum: op64[base + i] = b
    var ipos = newSeq[int](spatial)
    var kpos = newSeq[int](spatial)
    var opos = newSeq[int](spatial)
    for n in 0..<N:
      for g in 0..<group:
        for ic0 in 0..<ICg:
          let ic = g * ICg + ic0
          let xBase = (n * IC + ic) * inSpNum
          for iFlat in 0..<inSpNum:
            decodeIndex(iFlat, inSp, ipos)
            let xv = xp[xBase + iFlat]
            if xv == Elem(0): continue
            for kFlat in 0..<kNum:
              decodeIndex(kFlat, kSp, kpos)
              var valid = true
              var outOff = 0
              for d in 0..<spatial:
                let p = ipos[d] * strides[d] - padB[d] + kpos[d] * dilations[d]
                if p < 0 or p >= outSp[d]:
                  valid = false
                  break
                outOff += p * outStr[d]
              if not valid: continue
              for oc0 in 0..<OCg:
                let oc = g * OCg + oc0
                let wv = wp[(ic * OCg + oc0) * kNum + kFlat]
                op64[(n * OC + oc) * outSpNum + outOff] += xv * wv
  if outDt != dt:
    outp = outp.convertTo(outDt)
  outp

# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------

proc evalMaxPool*(op: Op, inputs: openArray[Tensor], nOutputs: int): seq[Tensor] =
  let x0 = inputs[0]
  let outDt = x0.dtype
  var dt = x0.dtype
  var x = x0
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "MaxPool: input rank must be >= 3")
  var kernel = op.kernelShape
  check(kernel.len == spatial, "MaxPool: kernel_shape must have " & $spatial & " entries")
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = if op.dilations.len > 0: op.dilations else: newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  let spec = resolveSpec(op, inSp, kernel, strides, dilations, pads, autoPad, op.ceilMode)
  checkSpec(op, spec, spatial)
  let N = x.shape[0]
  let C = x.shape[1]
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(spec.outSp)
  let inSpStr = stridesFor(inSp)
  var outShape = @[N, C] & spec.outSp
  var outp = newTensorUninit(dt, outShape)
  var idxp = newTensorUninit(dtI64, outShape)
  let wantIdx = nOutputs >= 2
  let kNum = prodInts(kernel)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let ip64 = cast[ptr UncheckedArray[int64]](addr idxp.data[0])
    var oFlat = 0
    var opos = newSeq[int](spatial)
    var kpos = newSeq[int](spatial)
    for n in 0..<N:
      for c in 0..<C:
        let planeBase = (n * C + c) * inSpNum
        for outIdx in 0..<outSpNum:
          decodeIndex(outIdx, spec.outSp, opos)
          var best: Elem
          var bestIdx: int64 = 0
          var found = false
          for kFlat in 0..<kNum:
            decodeIndex(kFlat, kernel, kpos)
            var valid = true
            var inOff = 0
            for d in 0..<spatial:
              let p = opos[d] * strides[d] - spec.padB[d] + kpos[d] * dilations[d]
              if p < 0 or p >= inSp[d]:
                valid = false
                break
              inOff += p * inSpStr[d]
            if not valid: continue
            let v = xp[planeBase + inOff]
            if (not found) or (v > best):
              found = true
              best = v
              if wantIdx: bestIdx = int64(planeBase + inOff)
          if not found:
            when Elem is SomeFloat: best = Elem(-Inf)
            else: best = low(Elem)
          let outPos = (n * C + c) * outSpNum + outIdx
          op64[outPos] = best
          if wantIdx: ip64[outPos] = bestIdx
  var res: seq[Tensor]
  if outDt != dt:
    res = @[outp.convertTo(outDt)]
  else:
    res = @[outp]
  if wantIdx: res.add idxp
  if nOutputs > 2: tractError("MaxPool: unsupported extra outputs")
  res

proc evalAveragePool*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let dt = x0.dtype
  check(dt.isFloat, "AveragePool: only floating point dtypes are supported")
  var x = x0
  var cdt = dt
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    cdt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "AveragePool: input rank must be >= 3")
  var kernel = op.kernelShape
  check(kernel.len == spatial, "AveragePool: kernel_shape must have " & $spatial & " entries")
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  let spec = resolveSpec(op, inSp, kernel, strides, dilations, pads, autoPad, op.ceilMode)
  checkSpec(op, spec, spatial)
  let N = x.shape[0]
  let C = x.shape[1]
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(spec.outSp)
  let inSpStr = stridesFor(inSp)
  var outShape = @[N, C] & spec.outSp
  var outp = newTensorUninit(cdt, outShape)
  let kNum = prodInts(kernel)
  withNumericType(cdt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    var opos = newSeq[int](spatial)
    var kpos = newSeq[int](spatial)
    for n in 0..<N:
      for c in 0..<C:
        let planeBase = (n * C + c) * inSpNum
        for outIdx in 0..<outSpNum:
          decodeIndex(outIdx, spec.outSp, opos)
          var acc = 0.0
          var validCount = 0
          var paddedCount = 0
          for kFlat in 0..<kNum:
            decodeIndex(kFlat, kernel, kpos)
            var valid = true
            var inPad = true
            var inOff = 0
            for d in 0..<spatial:
              let tapsPos = opos[d] * strides[d] + kpos[d]
              if tapsPos < 0 or tapsPos >= inSp[d] + spec.padB[d] + spec.padE[d]:
                inPad = false
              let p = tapsPos - spec.padB[d]
              if p < 0 or p >= inSp[d]:
                valid = false
              else:
                inOff += p * inSpStr[d]
            if inPad: inc paddedCount
            if valid:
              inc validCount
              acc += float64(xp[planeBase + inOff])
          let divisor = if op.countIncludePad: paddedCount else: validCount
          let v = if divisor > 0: acc / float64(divisor) else: 0.0
          op64[(n * C + c) * outSpNum + outIdx] = Elem(v)
  if dt != cdt:
    return outp.convertTo(dt)
  outp

proc evalGlobalPool*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let dt = x0.dtype
  var x = x0
  var cdt = dt
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    cdt = dtF32
  let N = x.shape[0]
  let C = x.shape[1]
  let spNum = prodInts(x.shape[2 ..< x.shape.len])
  var outShape = @[N, C]
  for i in 2..<x.shape.len: outShape.add 1
  var outp = newTensorUninit(cdt, outShape)
  let isMax = op.kind == okGlobalMaxPool
  withNumericType(cdt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    for nc in 0..<N * C:
      let base = nc * spNum
      if isMax:
        var best = xp[base]
        for i in 1..<spNum:
          if xp[base + i] > best: best = xp[base + i]
        op64[nc] = best
      else:
        var acc = 0.0
        for i in 0..<spNum: acc += float64(xp[base + i])
        op64[nc] = Elem(acc / float64(spNum))
  if dt != cdt:
    return outp.convertTo(dt)
  outp

# ---------------------------------------------------------------------------
# BatchNormalization / LayerNormalization
# ---------------------------------------------------------------------------

proc evalBatchNorm*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  var dt = x0.dtype
  var x = x0
  let eps = float64(op.epsilon)
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  var params: array[4, Tensor]
  for i in 0..<4:
    let t = inputs[1 + i]
    params[i] = if t.dtype == dt: t else: t.convertTo(dt)
  let rank = x.shape.len
  check(rank >= 2, "BatchNormalization: input rank must be >= 2")
  let N = x.shape[0]
  let C = x.shape[1]
  let spNum = prodInts(x.shape[2 ..< rank])
  check(params[0].numel == C, "BatchNormalization: scale size mismatch")
  var outp = newTensorUninit(dt, x.shape)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let gp = cast[ptr UncheckedArray[Elem]](addr params[0].data[0])
    let bp = cast[ptr UncheckedArray[Elem]](addr params[1].data[0])
    let mp = cast[ptr UncheckedArray[Elem]](addr params[2].data[0])
    let vp = cast[ptr UncheckedArray[Elem]](addr params[3].data[0])
    for n in 0..<N:
      for c in 0..<C:
        let inv = 1.0 / sqrt(float64(vp[c]) + eps)
        let scale = float64(gp[c])
        let shift = float64(bp[c])
        let mean = float64(mp[c])
        let base = (n * C + c) * spNum
        for i in 0..<spNum:
          let xv = float64(xp[base + i])
          op64[base + i] = Elem((xv - mean) * inv * scale + shift)
  if x0.dtype != dt:
    return outp.convertTo(x0.dtype)
  outp

proc evalLayerNorm*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let axis = normalizeAxis(if op.hasAxis: op.axis else: -1, x0.shape.len)
  var dt = x0.dtype
  var x = x0
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  let shape = x.shape
  let outer = prodInts(shape[0 ..< axis])
  let normDims = shape[axis ..< shape.len]
  let D = prodInts(normDims)
  let eps = float64(op.epsilon)
  let scale = if inputs[1].dtype == dt: inputs[1] else: inputs[1].convertTo(dt)
  let hasBias = inputs.len > 2 and not inputs[2].isNil
  let bias = if hasBias: (if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt))
             else: nil
  let sStr = broadcastStrides(scale.shape, normDims)
  var bStr: seq[int]
  if hasBias: bStr = broadcastStrides(bias.shape, normDims)
  var outp = newTensorUninit(dt, x.shape)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let sp = cast[ptr UncheckedArray[Elem]](addr scale.data[0])
    let bp = if hasBias: cast[ptr UncheckedArray[Elem]](addr bias.data[0]) else: nil
    var idx = newSeq[int](normDims.len)
    for o in 0..<outer:
      let base = o * D
      var mean = 0.0
      for i in 0..<D: mean += float64(xp[base + i])
      mean /= float64(D)
      var variance = 0.0
      for i in 0..<D:
        let d = float64(xp[base + i]) - mean
        variance += d * d
      variance /= float64(D)
      let inv = 1.0 / sqrt(variance + eps)
      # iterate normalised coordinates to compute param offsets
      for f in 0..<D:
        decodeIndex(f, normDims, idx)
        var sOff = 0
        for d in 0..<idx.len: sOff += idx[d] * sStr[d]
        var y = (float64(xp[base + f]) - mean) * inv * float64(sp[sOff])
        if hasBias:
          var bOff = 0
          for d in 0..<idx.len: bOff += idx[d] * bStr[d]
          y += float64(bp[bOff])
        op64[base + f] = Elem(y)
  if x0.dtype != dt:
    return outp.convertTo(x0.dtype)
  outp
