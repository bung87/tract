## Digital signal processing kernels (ONNX STFT).
import std/math
import errors, dtype, tensor, op

proc stftScalarInt(t: Tensor, what: string): int =
  check(t.dtype in {dtI32, dtI64}, "STFT: " & what & " must be int32 or int64")
  check(t.numel == 1 and
        (t.shape.len == 0 or (t.shape.len == 1 and t.shape[0] == 1)),
        "STFT: " & what & " must be a scalar")
  if t.dtype == dtI64:
    result = int(cast[ptr int64](addr t.data[0])[])
  else:
    result = int(cast[ptr int32](addr t.data[0])[])

proc radix2Plan(n: int, rev: var seq[int], rootsRe, rootsIm: var seq[float64]): bool =
  if n < 1 or (n and (n - 1)) != 0: return false
  var bits = 0
  var v = n
  while v > 1:
    inc bits
    v = v shr 1
  rev = newSeq[int](n)
  for i in 0 ..< n:
    var r = 0
    for b in 0 ..< bits:
      if (i and (1 shl b)) != 0:
        r = r or (1 shl (bits - 1 - b))
    rev[i] = r
  let half = max(1, n div 2)
  rootsRe = newSeq[float64](half)
  rootsIm = newSeq[float64](half)
  for k in 0 ..< half:
    let angle = -2.0 * PI * float64(k) / float64(n)
    rootsRe[k] = cos(angle)
    rootsIm[k] = sin(angle)
  return true

proc runRadix2(workRe, workIm: var seq[float64], n: int,
               rev: seq[int], rootsRe, rootsIm: seq[float64]) =
  for i in 0 ..< n:
    let j = rev[i]
    if i < j:
      swap(workRe[i], workRe[j])
      swap(workIm[i], workIm[j])
  var len = 2
  while len <= n:
    let half = len div 2
    let rootStep = n div len
    var base = 0
    while base < n:
      for j in 0 ..< half:
        let a = base + j
        let b = a + half
        let ti = j * rootStep
        let tr = rootsRe[ti]
        let tim = rootsIm[ti]
        let xr = workRe[b]
        let xi = workIm[b]
        let vr = xr * tr - xi * tim
        let vi = xr * tim + xi * tr
        let ur = workRe[a]
        let ui = workIm[a]
        workRe[a] = ur + vr
        workIm[a] = ui + vi
        workRe[b] = ur - vr
        workIm[b] = ui - vi
      base += len
    len = len shl 1

proc runNaiveDft(workRe, workIm: seq[float64], outRe, outIm: var seq[float64],
                 n, bins: int) =
  for k in 0 ..< bins:
    let angle = -2.0 * PI * float64(k) / float64(n)
    let wr = cos(angle)
    let wi = sin(angle)
    var pr = 1.0
    var pi = 0.0
    var sr = 0.0
    var si = 0.0
    for j in 0 ..< n:
      let xr = workRe[j]
      let xi = workIm[j]
      sr += xr * pr - xi * pi
      si += xr * pi + xi * pr
      let npr = pr * wr - pi * wi
      pi = pr * wi + pi * wr
      pr = npr
    outRe[k] = sr
    outIm[k] = si

proc evalSTFT*(op: Op, inputs: openArray[Tensor]): Tensor =
  check(inputs.len >= 2 and not inputs[0].isNil and not inputs[1].isNil,
        "STFT: requires signal and frame_step")
  let signal = inputs[0]
  check(signal.dtype in {dtF16, dtBF16, dtF32, dtF64},
        "STFT: signal must be a floating point tensor")
  let rank = signal.shape.len
  check(rank in {1, 2, 3}, "STFT: signal must have rank 1, 2 or 3")

  var batch = 1
  var signalLength = signal.shape[0]
  var channels = 1
  var outShape: seq[int]
  if rank == 1:
    outShape = @[]
  else:
    batch = signal.shape[0]
    signalLength = signal.shape[1]
  if rank == 3:
    channels = signal.shape[2]
    check(channels in {1, 2},
          "STFT: rank-3 signal last dimension must be 1 (real) or 2 (complex)")
  let isComplex = channels == 2

  let step = stftScalarInt(inputs[1], "frame_step")
  check(step > 0, "STFT: frame_step must be positive")

  let hasWindow = inputs.len > 2 and not inputs[2].isNil
  let hasFrameLength = inputs.len > 3 and not inputs[3].isNil
  if hasFrameLength:
    check(inputs[3].dtype == inputs[1].dtype,
          "STFT: frame_step and frame_length must have the same dtype")
  var n = signalLength
  if hasFrameLength:
    n = stftScalarInt(inputs[3], "frame_length")
  elif hasWindow:
    let window = inputs[2]
    check(window.shape.len == 1, "STFT: window must be rank 1")
    n = window.shape[0]
  check(n > 0, "STFT: frame_length must be positive")
  check(n <= signalLength,
        "STFT: frame_length must not exceed signal length")

  var windowVals: seq[float64] = @[]
  if hasWindow:
    let window = inputs[2]
    check(window.dtype == signal.dtype, "STFT: window dtype must match signal dtype")
    check(window.shape.len == 1 and window.shape[0] == n,
          "STFT: window length must equal frame_length")
    windowVals = window.toFloats()

  let frames = (signalLength - n) div step + 1
  let bins = if op.onesided: n div 2 + 1 else: n
  if rank == 1:
    outShape = @[frames, bins, 2]
  else:
    outShape = @[batch, frames, bins, 2]
  var outVals = newSeq[float64](batch * frames * bins * 2)
  if outVals.len == 0:
    result = fromSlice[float64](outShape, outVals)
    return if signal.dtype == dtF64: result else: result.convertTo(signal.dtype)

  let signalVals = signal.toFloats()
  var workRe = newSeq[float64](n)
  var workIm = newSeq[float64](n)
  var outRe = newSeq[float64](bins)
  var outIm = newSeq[float64](bins)
  var rev: seq[int]
  var rootsRe, rootsIm: seq[float64]
  let useFft = radix2Plan(n, rev, rootsRe, rootsIm)

  for b in 0 ..< batch:
    for f in 0 ..< frames:
      let startSample = b * signalLength * channels + f * step * channels
      for j in 0 ..< n:
        let si = startSample + j * channels
        var re = signalVals[si]
        var im = if isComplex: signalVals[si + 1] else: 0.0
        if windowVals.len > 0:
          re *= windowVals[j]
          im *= windowVals[j]
        workRe[j] = re
        workIm[j] = im
      if useFft:
        runRadix2(workRe, workIm, n, rev, rootsRe, rootsIm)
        for k in 0 ..< bins:
          outRe[k] = workRe[k]
          outIm[k] = workIm[k]
      else:
        runNaiveDft(workRe, workIm, outRe, outIm, n, bins)
      let frameBase = (b * frames + f) * bins * 2
      for k in 0 ..< bins:
        outVals[frameBase + k * 2] = outRe[k]
        outVals[frameBase + k * 2 + 1] = outIm[k]
  result = fromSlice[float64](outShape, outVals)
  return if signal.dtype == dtF64: result else: result.convertTo(signal.dtype)
