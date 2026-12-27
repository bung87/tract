## Tests for operators and 1D conv lowering added for Kokoro TTS support.
import std/[math, sequtils]
import tract

proc closeSeq(a, b: seq[float32], tol: float64 = 1e-4) =
  doAssert a.len == b.len, "len mismatch: " & $a.len & " vs " & $b.len
  for i in 0 ..< a.len:
    doAssert abs(float64(a[i]) - float64(b[i])) <= tol,
             "idx " & $i & ": " & $a[i] & " != " & $b[i]

proc scalarBool(v: bool): Tensor = fromRawBytes(dtBool, [], @[byte(if v: 1 else: 0)])
proc scalarF32(v: float32): Tensor = fromSlice([1], [v])

# --- 1D Conv lowered to fast 2D kernels --------------------------------------
block:
  let m = newModel()
  let xE = m.addInput("x", parseFact("1,1,5,f32"))
  let wE = m.addConst(fromSlice([1, 1, 3], @[0.4'f32, -0.2, 0.5]), "w")
  let bE = m.addConst(fromSlice([1], @[0.2'f32]), "b")
  let op = newOp(okConv)
  op.pads = @[1, 1]
  op.strides = @[2]
  op.dilations = @[1]
  op.group = 1
  let yE = m.addNode(op, [xE, wE, bE], 1, "conv1d")
  m.addOutput(yE, "y")
  m.inferModelFacts()
  let x = fromSlice([1, 1, 5], @[0.5'f32, 1.0, -1.5, 2.0, 0.3])
  let direct = runModel(m, [x])[0]
  closeSeq(toSeq[float32](direct), @[0.6'f32, 1.9, 0.94])
  let r = intoRunnable(m)
  let opt = runModel(r.model, [x])[0]
  closeSeq(toSeq[float32](opt), @[0.6'f32, 1.9, 0.94])

# --- InstanceNormalization ---------------------------------------------------
block:
  let m = newModel()
  let xE = m.addInput("x", parseFact("1,2,3,f32"))
  let sE = m.addConst(fromSlice([2], @[2.0'f32, 0.5]), "scale")
  let bE = m.addConst(fromSlice([2], @[0.1'f32, -0.2]), "bias")
  let op = newOp(okInstanceNorm)
  op.epsilon = 1e-5'f32
  let yE = m.addNode(op, [xE, sE, bE], 1, "inorm")
  m.addOutput(yE, "y")
  m.inferModelFacts()
  let x = fromSlice([1, 2, 3], @[0.5'f32, 1.5, -0.5, 2.0, 2.0, 4.0])
  let y = runModel(m, [x])[0]
  closeSeq(toSeq[float32](y),
           @[0.1'f32, 2.549471, -2.349471, -0.553551, -0.553551, 0.507103])

# --- ScatterND & ScatterElements ---------------------------------------------
block:
  let m = newModel()
  let xE = m.addInput("x", parseFact("3,3,f32"))
  let iE = m.addConst(fromSlice([2, 1], @[0'i64, 2]), "idx")
  let uE = m.addConst(fromSlice([2, 3], @[9'f32, 9, 9, 8, 8, 8]), "upd")
  let op = newOp(okScatterND)
  op.mode = "none"
  let yE = m.addNode(op, [xE, iE, uE], 1, "sc")
  m.addOutput(yE, "y")
  m.inferModelFacts()
  let x = zeros(dtF32, [3, 3])
  let y = toSeq[float32](runModel(m, [x])[0])
  doAssert y == @[9'f32, 9, 9, 0, 0, 0, 8, 8, 8]

block:
  let m = newModel()
  let xE = m.addInput("x", parseFact("3,3,f32"))
  let iE = m.addConst(fromSlice([2, 3], @[2'i64, 2, 2, 0, 0, 0]), "idx")
  let uE = m.addConst(fromSlice([2, 3], @[5'f32, 5, 5, 7, 7, 7]), "upd")
  let op = newOp(okScatterElements)
  op.axis = 0
  op.hasAxis = true
  op.mode = "none"
  let yE = m.addNode(op, [xE, iE, uE], 1, "se")
  m.addOutput(yE, "y")
  m.inferModelFacts()
  let x = fromSlice([3, 3], newSeq[float32](9))
  let y = toSeq[float32](runModel(m, [x])[0])
  doAssert y == @[7'f32, 7, 7, 0, 0, 0, 5, 5, 5]

# --- GatherElements -----------------------------------------------------------
template expectGEError(body: untyped) =
  block:
    var raised = false
    try:
      body
    except TractError:
      raised = true
    doAssert raised, "expected TractError for GatherElements case"

block:
  let m = newModel()
  let xE = m.addInput("x", parseFact("3,4,f32"))
  let iE = m.addInput("idx", parseFact("2,4,i64"))
  let op = newOp(okGatherElements)
  op.axis = 1
  op.hasAxis = true
  let yE = m.addNode(op, [xE, iE], 1, "ge")
  m.addOutput(yE, "y")
  m.inferModelFacts()
  let x = fromSlice([3, 4], @[1.0'f32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
  let idx = fromSlice([2, 4], @[0'i64, -1, 2, -4, 1, 3, -2, 0])
  let expected = @[1.0'f32, 4, 3, 1, 6, 8, 7, 5]
  let direct = runModel(m, [x, idx])[0]
  doAssert direct.shape == @[2, 4] and direct.dtype == dtF32
  doAssert toSeq[float32](direct) == expected
  let opt = intoRunnable(m).model
  doAssert toSeq[float32](runModel(opt, [x, idx])[0]) == expected

  # Default axis=0 and a smaller index axis extent.
  let m0 = newModel()
  let x0E = m0.addInput("x", parseFact("4,f32"))
  let i0E = m0.addConst(fromSlice([3], @[3'i32, -1, 0]), "idx")
  let y0E = m0.addNode(newOp(okGatherElements), [x0E, i0E], 1, "ge0")
  m0.addOutput(y0E, "y")
  m0.inferModelFacts()
  let r0 = runModel(m0, [fromSlice([4], @[10.0'f32, 20, 30, 40])])[0]
  doAssert toSeq[float32](r0) == @[40.0'f32, 40, 10]

  # Axis extent in indices may exceed data; non-axis extents may not.
  let m1 = newModel()
  let x1E = m1.addConst(fromSlice([2, 3], @[1.0'f32, 2, 3, 4, 5, 6]), "x")
  let i1E = m1.addInput("idx", parseFact("2,5,i64"))
  let op1 = newOp(okGatherElements)
  op1.axis = -1
  op1.hasAxis = true
  let y1E = m1.addNode(op1, [x1E, i1E], 1, "ge1")
  m1.addOutput(y1E, "y")
  m1.inferModelFacts()
  let idx1 = fromSlice([2, 5], @[0'i64, 2, 1, 0, -1, 2, 0, -1, 1, 1])
  doAssert toSeq[float32](runModel(m1, [idx1])[0]) ==
    @[1.0'f32, 3, 2, 1, 3, 6, 4, 6, 5, 5]

  # 3D int32 data and int32 indices preserve the data dtype.
  var dataVals: seq[int32] = @[]
  for i in 0 ..< 24: dataVals.add int32(i)
  let mr = newModel()
  let xrE = mr.addInput("x", parseFact("2,3,4,i32"))
  let irE = mr.addConst(fromSlice([2, 2, 3], @[
    2'i32, 0, 1, -1, 0, 3, 1, 0, 2, -2, 1, 0]), "idx")
  let opr = newOp(okGatherElements)
  opr.axis = 2
  opr.hasAxis = true
  let yrE = mr.addNode(opr, [xrE, irE], 1, "ger")
  mr.addOutput(yrE, "y")
  mr.inferModelFacts()
  let yr = runModel(mr, [fromSlice([2, 3, 4], dataVals)])[0]
  doAssert yr.dtype == dtI32 and yr.shape == @[2, 2, 3]
  doAssert toSeq[int32](yr) == toSeq[int32](fromSlice([2, 2, 3], @[
    2'i32, 0, 1, 7, 4, 7, 13, 12, 14, 18, 17, 16]))

  # Constant inputs are folded by the optimizer with the same result.
  let mc = newModel()
  let xcE = mc.addConst(fromSlice([3, 4], @[
    1.0'f32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]), "x")
  let icE = mc.addConst(fromSlice([2, 4], @[0'i64, -1, 2, -4, 1, 3, -2, 0]), "idx")
  let ycE = mc.addNode(op, [xcE, icE], 1, "ge_const")
  mc.addOutput(ycE, "y")
  mc.inferModelFacts()
  let optConst = intoRunnable(mc).model
  doAssert toSeq[float32](runModel(optConst, newSeq[Tensor]())[0]) == expected

  # Invalid rank, axis, non-axis extent, dtype, and index values.
  block:
    let bad = newModel()
    let bx = bad.addInput("x", parseFact("3,4,f32"))
    let bi = bad.addInput("i", parseFact("2,i64"))
    discard bad.addNode(op, [bx, bi], 1, "bad")
    expectGEError: bad.inferModelFacts()

  block:
    let bad = newModel()
    let bx = bad.addInput("x", parseFact("3,4,f32"))
    let bi = bad.addInput("i", parseFact("4,2,i64"))
    let bop = newOp(okGatherElements)
    bop.axis = 1
    bop.hasAxis = true
    discard bad.addNode(bop, [bx, bi], 1, "bad_extent")
    expectGEError: bad.inferModelFacts()

  block:
    let bad = newModel()
    let bx = bad.addInput("x", parseFact("3,4,f32"))
    let bi = bad.addInput("i", parseFact("2,2,f32"))
    discard bad.addNode(op, [bx, bi], 1, "bad_dtype")
    expectGEError: bad.inferModelFacts()

  block:
    let bad = newModel()
    let bx = bad.addInput("x", parseFact("f32"))
    let bi = bad.addInput("i", parseFact("i64"))
    discard bad.addNode(op, [bx, bi], 1, "bad_rank0")
    expectGEError: bad.inferModelFacts()

  block:
    let bad = newModel()
    let bx = bad.addInput("x", parseFact("3,4,f32"))
    let bi = bad.addInput("i", parseFact("2,2,i64"))
    let bop = newOp(okGatherElements)
    bop.axis = 2
    bop.hasAxis = true
    discard bad.addNode(bop, [bx, bi], 1, "bad_axis")
    expectGEError: bad.inferModelFacts()

  expectGEError: discard runModel(m, [x, fromSlice([2, 4], @[4'i64, 0, 0, 0, 0, 0, 0, 0])])
  expectGEError: discard runModel(m, [x, fromSlice([2, 4], @[-5'i64, 0, 0, 0, 0, 0, 0, 0])])

# --- STFT ---------------------------------------------------------------------
template expectSTFTError(body: untyped) =
  block:
    var raised = false
    try:
      body
    except TractError:
      raised = true
    doAssert raised, "expected TractError for STFT case"

proc refStft(signal: Tensor, step, n, bins: int, window: seq[float64]): Tensor =
  let rank = signal.shape.len
  let batch = if rank == 1: 1 else: signal.shape[0]
  let sigLen = if rank == 1: signal.shape[0] else: signal.shape[1]
  let channels = if rank == 3: signal.shape[2] else: 1
  let frames = (sigLen - n) div step + 1
  var shape: seq[int]
  if rank == 1: shape = @[frames, bins, 2]
  else: shape = @[batch, frames, bins, 2]
  var outVals = newSeq[float64](shapeNumel(shape))
  let vals = signal.toFloats()
  for b in 0 ..< batch:
    for f in 0 ..< frames:
      for k in 0 ..< bins:
        var sr = 0.0
        var si = 0.0
        for j in 0 ..< n:
          let sample = ((b * sigLen + f * step + j) * channels)
          var re = vals[sample]
          var im = if channels == 2: vals[sample + 1] else: 0.0
          if window.len > 0:
            re *= window[j]
            im *= window[j]
          let angle = -2.0 * PI * float64(k * j) / float64(n)
          let wr = cos(angle)
          let wi = sin(angle)
          sr += re * wr - im * wi
          si += re * wi + im * wr
        let base = ((b * frames + f) * bins + k) * 2
        outVals[base] = sr
        outVals[base + 1] = si
  result = fromSlice[float64](shape, outVals)

proc closeF64Seq(a, b: seq[float64], tol: float64 = 1e-5) =
  doAssert a.len == b.len, "STFT length mismatch"
  for i in 0 ..< a.len:
    doAssert abs(a[i] - b[i]) <= tol,
      "STFT mismatch at " & $i & ": " & $a[i] & " vs " & $b[i]

block:
  var sigVals: seq[float32] = @[]
  for i in 0 ..< 24: sigVals.add float32(i) * 0.25'f32 - 1.0'f32
  let sig = fromSlice([1, 24, 1], sigVals)
  let windowVals = @[0.0'f64, 0.1464, 0.5, 0.8536, 1.0, 0.8536, 0.5, 0.1464]
  let win = fromSlice([8], windowVals).convertTo(dtF32)

  # Window-only input infers frame_length and uses default onesided=1.
  let m1 = newModel()
  let s1E = m1.addInput("signal", parseFact("1,24,1,f32"))
  let st1E = m1.addConst(scalar(4'i64), "step")
  let w1E = m1.addConst(win, "win")
  let stftOp = newOp(okSTFT)
  doAssert stftOp.onesided
  let y1E = m1.addNode(stftOp, [s1E, st1E, w1E], 1, "stft")
  m1.addOutput(y1E, "y")
  m1.inferModelFacts()
  let y1 = runModel(m1, [sig])[0]
  doAssert y1.shape == @[1, 5, 5, 2] and y1.dtype == dtF32
  closeF64Seq(y1.toFloats(), refStft(sig, 4, 8, 5, windowVals).toFloats())
  closeF64Seq(runModel(intoRunnable(m1).model, [sig])[0].toFloats(), y1.toFloats())

  # Window omitted: rectangular window and full spectrum (onesided=0).
  let m2 = newModel()
  let s2E = m2.addInput("signal", parseFact("1,24,1,f32"))
  let st2E = m2.addConst(scalar(4'i32), "step")
  let l2E = m2.addConst(fromSlice([1], @[8'i32]), "len")
  let op2 = newOp(okSTFT)
  op2.onesided = false
  let y2E = m2.addNode(op2, [s2E, st2E, absentEdge(), l2E], 1, "stft")
  m2.addOutput(y2E, "y")
  m2.inferModelFacts()
  let y2 = runModel(m2, [sig])[0]
  doAssert y2.shape == @[1, 5, 8, 2]
  closeF64Seq(y2.toFloats(), refStft(sig, 4, 8, 8, @[]).toFloats())

  # Non-power-of-two frame length exercises the direct DFT fallback.
  let win6Vals = @[0.7'f64, 1.0, 0.8, 0.5, 0.9, 0.6]
  let m3 = newModel()
  let s3E = m3.addInput("signal", parseFact("1,24,1,f32"))
  let st3E = m3.addConst(fromSlice([1], @[4'i32]), "step")
  let w3E = m3.addConst(fromSlice([6], win6Vals.mapIt(float32(it))), "win")
  let y3E = m3.addNode(newOp(okSTFT), [s3E, st3E, w3E], 1, "stft")
  m3.addOutput(y3E, "y")
  m3.inferModelFacts()
  let y3 = runModel(m3, [sig])[0]
  doAssert y3.shape == @[1, 5, 4, 2]
  closeF64Seq(y3.toFloats(), refStft(sig, 4, 6, 4, win6Vals).toFloats())

  # Both window and frame_length omitted: N = signal length, one full frame.
  let shortSig = fromSlice([1, 8, 1], @[1.0'f32, 2, 3, 4, 5, 6, 7, 8])
  let m4 = newModel()
  let s4E = m4.addInput("signal", parseFact("1,8,1,f32"))
  let st4E = m4.addConst(scalar(4'i64), "step")
  let y4E = m4.addNode(newOp(okSTFT), [s4E, st4E], 1, "stft")
  m4.addOutput(y4E, "y")
  m4.inferModelFacts()
  let y4 = runModel(m4, [shortSig])[0]
  doAssert y4.shape == @[1, 1, 5, 2]
  closeF64Seq(y4.toFloats(), refStft(shortSig, 4, 8, 5, @[]).toFloats())

  # Rank-2, rank-1 compatibility, and dynamic non-constant frame_length.
  var sig2Vals: seq[float32] = @[]
  for i in 0 ..< 40: sig2Vals.add float32(i) * 0.125'f32
  let sig2 = fromSlice([2, 20], sig2Vals)
  let m5 = newModel()
  let s5E = m5.addInput("signal", parseFact("2,20,f32"))
  let st5E = m5.addConst(scalar(4'i64), "step")
  let l5E = m5.addInput("frame_length", parseFact("i64"))
  let y5E = m5.addNode(newOp(okSTFT), [s5E, st5E, absentEdge(), l5E], 1, "stft")
  m5.addOutput(y5E, "y")
  m5.inferModelFacts()
  let y5 = runModel(m5, [sig2, scalar(6'i64)])[0]
  doAssert y5.shape == @[2, 4, 4, 2]
  closeF64Seq(y5.toFloats(), refStft(sig2, 4, 6, 4, @[]).toFloats())

  let m1d = newModel()
  let s1dE = m1d.addInput("signal", parseFact("20,f32"))
  let st1dE = m1d.addConst(scalar(4'i64), "step")
  let l1dE = m1d.addConst(scalar(8'i64), "frame_length")
  let y1dE = m1d.addNode(newOp(okSTFT), [s1dE, st1dE, absentEdge(), l1dE], 1, "stft")
  m1d.addOutput(y1dE, "y")
  m1d.inferModelFacts()
  let sig1d = fromSlice([20], sigVals[0 ..< 20])
  let y1d = runModel(m1d, [sig1d])[0]
  doAssert y1d.shape == @[4, 5, 2]
  closeF64Seq(y1d.toFloats(), refStft(sig1d, 4, 8, 5, @[]).toFloats())

  # Complex rank-3 input, full and one-sided spectra.
  var csVals: seq[float32] = @[]
  for i in 0 ..< 16:
    csVals.add float32(i)
    csVals.add float32(i) * 0.5'f32
  let csig = fromSlice([1, 16, 2], csVals)
  for onesided in [false, true]:
    let mc = newModel()
    let scE = mc.addInput("signal", parseFact("1,16,2,f32"))
    let stcE = mc.addConst(scalar(4'i64), "step")
    let wcE = mc.addConst(win, "win")
    let cop = newOp(okSTFT)
    cop.onesided = onesided
    let ycE = mc.addNode(cop, [scE, stcE, wcE], 1, "stft")
    mc.addOutput(ycE, "y")
    mc.inferModelFacts()
    let bins = if onesided: 5 else: 8
    let yc = runModel(mc, [csig])[0]
    doAssert yc.shape == @[1, 3, bins, 2]
    closeF64Seq(yc.toFloats(), refStft(csig, 4, 8, bins, windowVals).toFloats())

  # f64 output dtype and f16 output dtype are preserved.
  let sig64 = sig.convertTo(dtF64)
  let m64 = newModel()
  let s64E = m64.addInput("signal", parseFact("1,24,1,f64"))
  let st64E = m64.addConst(scalar(4'i64), "step")
  let w64E = m64.addConst(fromSlice([8], windowVals), "win")
  let y64E = m64.addNode(newOp(okSTFT), [s64E, st64E, w64E], 1, "stft")
  m64.addOutput(y64E, "y")
  m64.inferModelFacts()
  let y64 = runModel(m64, [sig64])[0]
  doAssert y64.dtype == dtF64
  closeF64Seq(y64.toFloats(), refStft(sig64, 4, 8, 5, windowVals).toFloats(), 1e-10)

  let mf16 = newModel()
  let sfE = mf16.addInput("signal", parseFact("1,8,1,f16"))
  let stfE = mf16.addConst(scalar(4'i64), "step")
  let lfE = mf16.addConst(scalar(4'i64), "frame_length")
  let yfE = mf16.addNode(newOp(okSTFT), [sfE, stfE, absentEdge(), lfE], 1, "stft")
  mf16.addOutput(yfE, "y")
  mf16.inferModelFacts()
  let yf = runModel(mf16, [ones(dtF32, [1, 8, 1]).convertTo(dtF16)])[0]
  doAssert yf.dtype == dtF16

  # Invalid configurations fail with TractError.
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,2,3,4,f32"))
    let stE = m.addConst(scalar(1'i64), "step")
    discard m.addNode(newOp(okSTFT), [sE, stE], 1, "bad")
    expectSTFTError: m.inferModelFacts()
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,8,1,i32"))
    let stE = m.addConst(scalar(1'i64), "step")
    discard m.addNode(newOp(okSTFT), [sE, stE], 1, "bad")
    expectSTFTError: m.inferModelFacts()
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,8,1,f32"))
    let stE = m.addConst(scalar(0'i64), "step")
    discard m.addNode(newOp(okSTFT), [sE, stE], 1, "bad")
    expectSTFTError: m.inferModelFacts()
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,8,1,f32"))
    let stE = m.addConst(scalar(4'i64), "step")
    let lE = m.addConst(scalar(16'i64), "len")
    discard m.addNode(newOp(okSTFT), [sE, stE, absentEdge(), lE], 1, "bad")
    expectSTFTError: m.inferModelFacts()
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,16,1,f32"))
    let stE = m.addConst(scalar(4'i64), "step")
    let wE = m.addConst(ones(dtF32, [6]), "win")
    let lE = m.addConst(scalar(8'i64), "len")
    discard m.addNode(newOp(okSTFT), [sE, stE, wE, lE], 1, "bad")
    expectSTFTError: m.inferModelFacts()
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,16,3,f32"))
    let stE = m.addConst(scalar(4'i64), "step")
    discard m.addNode(newOp(okSTFT), [sE, stE], 1, "bad")
    expectSTFTError: m.inferModelFacts()
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,16,1,f32"))
    let stE = m.addConst(scalar(4.0'f32), "step")
    discard m.addNode(newOp(okSTFT), [sE, stE], 1, "bad")
    expectSTFTError: m.inferModelFacts()
  # Runtime step bounds are also checked for non-constant step tensors.
  block:
    let m = newModel()
    let sE = m.addInput("signal", parseFact("1,16,1,f32"))
    let stE = m.addInput("step", parseFact("i64"))
    discard m.addNode(newOp(okSTFT), [sE, stE], 1, "bad")
    m.inferModelFacts()
    expectSTFTError: discard runModel(m, [fromSlice([1, 16, 1], newSeq[float32](16)), scalar(-2'i64)])

# --- Slice parameters known via dimVals (not direct Const values) -------------
block:
  # Unsqueeze(Const) produces value=nil in InputInfo but exact fact.dimVals.
  # Slice on dim 1 [0:1] followed by Squeeze(axis=1) must infer strict shapes.
  proc unsqScalarConst(m: Model, v: int64, tag: string): Edge =
    let cE = m.addConst(scalar(v), tag & "_c")
    let axE = m.addConst(fromSlice([1], @[0'i64]), tag & "_ax")
    let op = newOp(okUnsqueeze)
    return m.addNode(op, [cE, axE], 1, tag)

  let m = newModel()
  let xE = m.addInput("x", parseFact("1,1025,25,f32"))
  let sE = unsqScalarConst(m, 0, "start")
  let eE = unsqScalarConst(m, 1, "end")
  let aE = unsqScalarConst(m, 1, "axis")
  let stE = unsqScalarConst(m, 1, "step")
  let slOp = newOp(okSlice)
  let slE = m.addNode(slOp, [xE, sE, eE, aE, stE], 1, "slice_dimvals")
  let sqAxE = m.addConst(fromSlice([1], @[1'i64]), "sq_axes")
  let sqE = m.addNode(newOp(okSqueeze), [slE, sqAxE], 1, "squeeze_dim1")
  m.addOutput(sqE, "y")
  m.inferModelFacts()
  doAssert m.outputFact(0).dims == @[dimConst(1), dimConst(25)]
  var xVals: seq[float32] = @[]
  for i in 0 ..< 25 * 1025: xVals.add float32(i)
  let x = fromSlice([1, 1025, 25], xVals)
  let expected = xVals[0 ..< 25]
  closeSeq(toSeq[float32](runModel(m, [x])[0]), expected)
  closeSeq(toSeq[float32](runModel(intoRunnable(m).model, [x])[0]), expected)

# --- LSTM forward and bidirectional ------------------------------------------
block:
  let wVals = @[-0.15'f32, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, -0.15, -0.1,
                -0.05, 0.0, 0.05, 0.1, 0.15, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, -0.15, -0.1, -0.05, 0.0]
  let rVals = @[-0.08'f32, -0.04, 0.0, 0.04, 0.08, -0.08, -0.04, 0.0, 0.04, 0.08, -0.08, -0.04, 0.0, 0.04, 0.08, -0.08,
                -0.04, 0.0, 0.04, 0.08, -0.08, -0.04, 0.0, 0.04, 0.08, -0.08, -0.04, 0.0, 0.04, 0.08, -0.08, -0.04]
  let bVals = @[-0.12'f32, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12, -0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06,
                0.09, 0.12, -0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12, -0.12, -0.09, -0.06, -0.03, 0.0]
  let x = fromSlice([3, 1, 2], @[0.5'f32, -0.3, 0.1, 0.4, -0.2, 0.2])

  let mf = newModel()
  let xf = mf.addInput("x", parseFact("3,1,2,f32"))
  let wf = mf.addConst(fromSlice([1, 8, 2], wVals[0 ..< 16]), "w")
  let rf = mf.addConst(fromSlice([1, 8, 2], rVals[0 ..< 16]), "r")
  let bf = mf.addConst(fromSlice([1, 16], bVals[0 ..< 16]), "b")
  let h0f = mf.addConst(fromSlice([1, 1, 2], @[0.1'f32, 0.2]), "h0")
  let c0f = mf.addConst(fromSlice([1, 1, 2], @[-0.1'f32, -0.2]), "c0")
  let lopF = newOp(okLSTM)
  lopF.mode = "forward"
  let yfE = mf.addNode(lopF, [xf, wf, rf, bf, absentEdge(), h0f, c0f], 3, "lstm")
  mf.addOutput(yfE, "y")
  mf.addOutput(Edge(node: yfE.node, slot: 1), "yh")
  mf.addOutput(Edge(node: yfE.node, slot: 2), "yc")
  mf.inferModelFacts()
  let rfOut = intoRunnable(mf)
  let outF = runModel(rfOut.model, [x])
  closeSeq(toSeq[float32](outF[0]),
           @[0.000404'f32, -0.028872, 0.036485, 0.006543, 0.04102, 0.036726])
  closeSeq(toSeq[float32](outF[1]), @[0.04102'f32, 0.036726])
  closeSeq(toSeq[float32](outF[2]), @[0.08832'f32, 0.079625])
  doAssert outF[0].shape == @[3, 1, 1, 2]

  let mb = newModel()
  let xbE = mb.addInput("x", parseFact("3,1,2,f32"))
  let wb = mb.addConst(fromSlice([2, 8, 2], wVals), "w")
  let rb = mb.addConst(fromSlice([2, 8, 2], rVals), "r")
  let bb = mb.addConst(fromSlice([2, 16], bVals), "b")
  let h0b = mb.addConst(fromSlice([2, 1, 2], @[0.1'f32, 0.2, 0.2, 0.3]), "h0")
  let c0b = mb.addConst(fromSlice([2, 1, 2], @[-0.1'f32, -0.2, -0.1, -0.2]), "c0")
  let lopB = newOp(okLSTM)
  lopB.mode = "bidirectional"
  let ybE = mb.addNode(lopB, [xbE, wb, rb, bb, absentEdge(), h0b, c0b], 3, "lstm")
  mb.addOutput(ybE, "y")
  mb.addOutput(Edge(node: ybE.node, slot: 1), "yh")
  mb.addOutput(Edge(node: ybE.node, slot: 2), "yc")
  mb.inferModelFacts()
  let outB = runModel(mb, [x])
  closeSeq(toSeq[float32](outB[0]),
           @[0.000404'f32, -0.028872, -0.037814, -0.003972,
             0.036485, 0.006543, -0.032383, -0.012394,
             0.04102, 0.036726, -0.01904, -0.040156])
  closeSeq(toSeq[float32](outB[1]),
           @[0.04102'f32, 0.036726, -0.037814, -0.003972])
  doAssert outB[0].shape == @[3, 2, 1, 2]

# --- Random*Like -------------------------------------------------------------
block:
  let m = newModel()
  let xE = m.addInput("x", parseFact("100,f32"))
  let uOp = newOp(okRandomUniformLike)
  uOp.toDType = dtF32
  uOp.alpha = -1.0'f32
  uOp.beta = 1.0'f32
  uOp.seed = 42
  let uE = m.addNode(uOp, [xE], 1, "unif")
  let nOp = newOp(okRandomNormalLike)
  nOp.toDType = dtF32
  nOp.alpha = 0.0'f32
  nOp.beta = 1.0'f32
  nOp.seed = 7
  let nE = m.addNode(nOp, [xE], 1, "norm")
  m.addOutput(uE, "u")
  m.addOutput(nE, "n")
  m.inferModelFacts()
  let x = full(dtF32, [100], 1.0)
  let o1 = runModel(m, [x])
  let o2 = runModel(m, [x])
  doAssert toSeq[float32](o1[0]) == toSeq[float32](o2[0])
  for v in toSeq[float32](o1[0]):
    doAssert v >= -1.0'f32 and v < 1.0'f32

# --- If subgraph branch selection --------------------------------------------
block:
  let thenM = newModel()
  let tx = thenM.addInput("x", parseFact("1,f32"))
  let ten = thenM.addConst(fromSlice([1], @[10.0'f32]), "ten")
  let addE = thenM.addNode(newOp(okAdd), [tx, ten], 1, "add10")
  thenM.addOutput(addE, "out")
  thenM.inferModelFacts()

  let elseM = newModel()
  let ex = elseM.addInput("x", parseFact("1,f32"))
  let three = elseM.addConst(fromSlice([1], @[3.0'f32]), "three")
  let mulE = elseM.addNode(newOp(okMul), [ex, three], 1, "mul3")
  elseM.addOutput(mulE, "out")
  elseM.inferModelFacts()

  let m = newModel()
  let condE = m.addInput("cond", Fact(dtype: dtBool, dims: @[]))
  let xE = m.addInput("x", parseFact("1,f32"))
  let ifE = m.addNode(newOp(okIf), [condE, xE], 1, "if")
  m.nodes[ifE.node].subModels = @[thenM, elseM]
  m.addOutput(ifE, "y")
  m.inferModelFacts()
  let r = intoRunnable(m)
  let tIn = fromSlice([1], @[2.0'f32])
  closeSeq(toSeq[float32](runModel(r.model, [scalarBool(true), tIn])[0]), @[12.0'f32])
  closeSeq(toSeq[float32](runModel(r.model, [scalarBool(false), tIn])[0]), @[6.0'f32])

# --- Loop carried accumulator ------------------------------------------------
block:
  let bodyM = newModel()
  let itE = bodyM.addInput("iter", Fact(dtype: dtI64, dims: @[]))
  let cInE = bodyM.addInput("cond_in", Fact(dtype: dtBool, dims: @[]))
  let accE = bodyM.addInput("acc", Fact(dtype: dtI64, dims: @[]))
  let oneE = bodyM.addConst(scalar(1'i64), "one")
  let plusOne = bodyM.addNode(newOp(okAdd), [itE, oneE], 1, "it_plus_1")
  let newAcc = bodyM.addNode(newOp(okAdd), [accE, plusOne], 1, "acc_add")
  bodyM.addOutput(cInE, "cond_out")
  bodyM.addOutput(newAcc, "acc_out")
  bodyM.inferModelFacts()

  let m = newModel()
  let tripE = m.addConst(scalar(5'i64), "trip")
  let cond0 = m.addConst(scalarBool(true), "cond0")
  let acc0 = m.addConst(scalar(0'i64), "acc0")
  let loopE = m.addNode(newOp(okLoop), [tripE, cond0, acc0], 1, "loop")
  m.nodes[loopE.node].subModels = @[bodyM]
  m.addOutput(loopE, "sum")
  m.inferModelFacts()
  let r = intoRunnable(m)
  let outT = runModel(r.model, [])[0]
  doAssert toSeq[int64](outT) == @[15'i64]


# Runtime Loop input facts are local to the run and must not overwrite the
# shared subgraph's declared facts (so concurrent/repeated runs never fight
# over bodyM.setInputFact).
block:
  let bodyM = newModel()
  let itE = bodyM.addInput("iter", fact(dtI64))
  let cInE = bodyM.addInput("cond_in", fact(dtBool))
  let accE = bodyM.addInput("acc", Fact(dtype: dtF32, dims: @[dimUnknown()]))
  let doubled = bodyM.addNode(newOp(okAdd), [accE, accE], 1, "acc_double")
  bodyM.addOutput(cInE, "cond_out")
  bodyM.addOutput(doubled, "acc_out")
  bodyM.inferModelFacts()

  let m = newModel()
  let tripE = m.addInput("trip", fact(dtI64))
  let cond0 = m.addConst(scalarBool(true), "cond0")
  let acc0 = m.addInput("acc0", Fact(dtype: dtF32, dims: @[dimUnknown()]))
  let loopE = m.addNode(newOp(okLoop), [tripE, cond0, acc0], 1, "loop")
  m.nodes[loopE.node].subModels = @[bodyM]
  m.addOutput(loopE, "sum")
  m.inferModelFacts()
  let r = intoRunnable(m)
  let bodyAccNode = bodyM.inputs[2].node

  for (trip, n) in [(3'i64, 4), (5'i64, 12), (2'i64, 4), (6'i64, 7)]:
    var vals = newSeq[float32](n)
    for k in 0 ..< n: vals[k] = float32(k + 1)
    let accT = fromSlice([n], vals)
    let outs = runModel(r.model, [scalar(trip), accT])
    let scale = float32(1 shl int(trip))
    closeSeq(toSeq[float32](outs[0]), vals.mapIt(it * scale))
    doAssert bodyM.nodes[bodyAccNode].facts.len == 1
    doAssert not bodyM.nodes[bodyAccNode].facts[0].dims[0].isConst,
      "Loop body input fact was mutated during runModel"

echo "kokoro ops tests passed"

# --- Parallel broadcast binary & scalar Pow ---------------------------------
block:
  const N = 300_000  # above parallel threshold
  let a = fromSlice([N], newSeqWith(N, 0.5'f32))
  let m = newModel()
  let aE = m.addInput("a", parseFact($N & ",f32"))
  let bE = m.addInput("b", parseFact("1,f32"))
  let powOp = newOp(okPow)
  let pE = m.addNode(powOp, [aE, bE], 1, "pow")
  let mulOp = newOp(okMul)
  let cE = m.addInput("c", parseFact($N & ",f32"))
  let mE = m.addNode(mulOp, [aE, cE], 1, "mul")
  m.addOutput(pE, "p")
  m.addOutput(mE, "m")
  m.inferModelFacts()
  let cArr = newSeqWith(N, 2.0'f32)
  let outT = runModel(m, [a, scalarF32(2.0), fromSlice([N], cArr)])
  let pVals = toSeq[float32](outT[0])
  let mVals = toSeq[float32](outT[1])
  for i in [0, 12345, N div 2, N - 1]:
    doAssert abs(pVals[i] - 0.25'f32) < 1e-6
    doAssert abs(mVals[i] - 1.0'f32) < 1e-6

  # Broadcast along channel axis: [2, C, L] * [1, C, 1] with large numel
  const C = 96
  const L2 = 1500  # 2 * 96 * 1500 = 288000 > 262144
  let big = fromSlice([2, C, L2], newSeqWith(2 * C * L2, 1.5'f32))
  let chScale = fromSlice([1, C, 1], newSeqWith(C, 0.5'f32))
  let mb = newModel()
  let bi1 = mb.addInput("x", parseFact("2,96,1500,f32"))
  let bi2 = mb.addInput("s", parseFact("1,96,1,f32"))
  let bmE = mb.addNode(newOp(okMul), [bi1, bi2], 1, "bcast_mul")
  mb.addOutput(bmE, "y")
  mb.inferModelFacts()
  let by = toSeq[float32](runModel(mb, [big, chScale])[0])
  doAssert by.len == 2 * C * L2
  doAssert abs(by[0] - 0.75'f32) < 1e-6
  doAssert abs(by[C * L2 + 17] - 0.75'f32) < 1e-6
  doAssert abs(by[by.len - 1] - 0.75'f32) < 1e-6

# --- 1D ConvTranspose (stride, dilation, and grouped) -----------------------
block:
  # Reference naive ConvTranspose computed in pure Nim on small tensors
  let m = newModel()
  let xE = m.addInput("x", parseFact("1,4,20,f32"))
  # weight [IC=4, OCg=2, K=3] -> group=2 => OC=4, ICg=2
  var wData = newSeq[float32](4 * 2 * 3)
  for i in 0 ..< wData.len: wData[i] = float32((i mod 11) - 5) * 0.05'f32
  let wE = m.addConst(fromSlice([4, 2, 3], wData), "w")
  let bE = m.addConst(fromSlice([4], @[0.01'f32, -0.02, 0.03, -0.04]), "b")
  let op = newOp(okConvTranspose)
  op.group = 2
  op.strides = @[2]
  op.pads = @[1, 1]
  op.dilations = @[2]
  let yE = m.addNode(op, [xE, wE, bE], 1, "ct1d")
  m.addOutput(yE, "y")
  m.inferModelFacts()
  var xData = newSeq[float32](4 * 20)
  for i in 0 ..< xData.len: xData[i] = float32((i mod 13) - 6) * 0.1'f32
  let y = toSeq[float32](runModel(m, [fromSlice([1, 4, 20], xData)])[0])

  # Compute expected LOut = (20-1)*2 + (2*2+1) - 2 = 39
  let LIn = 20
  let LOut = (LIn - 1) * 2 + 5 - 2
  doAssert y.len == 1 * 4 * LOut
  var expected = newSeq[float32](4 * LOut)
  let biasV = [0.01'f32, -0.02, 0.03, -0.04]
  for oc in 0 ..< 4:
    for t in 0 ..< LOut: expected[oc * LOut + t] = biasV[oc]
  for g in 0 ..< 2:
    for ic0 in 0 ..< 2:
      let ic = g * 2 + ic0
      for i in 0 ..< LIn:
        let xv = xData[ic * LIn + i]
        for k in 0 ..< 3:
          let p = i * 2 - 1 + k * 2
          if p < 0 or p >= LOut: continue
          for oc0 in 0 ..< 2:
            let oc = g * 2 + oc0
            let wv = wData[(ic * 2 + oc0) * 3 + k]
            expected[oc * LOut + p] = expected[oc * LOut + p] + xv * wv
  closeSeq(y, expected, 1e-5)
