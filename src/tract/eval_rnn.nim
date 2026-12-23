## CPU kernel for ONNX LSTM (forward, reverse and bidirectional).
import std/math
import errors, dtype, tensor, op, eval_math, eval_array
when defined(macosx) and not defined(tractNoAmx):
  import amx

{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

proc evalLSTM*(op: Op, inputs: openArray[Tensor], nOutputs: int): seq[Tensor] =
  ## Inputs follow ONNX LSTM order:
  ## X, W, R, B?, sequence_lens?, initial_h?, initial_c?.
  ## Outputs: Y [seq, num_dir, batch, H], Y_h [num_dir, batch, H], Y_c [num_dir, batch, H].
  let x0 = inputs[0]
  check(x0.shape.len == 3, "LSTM: X must be rank 3 [seq, batch, in_size]")
  let seqLen = x0.shape[0]
  let batch = x0.shape[1]
  let x = if x0.dtype == dtF32: x0 else: x0.convertTo(dtF32)

  let wT = if inputs[1].dtype == dtF32: inputs[1] else: inputs[1].convertTo(dtF32)
  let rT = if inputs[2].dtype == dtF32: inputs[2] else: inputs[2].convertTo(dtF32)
  check(wT.shape.len == 3 and rT.shape.len == 3,
        "LSTM: W and R must have rank 3 [num_dir, 4*H, ...]")
  let numDir = wT.shape[0]
  check(numDir in {1, 2}, "LSTM: num_directions must be 1 or 2")
  let fourH = wT.shape[1]
  check(fourH mod 4 == 0 and rT.shape[1] == fourH, "LSTM: invalid W/R gate dimension")
  let H = fourH div 4
  check(rT.shape[2] == H, "LSTM: R hidden dimension mismatch")

  var direction = op.mode
  if direction.len == 0: direction = "forward"
  check(direction in ["forward", "reverse", "bidirectional"],
        "LSTM: invalid direction '" & direction & "'")
  if direction == "bidirectional":
    check(numDir == 2, "LSTM: bidirectional requires num_directions=2")
  else:
    check(numDir == 1, "LSTM: forward/reverse requires num_directions=1")

  let hasB = inputs.len > 3 and not inputs[3].isNil
  let bT = if hasB:
             (if inputs[3].dtype == dtF32: inputs[3] else: inputs[3].convertTo(dtF32))
           else: nil
  if hasB:
    check(bT.numel == numDir * 8 * H, "LSTM: B must have shape [num_dir, 8*H]")

  var seqLens: seq[int64] = @[]
  if inputs.len > 4 and not inputs[4].isNil:
    seqLens = intsOf(inputs[4])
    check(seqLens.len >= batch, "LSTM: sequence_lens size must be >= batch")

  let hasH0 = inputs.len > 5 and not inputs[5].isNil
  let h0T = if hasH0:
              (if inputs[5].dtype == dtF32: inputs[5] else: inputs[5].convertTo(dtF32))
            else: nil
  let hasC0 = inputs.len > 6 and not inputs[6].isNil
  let c0T = if hasC0:
              (if inputs[6].dtype == dtF32: inputs[6] else: inputs[6].convertTo(dtF32))
            else: nil

  let yShape = @[seqLen, numDir, batch, H]
  var outY = newTensorZeroed(dtF32, yShape)
  var outYh = newTensorZeroed(dtF32, [numDir, batch, H])
  var outYc = newTensorZeroed(dtF32, [numDir, batch, H])
  let yP = cast[ptr UncheckedArray[float32]](addr outY.data[0])
  let yhP = cast[ptr UncheckedArray[float32]](addr outYh.data[0])
  let ycP = cast[ptr UncheckedArray[float32]](addr outYc.data[0])

  let inSize = x.shape[2]
  let x2d = x.reshape([seqLen * batch, inSize])
  var gemmOp = newOp(okGemm)
  gemmOp.alpha = 1.0'f32
  gemmOp.beta = 1.0'f32
  gemmOp.transB = true

  when defined(macosx) and not defined(tractNoAmx):
    amxSetBlasSingleThread()
    defer: amxRestoreBlasDefault()

  let wVals = toSeq[float32](wT)
  let rP = cast[ptr UncheckedArray[float32]](addr rT.data[0])
  let bValsAll = if hasB: toSeq[float32](bT) else: @[]
  let h0All = if hasH0: toSeq[float32](h0T) else: @[]
  let c0All = if hasC0: toSeq[float32](c0T) else: @[]

  for d in 0 ..< numDir:
    let isReverse = (direction == "reverse") or (direction == "bidirectional" and d == 1)
    let wSlice = wVals[d * 4 * H * inSize ..< (d + 1) * 4 * H * inSize]
    let wD = fromSlice([4 * H, inSize], wSlice)
    let preT = evalGemm(gemmOp, [x2d, wD])
    let preP = cast[ptr UncheckedArray[float32]](addr preT.data[0])

    var bias = newSeq[float32](4 * H)
    for j in 0 ..< 4 * H:
      bias[j] = if hasB: bValsAll[d * 8 * H + j] + bValsAll[d * 8 * H + 4 * H + j]
                else: 0.0'f32

    var h = newSeq[float32](batch * H)
    var c = newSeq[float32](batch * H)
    if hasH0:
      for i in 0 ..< batch * H: h[i] = h0All[d * batch * H + i]
    if hasC0:
      for i in 0 ..< batch * H: c[i] = c0All[d * batch * H + i]

    var gates = newSeq[float32](4 * H)
    for step in 0 ..< seqLen:
      let t = if isReverse: seqLen - 1 - step else: step
      for b in 0 ..< batch:
        if seqLens.len > 0 and seqLens[b] <= int64(t):
          continue
        let hBase = b * H
        let preBase = (t * batch + b) * 4 * H
        when defined(macosx) and not defined(tractNoAmx):
          amxSgemvRowMajor(4 * H, H,
                           cast[pointer](cast[uint](addr rT.data[0]) +
                                         uint(d * 4 * H * H * sizeof(float32))),
                           addr h[hBase], addr gates[0])
          for g in 0 ..< 4 * H:
            gates[g] = gates[g] + preP[preBase + g] + bias[g]
        else:
          for g in 0 ..< 4 * H:
            var acc = preP[preBase + g] + bias[g]
            let rRow = d * 4 * H * H + g * H
            for k in 0 ..< H:
              acc += h[hBase + k] * rP[rRow + k]
            gates[g] = acc
        let outBase = ((t * numDir + d) * batch + b) * H
        for hh in 0 ..< H:
          let ig = 1.0'f32 / (1.0'f32 + exp(-gates[hh]))
          let og = 1.0'f32 / (1.0'f32 + exp(-gates[H + hh]))
          let fg = 1.0'f32 / (1.0'f32 + exp(-gates[2 * H + hh]))
          let cand = tanh(gates[3 * H + hh])
          let idx = hBase + hh
          let cn = fg * c[idx] + ig * cand
          let hn = og * tanh(cn)
          c[idx] = cn
          h[idx] = hn
          yP[outBase + hh] = hn

    for b in 0 ..< batch:
      for hh in 0 ..< H:
        let src = b * H + hh
        let dst = (d * batch + b) * H + hh
        yhP[dst] = h[src]
        ycP[dst] = c[src]

  result = @[outY, outYh, outYc]
  if nOutputs < 3:
    result.setLen(nOutputs)
  elif nOutputs > 3:
    tractError("LSTM: unsupported output count " & $nOutputs)

{.pop.}
