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
