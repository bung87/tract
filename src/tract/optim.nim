## Graph optimizations applied when preparing a runnable model:
##  * constant folding (including constant shape arithmetic)
##  * identity / inference-mode dropout elimination
##  * BatchNormalization folding into the preceding Conv
##  * Conv activation / residual epilogue fusion
##  * MatMul + bias Add fusion into Gemm
##  * scalar scale folding into MatMul/Gemm alpha (and Gemm beta)
##  * SiLU (Sigmoid * x) pattern recognition
##  * exact GELU (erf) subgraph recognition
##  * Gemm + exact GELU epilogue fusion (BiasGelu when bias present)
##  * residual Add + LayerNormalization fusion (SkipLayerNorm)
##  * Add(bias) + Softmax/LogSoftmax fusion into Softmax (fusedAdd)
##  * dead code elimination (only nodes reachable from the outputs survive)
import std/[tables, math]
import errors, dtype, dim, tensor, fact, op, eval, model, shapes

# ---------------------------------------------------------------------------
# Constant folding + identity elimination
# ---------------------------------------------------------------------------

proc rebuildFold(m: Model): tuple[model: Model, changed: bool] =
  var nm = Model(inputNames: m.inputNames, outputNames: m.outputNames)
  var mapped = newSeq[seq[Edge]](m.nodes.len)

  # Phase 1: source and constant nodes do not depend on anything, so create
  # them first. This keeps forward references to constants (produced by the
  # BatchNorm folder below) valid in the rebuilt graph.
  for i, n in m.nodes:
    if n.op.kind == okSource:
      let nn = Node(id: nm.nodes.len, name: n.name, op: n.op, inputs: @[],
                    nOutputs: n.nOutputs, facts: n.facts)
      nm.nodes.add nn
      mapped[i] = @[]
      for s in 0..<n.nOutputs:
        mapped[i].add Edge(node: nn.id, slot: s)
    elif n.op.kind == okConst:
      let nn = Node(id: nm.nodes.len, name: n.name, op: n.op, inputs: @[],
                    nOutputs: 1, facts: n.facts)
      nm.nodes.add nn
      mapped[i] = @[Edge(node: nn.id, slot: 0)]

  # Phase 2: compute nodes in their original topological order.
  for i, n in m.nodes:
    if n.op.kind in {okSource, okConst}:
      continue
    var inEdges = newSeq[Edge](n.inputs.len)
    var constTensors = newSeq[Tensor](n.inputs.len)
    var allConst = true
    for k, e in n.inputs:
      if e.node < 0:
        inEdges[k] = absentEdge()
        constTensors[k] = nil
      else:
        check(e.node < m.nodes.len, "invalid edge to node " & $e.node)
        check(e.node < m.nodes.len and mapped[e.node].len > e.slot,
              "model nodes are not in topological order (or invalid edge slot): node " &
              $i & " consumes " & $e)
        let me = mapped[e.node][e.slot]
        inEdges[k] = me
        let prod = nm.nodes[me.node]
        if prod.op.kind == okConst:
          constTensors[k] = prod.op.value
        else:
          allConst = false

    # Identity and inference-mode Dropout (single output) disappear.
    if n.op.kind == okIdentity and n.nOutputs == 1 and inEdges.len >= 1 and
       inEdges[0].node >= 0:
      mapped[i] = @[inEdges[0]]
      result.changed = true
      continue
    if n.op.kind == okDropout and n.nOutputs == 1 and inEdges.len >= 1 and
       inEdges[0].node >= 0:
      mapped[i] = @[inEdges[0]]
      result.changed = true
      continue

    if n.op.isPure and allConst:
      let outs = evalOp(n.op, constTensors, n.nOutputs)
      mapped[i] = @[]
      for s, t in outs:
        let cname = if s == 0: n.name else: n.name & ":" & $s
        let op = constOp(t, n.op.name)
        let nn = Node(id: nm.nodes.len, name: cname, op: op, inputs: @[],
                      nOutputs: 1)
        nm.nodes.add nn
        mapped[i].add Edge(node: nn.id, slot: 0)
      result.changed = true
      continue

    let nn = Node(id: nm.nodes.len, name: n.name, op: n.op, inputs: inEdges,
                  nOutputs: n.nOutputs, subModels: n.subModels)
    nm.nodes.add nn
    mapped[i] = @[]
    for s in 0..<n.nOutputs:
      mapped[i].add Edge(node: nn.id, slot: s)

  for e in m.outputs:
    check(e.node >= 0 and e.node < mapped.len and e.slot < mapped[e.node].len,
          "invalid model output edge " & $e)
    nm.outputs.add mapped[e.node][e.slot]
  for e in m.inputs:
    check(e.node >= 0 and e.node < mapped.len and e.slot < mapped[e.node].len,
          "invalid model input edge " & $e)
    nm.inputs.add mapped[e.node][e.slot]
  result.model = nm

# ---------------------------------------------------------------------------
# BatchNormalization -> Conv folding
# ---------------------------------------------------------------------------

proc floatsToTensor(dt: DType, shape: openArray[int], vals: seq[float64]): Tensor =
  case dt
  of dtF32:
    var f = newSeq[float32](vals.len)
    for i, v in vals: f[i] = float32(v)
    result = fromSlice[float32](shape, f)
  of dtF64:
    result = fromSlice[float64](shape, vals)
  else:
    result = nil

proc paramAt(vals: seq[float64], c: int): float64 =
  if vals.len == 1: vals[0]
  else: vals[c]

proc tryFoldBatchNorm(m: Model, i: int, constVal: seq[Tensor]): bool =
  let n = m.nodes[i]
  if n.op.kind != okBatchNorm or n.nOutputs != 1: return false
  if n.inputs.len < 5: return false
  let x = n.inputs[0]
  if x.node < 0 or x.slot != 0 or x.node >= i: return false
  for k in 1..4:
    let e = n.inputs[k]
    if e.node < 0 or e.node >= constVal.len or constVal[e.node].isNil:
      return false
  let p = m.nodes[x.node]
  if p.op.kind != okConv or p.nOutputs != 1: return false
  if p.inputs.len < 2 or p.inputs[1].node < 0: return false

  let weightT = constVal[p.inputs[1].node]
  if weightT.isNil or weightT.dtype notin {dtF32, dtF64}: return false
  if weightT.shape.len < 3: return false
  let outC = weightT.shape[0]
  if outC <= 0: return false
  let perOut = weightT.numel div outC

  let scaleT = constVal[n.inputs[1].node]
  let betaT = constVal[n.inputs[2].node]
  let meanT = constVal[n.inputs[3].node]
  let varT = constVal[n.inputs[4].node]
  let scale = scaleT.toFloats()
  let beta = betaT.toFloats()
  let mean = meanT.toFloats()
  let variance = varT.toFloats()
  for pv in [scale, beta, mean, variance]:
    if pv.len != 1 and pv.len != outC: return false

  var hasBias = false
  var oldBias: Tensor = nil
  if p.inputs.len >= 3 and p.inputs[2].node >= 0:
    let e = p.inputs[2]
    if e.node >= constVal.len or constVal[e.node].isNil: return false
    oldBias = constVal[e.node]
    if oldBias.dtype notin {dtF32, dtF64}: return false
    hasBias = true
  let bias = if hasBias: oldBias.toFloats()
             else: newSeq[float64](outC)
  if bias.len != outC: return false

  let eps = float64(n.op.epsilon)
  var wf = weightT.toFloats()
  var bf = newSeq[float64](outC)
  for o in 0..<outC:
    let s = paramAt(scale, o)
    let varO = paramAt(variance, o)
    if varO + eps <= 0.0: return false
    let k = s / sqrt(varO + eps)
    let mO = paramAt(mean, o)
    let bO = paramAt(beta, o)
    for j in 0..<perOut:
      wf[o * perOut + j] *= k
    bf[o] = (bias[o] - mO) * k + bO

  let newWeight = floatsToTensor(weightT.dtype, weightT.shape, wf)
  if newWeight.isNil: return false
  let newBias = floatsToTensor(weightT.dtype, @[outC], bf)
  if newBias.isNil: return false

  # Create fresh const nodes for the folded weight and bias instead of
  # mutating the originals, which may be shared with other convolutions.
  # Constants may be forward referenced, so appending them is safe. Unused
  # originals are removed by dead code elimination.
  let wNode = Node(id: m.nodes.len, name: p.name & "/folded_weight",
                   op: constOp(newWeight, "Const"), inputs: @[], nOutputs: 1)
  m.nodes.add wNode
  let bNode = Node(id: m.nodes.len, name: p.name & "/folded_bias",
                   op: constOp(newBias, "Const"), inputs: @[], nOutputs: 1)
  m.nodes.add bNode
  var newInputs = p.inputs
  newInputs[1] = Edge(node: wNode.id, slot: 0)
  if newInputs.len >= 3:
    newInputs[2] = Edge(node: bNode.id, slot: 0)
  else:
    newInputs.add Edge(node: bNode.id, slot: 0)
  p.inputs = newInputs
  p.facts = @[]

  # The BatchNorm node becomes an identity; folding will remove it next round.
  n.op = newOp(okIdentity, n.name)
  n.inputs = @[x]
  n.facts = @[]
  true

proc foldBatchNormOnce(m: Model): bool =
  var constVal = newSeq[Tensor](m.nodes.len)
  for i, n in m.nodes:
    if n.op.kind == okConst and not n.op.value.isNil:
      constVal[i] = n.op.value
  var uses = initTable[(int, int), int]()
  for n in m.nodes:
    for e in n.inputs:
      if e.node >= 0:
        uses[(e.node, e.slot)] = uses.getOrDefault((e.node, e.slot), 0) + 1
  for e in m.outputs:
    if e.node >= 0:
      uses[(e.node, e.slot)] = uses.getOrDefault((e.node, e.slot), 0) + 1
  let originalCount = m.nodes.len
  var i = 0
  while i < originalCount:
    let n = m.nodes[i]
    if n.op.kind == okBatchNorm and n.inputs.len >= 1:
      let x = n.inputs[0]
      if x.node >= 0 and uses.getOrDefault((x.node, x.slot), 0) == 1:
        if tryFoldBatchNorm(m, i, constVal):
          result = true
    inc i

# ---------------------------------------------------------------------------
# Dead code elimination
# ---------------------------------------------------------------------------

proc pruneModel(m: Model): Model =
  var live = newSeq[bool](m.nodes.len)
  var stack: seq[int]
  proc mark(e: Edge) =
    if e.node >= 0 and e.node < m.nodes.len and not live[e.node]:
      live[e.node] = true
      stack.add e.node
  for e in m.outputs: mark(e)
  for e in m.inputs: mark(e)
  while stack.len > 0:
    let id = stack.pop()
    let n = m.nodes[id]
    if n.op.kind == okConst: continue
    for e in n.inputs: mark(e)

  result = Model(inputNames: m.inputNames, outputNames: m.outputNames)
  var remap = newSeq[int](m.nodes.len)
  for i in 0..<m.nodes.len: remap[i] = -1
  for i, n in m.nodes:
    if not live[i]: continue
    let id = result.nodes.len
    remap[i] = id
    var nn = n
    nn.id = id
    result.nodes.add nn
  for n in result.nodes:
    for k in 0..<n.inputs.len:
      let e = n.inputs[k]
      if e.node >= 0:
        if remap[e.node] < 0:
          tractError("internal error: dead node referenced during pruning")
        n.inputs[k].node = remap[e.node]
    # facts: keep source facts, clear the rest for recomputation
    if n.op.kind == okSource and n.facts.len > 0:
      let f = n.facts[0]
      n.facts = @[f]
    elif n.op.kind == okConst and not n.op.value.isNil:
      n.facts = @[]
    else:
      n.facts = @[]
  for e in m.outputs:
    var ne = e
    ne.node = remap[e.node]
    result.outputs.add ne
  for e in m.inputs:
    var ne = e
    ne.node = remap[e.node]
    result.inputs.add ne

# ---------------------------------------------------------------------------
# Conv + activation fusion
# ---------------------------------------------------------------------------

proc constScalarF32(m: Model, e: Edge, v: var float32): bool =
  if e.node < 0 or e.node >= m.nodes.len: return false
  let n = m.nodes[e.node]
  if n.op.kind != okConst or n.op.value.isNil: return false
  if n.op.value.numel != 1: return false
  v = float32(n.op.value.toFloats()[0])
  true

proc fuseActivations(m: Model): bool =
  ## Absorb a Relu or Clip(const scalar min/max) node into the epilogue of the
  ## Conv that produces its input, when the Conv output has no other consumer.
  ## The activation node becomes an Identity and is removed by folding.
  var uses = initTable[(int, int), int]()
  for n in m.nodes:
    for e in n.inputs:
      if e.node >= 0: uses[(e.node, e.slot)] = uses.getOrDefault((e.node, e.slot), 0) + 1
  for e in m.outputs:
    if e.node >= 0: uses[(e.node, e.slot)] = uses.getOrDefault((e.node, e.slot), 0) + 1
  var consumer = initTable[int, int]()
  for j, n in m.nodes:
    for k, e in n.inputs:
      if e.node >= 0 and k == 0 and uses.getOrDefault((e.node, e.slot), 0) == 1:
        consumer[e.node] = j
  for i in 0..<m.nodes.len:
    let n = m.nodes[i]
    if n.op.kind != okConv or n.nOutputs != 1 or n.op.fusedAct != 0: continue
    if uses.getOrDefault((i, 0), 0) != 1: continue
    if not consumer.hasKey(i): continue
    let j = consumer[i]
    let c = m.nodes[j]
    if c.nOutputs != 1 or c.inputs.len < 1: continue
    if c.inputs[0].node != i or c.inputs[0].slot != 0: continue
    if c.op.kind == okAdd and c.inputs.len == 2:
      var other = absentEdge()
      if c.inputs[0].node == i and c.inputs[0].slot == 0: other = c.inputs[1]
      elif c.inputs[1].node == i and c.inputs[1].slot == 0: other = c.inputs[0]
      if other.node >= 0 and other.node < m.nodes.len and other.node != i and
         other.slot >= 0 and other.slot < m.nodes[other.node].facts.len and
         n.facts.len >= 1:
        let fConv = n.facts[0]
        let fOther = m.nodes[other.node].facts[other.slot]
        if fConv.isFullyConcrete and fOther.isFullyConcrete and
           fConv.dtype == fOther.dtype and
           fConv.concreteShape == fOther.concreteShape:
          n.op.fusedAdd = true
          n.inputs.add other
          c.op = newOp(okIdentity, c.name)
          c.inputs = @[Edge(node: i, slot: 0)]
          result = true
      continue
    var act = 0'u8
    var lo = -Inf.float32
    var hi = Inf.float32
    if c.op.kind == okRelu and c.inputs.len == 1:
      act = 1
    elif c.op.kind == okClip and c.inputs.len <= 3:
      var ok = true
      if c.inputs.len >= 2 and c.inputs[1].node >= 0:
        var v: float32
        if constScalarF32(m, c.inputs[1], v): lo = v else: ok = false
      if c.inputs.len >= 3 and c.inputs[2].node >= 0:
        var v: float32
        if constScalarF32(m, c.inputs[2], v): hi = v else: ok = false
      if ok:
        # Clip with neither bound is a plain identity; handled with act = 2
        # using infinite bounds.
        act = 2
    if act != 0:
      n.op.fusedAct = act
      n.op.fusedActMin = lo
      n.op.fusedActMax = hi
      c.op = newOp(okIdentity, c.name)
      c.inputs = @[Edge(node: i, slot: 0)]
      result = true

# ---------------------------------------------------------------------------
# MatMul + Add(bias) -> Gemm and exact GELU subgraph fusion
# ---------------------------------------------------------------------------

proc sameEdge(a, b: Edge): bool =
  a.node == b.node and a.slot == b.slot

proc scalarConstVal(m: Model, e: Edge, v: var float64): bool =
  if e.node < 0 or e.node >= m.nodes.len: return false
  let n = m.nodes[e.node]
  if n.op.kind != okConst or n.op.value.isNil: return false
  if n.op.value.numel != 1: return false
  if n.op.value.dtype notin {dtF32, dtF64}: return false
  v = n.op.value.toFloats()[0]
  true

proc constNear(m: Model, e: Edge, target: float64, tol: float64): bool =
  var v = 0.0
  if not scalarConstVal(m, e, v): return false
  abs(v - target) <= tol

proc broadcastFitsDims(biasShape: seq[int], outDims: seq[Dim]): bool =
  ## True when a concrete bias shape broadcasts into symbolic `outDims`
  ## without expanding any axis (`bias` value 1 is allowed on any axis).
  if biasShape.len > outDims.len: return false
  let off = outDims.len - biasShape.len
  for i in 0 ..< biasShape.len:
    let b = biasShape[i]
    if b == 1: continue
    let d = outDims[off + i]
    if not d.isConst or int(d.value) != b: return false
  true

proc edgeFactOk(m: Model, e: Edge): bool =
  e.node >= 0 and e.node < m.nodes.len and e.slot >= 0 and
    e.slot < m.nodes[e.node].facts.len

proc fuseMatMulBias(m: Model): bool =
  ## Rewrites `Add(MatMul(A, B), bias)` into an in-place `Gemm` node so all
  ## downstream consumers keep their edge and DCE drops the old MatMul when
  ## it has no other consumers. `B` must be rank 2 and bias must broadcast
  ## to the MatMul output shape without changing it.
  for i in 0 ..< m.nodes.len:
    let n = m.nodes[i]
    if n.op.kind != okAdd or n.nOutputs != 1 or n.inputs.len != 2: continue
    var mmEdge = n.inputs[0]
    var biasEdge = n.inputs[1]
    if not edgeFactOk(m, mmEdge) or m.nodes[mmEdge.node].op.kind != okMatMul:
      mmEdge = n.inputs[1]
      biasEdge = n.inputs[0]
    if mmEdge.slot != 0 or not edgeFactOk(m, mmEdge): continue
    if mmEdge.node >= i or not edgeFactOk(m, biasEdge): continue
    let p = m.nodes[mmEdge.node]
    if p.nOutputs != 1 or p.inputs.len != 2 or p.facts.len < 1: continue
    if n.facts.len < 1: continue
    if not edgeFactOk(m, p.inputs[0]) or not edgeFactOk(m, p.inputs[1]): continue
    let fA = m.nodes[p.inputs[0].node].facts[p.inputs[0].slot]
    let fB = m.nodes[p.inputs[1].node].facts[p.inputs[1].slot]
    let fBias = m.nodes[biasEdge.node].facts[biasEdge.slot]
    let fOut = n.facts[0]
    let fMmOut = p.facts[0]
    if not (fB.isFullyConcrete and fBias.isFullyConcrete): continue
    if fA.dtype notin {dtF32, dtF64}: continue
    if fB.dtype != fA.dtype or fBias.dtype != fA.dtype: continue
    let bShape = fB.concreteShape
    if bShape.len != 2 or fA.dims.len < 2 or fOut.dims.len < 2: continue
    if fMmOut.dims != fOut.dims: continue
    if not fOut.dims[^1].isConst or int(fOut.dims[^1].value) != bShape[1]: continue
    if not broadcastFitsDims(fBias.concreteShape, fOut.dims): continue
    let gOp = newOp(okGemm, n.name)
    gOp.alpha = p.op.alpha
    gOp.beta = 1.0'f32
    n.op = gOp
    n.inputs = @[p.inputs[0], p.inputs[1], biasEdge]
    n.facts = @[]
    result = true

proc geluAdd1BaseEdge(m: Model, add1Edge: Edge, baseEdge: var Edge): bool =
  ## Matches `Add(Erf(Div(x, sqrt(2))), 1)` (also `Mul(x, inv_sqrt2)` before
  ## Erf) and returns the shared `x` edge on success.
  if add1Edge.node < 0 or add1Edge.node >= m.nodes.len or add1Edge.slot != 0:
    return false
  let add1 = m.nodes[add1Edge.node]
  if add1.op.kind != okAdd or add1.nOutputs != 1 or add1.inputs.len != 2:
    return false
  var erfEdge = absentEdge()
  for k in 0 ..< 2:
    if constNear(m, add1.inputs[1 - k], 1.0, 1e-6):
      erfEdge = add1.inputs[k]
  if erfEdge.node < 0 or erfEdge.node >= m.nodes.len or erfEdge.slot != 0:
    return false
  let erfN = m.nodes[erfEdge.node]
  if erfN.op.kind != okErf or erfN.nOutputs != 1 or erfN.inputs.len != 1:
    return false
  let divEdge = erfN.inputs[0]
  if divEdge.node < 0 or divEdge.node >= m.nodes.len or divEdge.slot != 0:
    return false
  let divN = m.nodes[divEdge.node]
  if divN.nOutputs != 1 or divN.inputs.len != 2: return false
  if divN.op.kind == okDiv:
    if not constNear(m, divN.inputs[1], 1.4142135381698608, 1e-5): return false
    if divN.inputs[0].node < 0: return false
    if m.nodes[divN.inputs[0].node].op.kind == okConst: return false
    baseEdge = divN.inputs[0]
    return true
  if divN.op.kind == okMul:
    for k in 0 ..< 2:
      if constNear(m, divN.inputs[1 - k], 0.7071067811865476, 1e-5):
        let cand = divN.inputs[k]
        if cand.node >= 0 and cand.node < m.nodes.len and
           m.nodes[cand.node].op.kind != okConst:
          baseEdge = cand
          return true
  false

proc fuseExactGelu(m: Model): bool =
  ## Rewrites the exact GELU subgraph `0.5 * x * (1 + erf(x / sqrt(2)))` into
  ## the existing `okGelu` node on the final Mul node (`mode` stays exact).
  ## Unreferenced intermediate nodes are removed later by `pruneModel` only
  ## when no other consumer or graph output still references them.
  for i in 0 ..< m.nodes.len:
    let m2 = m.nodes[i]
    if m2.op.kind != okMul or m2.nOutputs != 1 or m2.inputs.len != 2: continue
    # Variant A: Mul(Mul(x, Add(Erf(Div(x, s2)), 1)), 0.5)
    for k in 0 ..< 2:
      if not constNear(m, m2.inputs[k], 0.5, 1e-6): continue
      let m1Edge = m2.inputs[1 - k]
      if m1Edge.slot != 0 or m1Edge.node < 0 or m1Edge.node >= m.nodes.len: continue
      let m1 = m.nodes[m1Edge.node]
      if m1.op.kind != okMul or m1.nOutputs != 1 or m1.inputs.len != 2: continue
      for s in 0 ..< 2:
        let add1Edge = m1.inputs[s]
        let xCand = m1.inputs[1 - s]
        var baseEdge = absentEdge()
        if geluAdd1BaseEdge(m, add1Edge, baseEdge) and
           baseEdge.node >= 0 and sameEdge(baseEdge, xCand):
          m2.op = newOp(okGelu, m2.name)
          m2.inputs = @[baseEdge]
          m2.facts = @[]
          return true
    # Variant B: Mul(Mul(x, 0.5), Add(Erf(Div(x, s2)), 1))
    for k in 0 ..< 2:
      let add1Edge = m2.inputs[k]
      let mHEdge = m2.inputs[1 - k]
      if mHEdge.slot != 0 or mHEdge.node < 0 or mHEdge.node >= m.nodes.len: continue
      let mH = m.nodes[mHEdge.node]
      if mH.op.kind != okMul or mH.nOutputs != 1 or mH.inputs.len != 2: continue
      var baseEdge = absentEdge()
      if not geluAdd1BaseEdge(m, add1Edge, baseEdge): continue
      if baseEdge.node < 0: continue
      for s in 0 ..< 2:
        if sameEdge(mH.inputs[s], baseEdge) and
           constNear(m, mH.inputs[1 - s], 0.5, 1e-6):
          m2.op = newOp(okGelu, m2.name)
          m2.inputs = @[baseEdge]
          m2.facts = @[]
          return true
  false

proc liveUseCounts(m: Model): tuple[uses: Table[(int, int), int], consumer: Table[int, int]] =
  ## Consumer use counts restricted to nodes reachable from model outputs
  ## (or model inputs), so not-yet-pruned dead nodes do not block fusion.
  result.uses = initTable[(int, int), int]()
  result.consumer = initTable[int, int]()
  var live = newSeq[bool](m.nodes.len)
  var stack: seq[int]
  proc mark(e: Edge) =
    if e.node >= 0 and e.node < m.nodes.len and not live[e.node]:
      live[e.node] = true
      stack.add e.node
  for e in m.outputs: mark(e)
  for e in m.inputs: mark(e)
  while stack.len > 0:
    let id = stack.pop()
    let n = m.nodes[id]
    for e in n.inputs:
      if e.node >= 0: mark(e)
  # Re-walk over live nodes for deterministic edge counting.
  for n in m.nodes:
    if live[n.id]:
      for k, e in n.inputs:
        if e.node >= 0:
          result.uses[(e.node, e.slot)] = result.uses.getOrDefault((e.node, e.slot), 0) + 1
          if k == 0:
            if not result.consumer.hasKey(e.node):
              result.consumer[e.node] = n.id
            else:
              result.consumer[e.node] = -1
  for e in m.outputs:
    if e.node >= 0:
      result.uses[(e.node, e.slot)] = result.uses.getOrDefault((e.node, e.slot), 0) + 1

proc fuseGemmGelu(m: Model): bool =
  ## Absorbs an exact `Gelu` consumer into the preceding `Gemm` epilogue
  ## (`fusedAct = 3`), including Gemm's bias input (BiasGelu). The consumer
  ## becomes an Identity removed by the next fold pass.
  let (uses, consumer) = liveUseCounts(m)
  for i in 0 ..< m.nodes.len:
    let n = m.nodes[i]
    if n.op.kind != okGemm or n.nOutputs != 1 or n.op.fusedAct != 0: continue
    if uses.getOrDefault((i, 0), 0) != 1 or not consumer.hasKey(i): continue
    let j = consumer[i]
    if j < 0 or j >= m.nodes.len: continue
    let c = m.nodes[j]
    if c.op.kind != okGelu or c.nOutputs != 1 or c.inputs.len != 1: continue
    if c.op.mode == "tanh": continue
    if c.inputs[0].node != i or c.inputs[0].slot != 0: continue
    if n.facts.len < 1 or n.facts[0].dtype notin {dtF32, dtF64}: continue
    let gop = cloneOp(n.op)
    gop.fusedAct = 3'u8
    n.op = gop
    c.op = newOp(okIdentity, c.name)
    c.inputs = @[Edge(node: i, slot: 0)]
    result = true

proc fuseSkipLayerNorm(m: Model): bool =
  ## Fuses `LayerNormalization(Add(a, b), scale, bias)` when Add output feeds
  ## only the normalization shape/element positions (same dims and dtype).
  ## LayerNorm keeps inputs `[a0, scale, bias, a1]` with `fusedAdd = true` and
  ## computes `LayerNorm(a0 + a1)` directly; the old Add node is pruned by DCE
  ## only if nothing else (or no graph output) still references it.
  for j in 0 ..< m.nodes.len:
    let n = m.nodes[j]
    if n.op.kind != okLayerNorm or n.nOutputs != 1 or n.inputs.len != 3: continue
    if n.op.fusedAdd: continue
    let xEdge = n.inputs[0]
    if xEdge.node < 0 or xEdge.node >= j or xEdge.slot != 0: continue
    let a = m.nodes[xEdge.node]
    if a.op.kind != okAdd or a.nOutputs != 1 or a.inputs.len != 2: continue
    let a0 = a.inputs[0]
    let a1 = a.inputs[1]
    if not edgeFactOk(m, a0) or not edgeFactOk(m, a1): continue
    let f0 = m.nodes[a0.node].facts[a0.slot]
    let f1 = m.nodes[a1.node].facts[a1.slot]
    if f0.dtype notin {dtF32, dtF64}: continue
    if f0.dtype != f1.dtype or f1.dtype != n.facts[0].dtype: continue
    # Original Add already validated broadcast compatibility; fused kernel and
    # inference broadcast a0/a1 to the Add output shape.
    let scaleEdge = n.inputs[1]
    let biasEdge = n.inputs[2]
    let lop = cloneOp(n.op)
    lop.fusedAdd = true
    n.op = lop
    n.inputs = @[a0, scaleEdge, biasEdge, a1]
    n.facts = @[]
    result = true

proc fuseSilu(m: Model): bool =
  ## Rewrites `Mul(Sigmoid(x), x)` (either operand order) into `okSilu` on the
  ## Mul node. A shared Sigmoid node is left intact for its other consumers.
  for i in 0 ..< m.nodes.len:
    let n = m.nodes[i]
    if n.op.kind != okMul or n.nOutputs != 1 or n.inputs.len != 2: continue
    if n.facts.len != 1 or n.facts[0].dtype notin {dtF32, dtF64}: continue
    for k in 0 ..< 2:
      let xEdge = n.inputs[k]
      let sigEdge = n.inputs[1 - k]
      if xEdge.node < 0 or xEdge.node >= m.nodes.len: continue
      if sigEdge.node < 0 or sigEdge.node >= m.nodes.len or sigEdge.slot != 0: continue
      let sigN = m.nodes[sigEdge.node]
      if sigN.op.kind != okSigmoid or sigN.nOutputs != 1 or sigN.inputs.len != 1: continue
      if not sameEdge(sigN.inputs[0], xEdge): continue
      if not edgeFactOk(m, xEdge) or
         m.nodes[xEdge.node].facts[xEdge.slot].dtype != n.facts[0].dtype: continue
      n.op = newOp(okSilu, n.name)
      n.inputs = @[xEdge]
      n.facts = @[]
      result = true
      break

proc fuseMatMulGemmScale(m: Model): bool =
  ## Folds `Mul(MatMul(A, B), s)` into MatMul `alpha` and `Mul(Gemm(...), s)` into
  ## Gemm `alpha` and `beta` (when the Gemm has no fused activation epilogue), so
  ## scalar scaling (e.g. attention 1/sqrt(d) before Softmax) runs inside GEMM
  ## without a separate full-tensor Mul pass. Only applied when the producer
  ## output feeds only this Mul, and `s` is a nonzero f32 constant.
  let (uses, _) = liveUseCounts(m)
  for i in 0 ..< m.nodes.len:
    let n = m.nodes[i]
    if n.op.kind != okMul or n.nOutputs != 1 or n.inputs.len != 2: continue
    if n.facts.len != 1 or n.facts[0].dtype != dtF32: continue
    var prodEdge = absentEdge()
    var scale: float64 = 1.0
    for k in 0 ..< 2:
      if scalarConstVal(m, n.inputs[k], scale) and scale != 0.0:
        let se = n.inputs[1 - k]
        if se.node >= 0 and se.node < m.nodes.len and
           m.nodes[se.node].op.kind != okConst and se.slot == 0:
          prodEdge = se
    if prodEdge.node < 0: continue
    if uses.getOrDefault((prodEdge.node, prodEdge.slot), 0) != 1: continue
    let p = m.nodes[prodEdge.node]
    if p.nOutputs != 1 or p.facts.len < 1 or p.facts[0].dtype != dtF32: continue
    if p.facts[0].dims != n.facts[0].dims: continue
    if p.op.kind == okMatMul and p.inputs.len == 2:
      var pop = cloneOp(p.op)
      pop.alpha = p.op.alpha * float32(scale)
      n.op = pop
      n.inputs = p.inputs
      n.facts = @[]
      result = true
    elif p.op.kind == okGemm and p.op.fusedAct == 0 and p.inputs.len >= 2:
      var gop = cloneOp(p.op)
      gop.alpha = p.op.alpha * float32(scale)
      gop.beta = p.op.beta * float32(scale)
      n.op = gop
      n.inputs = p.inputs
      n.facts = @[]
      result = true

proc fuseSoftmaxBias(m: Model): bool =
  ## Fuses `Softmax(Add(x, bias))` (also LogSoftmax) when Add output is not
  ## shared into Softmax `fusedAdd` with inputs `[x, bias]`. Supported bias
  ## layouts match stageSoftmaxBias: same shape as x, scalar, or last-axis
  ## broadcast vector (only when Softmax inner == 1). `x` must itself have the
  ## full Softmax output shape so staging indexes it contiguously.
  let (uses, _) = liveUseCounts(m)
  for i in 0 ..< m.nodes.len:
    let n = m.nodes[i]
    if n.op.kind notin {okSoftmax, okLogSoftmax} or n.nOutputs != 1 or
       n.inputs.len != 1 or n.op.fusedAdd: continue
    if n.facts.len != 1 or not n.facts[0].isFullyConcrete or
       n.facts[0].dtype notin {dtF32, dtF64}: continue
    let xEdge = n.inputs[0]
    if xEdge.slot != 0 or xEdge.node < 0 or xEdge.node >= m.nodes.len: continue
    if uses.getOrDefault((xEdge.node, xEdge.slot), 0) != 1: continue
    let a = m.nodes[xEdge.node]
    if a.op.kind != okAdd or a.nOutputs != 1 or a.inputs.len != 2: continue
    let outDims = n.facts[0].dims
    let outShape = n.facts[0].concreteShape
    let rank = outShape.len
    if rank == 0: continue
    let axis = if n.op.legacySoftmax:
                 normalizeAxis(if n.op.hasAxis: n.op.axis else: 1, rank)
               else:
                 normalizeAxis(if n.op.hasAxis: n.op.axis else: -1, rank)
    let axisDim = outShape[axis]
    let inner = prodInts(outShape[axis + 1 ..< rank])
    for bSlot in 0 ..< 2:
      let bEdge = a.inputs[bSlot]
      let xCand = a.inputs[1 - bSlot]
      if not edgeFactOk(m, xCand) or not edgeFactOk(m, bEdge): continue
      let fX = m.nodes[xCand.node].facts[xCand.slot]
      let fB = m.nodes[bEdge.node].facts[bEdge.slot]
      if not fX.isFullyConcrete or not fB.isFullyConcrete: continue
      if fX.dtype != n.facts[0].dtype or fB.dtype != n.facts[0].dtype: continue
      if fX.concreteShape != outShape: continue
      let bShape = fB.concreteShape
      var biasOk = bShape == outShape or prodInts(bShape) == 1
      if not biasOk and inner == 1 and bShape.len > 0 and bShape[^1] == axisDim:
        var leadingOne = true
        for d in 0 ..< bShape.len - 1:
          if bShape[d] != 1: leadingOne = false; break
        if leadingOne: biasOk = true
      if not biasOk: continue
      var sop = cloneOp(n.op)
      sop.fusedAdd = true
      n.op = sop
      n.inputs = @[xCand, bEdge]
      n.facts = @[]
      result = true
      break

proc optimizeModel*(m: Model): Model =
  ## Run all optimization passes to a fixed point. The input model is not
  ## modified structurally (nodes/ops are replaced on fresh lists).
  check(m != nil, "cannot optimize a nil model")
  result = m
  var guard = 0
  while true:
    inc guard
    check(guard < 1000, "optimization did not converge")
    let folded = rebuildFold(result)
    result = folded.model
    inferModelFacts(result)
    if folded.changed:
      continue
    if foldBatchNormOnce(result):
      inferModelFacts(result)
      continue
    if fuseActivations(result):
      continue
    if fuseMatMulBias(result):
      inferModelFacts(result)
      continue
    if fuseMatMulGemmScale(result):
      inferModelFacts(result)
      continue
    if fuseSilu(result):
      inferModelFacts(result)
      continue
    if fuseExactGelu(result):
      inferModelFacts(result)
      continue
    if fuseGemmGelu(result):
      continue
    if fuseSkipLayerNorm(result):
      inferModelFacts(result)
      continue
    if fuseSoftmaxBias(result):
      inferModelFacts(result)
      continue
    break
  result = pruneModel(result)
  inferModelFacts(result)
