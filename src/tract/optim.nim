## Graph optimizations applied when preparing a runnable model:
##  * constant folding (including constant shape arithmetic)
##  * identity / inference-mode dropout elimination
##  * BatchNormalization folding into the preceding Conv
##  * dead code elimination (only nodes reachable from the outputs survive)
import std/[tables, math]
import errors, dtype, tensor, fact, op, eval, model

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
    break
  result = pruneModel(result)
  inferModelFacts(result)
