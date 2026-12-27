## Typed compute graph.
##
## A `Model` is a list of `Node`s in topological order. Each node holds an `Op`,
## edges to the nodes producing its inputs, and may produce several output
## slots (`Split`, `TopK`, `MaxPool` indices, `Dropout` mask, ...). An `Edge`
## addresses one output slot of one node; `node == -1` marks an absent optional
## input.
import errors, dtype, dim, tensor, fact, op, infer, eval

type
  Edge* = object
    node*: int
    slot*: int

  Node* = ref object
    id*: int
    name*: string
    op*: Op
    inputs*: seq[Edge]
    nOutputs*: int
    facts*: seq[Fact]
    ## Nested subgraph models for control-flow nodes (`okIf`: then/else, `okLoop`: body).
    subModels*: seq[Model]

  Model* = ref object
    nodes*: seq[Node]
    inputs*: seq[Edge]
    outputs*: seq[Edge]
    inputNames*: seq[string]
    outputNames*: seq[string]

proc absentEdge*(): Edge = Edge(node: -1, slot: 0)

proc edge*(node: int, slot = 0): Edge = Edge(node: node, slot: slot)

proc isAbsent*(e: Edge): bool = e.node < 0

proc newModel*(): Model =
  Model(nodes: @[], inputs: @[], outputs: @[], inputNames: @[], outputNames: @[])

proc addNode*(m: Model, op: Op, inputs: openArray[Edge], nOutputs = 1,
              name = ""): Edge =
  ## Append a node consuming already-created nodes (or const nodes added
  ## earlier) and return an edge to its first output.
  check(nOutputs >= 1, "node must have at least one output")
  let id = m.nodes.len
  let nn = Node(id: id,
                name: (if name.len > 0: name else: op.name),
                op: op,
                inputs: @inputs,
                nOutputs: nOutputs)
  m.nodes.add nn
  Edge(node: id, slot: 0)

proc addConst*(m: Model, t: Tensor, name = ""): Edge =
  addNode(m, constOp(t), [], 1, name)

proc addSource*(m: Model, name: string, f: Fact): Edge =
  let id = m.nodes.len
  let nn = Node(id: id, name: name, op: newOp(okSource, name), inputs: @[],
                nOutputs: 1, facts: @[f])
  m.nodes.add nn
  Edge(node: id, slot: 0)

proc addInput*(m: Model, name: string, f: Fact): Edge =
  let e = addSource(m, name, f)
  m.inputs.add e
  m.inputNames.add name
  e

proc addOutput*(m: Model, e: Edge, name = ""): void =
  m.outputs.add e
  m.outputNames.add name

proc factOfTensor*(t: Tensor): Fact =
  var ds: seq[Dim]
  for s in t.shape: ds.add dimConst(s.int64)
  let tv = trackTensorDimVals(t)
  Fact(dtype: t.dtype, dims: ds, hasDimVals: tv.ok, dimVals: tv.vals)

proc outputFact*(m: Model, k: int): Fact =
  check(k >= 0 and k < m.outputs.len, "output index " & $k & " out of range")
  let e = m.outputs[k]
  check(e.node >= 0 and e.node < m.nodes.len, "invalid model output edge")
  let n = m.nodes[e.node]
  check(e.slot >= 0 and e.slot < n.facts.len, "model output has no inferred fact")
  n.facts[e.slot]

proc inputFact*(m: Model, k: int): Fact =
  check(k >= 0 and k < m.inputs.len, "input index " & $k & " out of range")
  let e = m.inputs[k]
  check(e.node >= 0 and e.node < m.nodes.len, "invalid model input edge")
  let n = m.nodes[e.node]
  check(n.facts.len > 0, "model input has no fact")
  n.facts[0]

proc setInputFact*(m: Model, k: int, f: Fact): void =
  check(k >= 0 and k < m.inputs.len, "input index " & $k & " out of range")
  let e = m.inputs[k]
  check(e.node >= 0 and e.node < m.nodes.len, "invalid model input edge")
  m.nodes[e.node].facts = @[f]

proc inferModelFacts*(m: Model): void
proc runModel*(m: Model, inputs: openArray[Tensor]): seq[Tensor]
proc runModelImpl(m: Model, inputs: openArray[Tensor],
                  overrideInputFacts: openArray[Fact]): seq[Tensor]

proc inferIfFacts(n: Node, infos: openArray[InputInfo]): seq[Fact] =
  let thenM = n.subModels[0]
  let elseM = n.subModels[1]
  check(thenM.inputs.len + 1 == n.inputs.len and elseM.inputs.len + 1 == n.inputs.len,
        "If: subgraph outer input count mismatch")
  for k in 0 ..< thenM.inputs.len:
    check(infos[1 + k].present, "If: outer tensor input is absent")
    thenM.setInputFact(k, infos[1 + k].fact)
    elseM.setInputFact(k, infos[1 + k].fact)
  inferModelFacts(thenM)
  inferModelFacts(elseM)
  check(thenM.outputs.len == n.nOutputs, "If: branch output count mismatch")
  result = newSeq[Fact](n.nOutputs)
  for k in 0 ..< n.nOutputs:
    result[k] = thenM.outputFact(k)

proc inferLoopFacts(n: Node, infos: openArray[InputInfo]): seq[Fact] =
  let bodyM = n.subModels[0]
  let nCarried = n.nOutputs
  check(bodyM.inputs.len >= 2 + nCarried, "Loop: body input count mismatch")
  let nOuter = bodyM.inputs.len - 2 - nCarried
  check(n.inputs.len == 2 + nCarried + nOuter, "Loop: node input count mismatch")
  bodyM.setInputFact(0, Fact(dtype: dtI64, dims: @[]))
  bodyM.setInputFact(1, Fact(dtype: dtBool, dims: @[]))
  for c in 0 ..< nCarried:
    check(infos[2 + c].present, "Loop: carried input is absent")
    bodyM.setInputFact(2 + c, infos[2 + c].fact)
  for j in 0 ..< nOuter:
    check(infos[2 + nCarried + j].present, "Loop: outer input is absent")
    bodyM.setInputFact(2 + nCarried + j, infos[2 + nCarried + j].fact)
  inferModelFacts(bodyM)
  check(bodyM.outputs.len == 1 + nCarried,
        "Loop: only carried outputs are supported, got " & $bodyM.outputs.len &
        " body outputs for " & $nCarried & " carried inputs")
  result = newSeq[Fact](nCarried)
  for c in 0 ..< nCarried:
    result[c] = bodyM.outputFact(1 + c)

proc inferModelFacts*(m: Model): void =
  ## Recompute facts for every node in topological order. Source nodes keep
  ## their user supplied fact; constant nodes derive theirs from their tensor.
  for i, n in m.nodes:
    if n.op.kind == okConst:
      check(not n.op.value.isNil, "const node '" & n.name & "' has no value")
      n.facts = @[factOfTensor(n.op.value)]
  for i, n in m.nodes:
    if n.op.kind in {okSource, okConst}:
      if n.op.kind == okSource:
        check(n.facts.len >= 1, "source node '" & n.name &
              "' has no fact; set the input fact first")
      continue
    var infos = newSeq[InputInfo](n.inputs.len)
    for k, e in n.inputs:
      if e.node < 0:
        infos[k] = InputInfo(present: false)
      else:
        check(e.node < m.nodes.len, "invalid edge to node " & $e.node)
        let p = m.nodes[e.node]
        if e.node >= i:
          # Only constant nodes may be forward referenced (for example a bias
          # created by the optimizer); their facts were filled above.
          check(p.op.kind == okConst,
                "model nodes are not in topological order: node " & $i &
                " consumes node " & $e.node)
        check(e.slot >= 0 and e.slot < p.facts.len,
              "invalid edge slot " & $e.slot & " on node " & $e.node)
        var inf = InputInfo(present: true, fact: p.facts[e.slot])
        if p.op.kind == okConst: inf.value = p.op.value
        infos[k] = inf
    let outs = if n.op.kind == okIf: inferIfFacts(n, infos)
               elif n.op.kind == okLoop: inferLoopFacts(n, infos)
               else: inferOp(n.op, infos, n.nOutputs)
    check(outs.len == n.nOutputs, "node " & $i & " inferred " & $outs.len &
          " facts for " & $n.nOutputs & " outputs")
    n.facts = outs
  for k in 0..<m.outputs.len:
    discard m.outputFact(k)

proc boolValue(t: Tensor): bool =
  check(t.numel > 0, "condition tensor must not be empty")
  if t.dtype == dtBool: t.data[0] != 0
  else: t.toFloats()[0] != 0.0

proc intScalarValue(t: Tensor): int64 =
  check(t.numel > 0, "integer scalar tensor must not be empty")
  case t.dtype
  of dtI64: cast[ptr int64](addr t.data[0])[]
  of dtI32: cast[ptr int32](addr t.data[0])[].int64
  of dtI16: cast[ptr int16](addr t.data[0])[].int64
  of dtI8, dtU8, dtBool: int64(t.data[0])
  else: int64(t.toFloats()[0])

proc runLoopNode(n: Node, nodeIns: openArray[Tensor]): seq[Tensor] =
  let bodyM = n.subModels[0]
  let nCarried = n.nOutputs
  let trip = int(intScalarValue(nodeIns[0]))
  var condT = nodeIns[1]
  var carried = nodeIns[2 ..< 2 + nCarried]
  let outerT = nodeIns[2 + nCarried ..< nodeIns.len]
  check(2 + nCarried + outerT.len == bodyM.inputs.len,
        "Loop: body input count mismatch at runtime")
  var bodyFacts = newSeq[Fact](bodyM.inputs.len)
  for it in 0 ..< trip:
    let iterT = scalar[int64](it.int64)
    let bodyIns = @[iterT, condT] & carried & outerT
    for k in 0 ..< bodyM.inputs.len:
      bodyFacts[k] = factOfTensor(bodyIns[k])
    let bodyOuts = runModelImpl(bodyM, bodyIns, bodyFacts)
    check(bodyOuts.len == 1 + nCarried, "Loop: unexpected body output count")
    condT = bodyOuts[0]
    carried = bodyOuts[1 ..< 1 + nCarried]
    if not boolValue(condT): break
  result = carried

proc runModelImpl(m: Model, inputs: openArray[Tensor],
                  overrideInputFacts: openArray[Fact]): seq[Tensor] =
  ## Evaluate a model on concrete input tensors.
  check(inputs.len == m.inputs.len, "model expects " & $m.inputs.len &
        " input(s), got " & $inputs.len)
  # Flat value slots (one allocation instead of one seq per node) and a
  # last-use reference counter per slot: once a value has been consumed by
  # all its consumers and is not a model output, drop our reference right
  # away so its buffer can be recycled by the allocator during the run.
  var slotBase = newSeq[int](m.nodes.len)
  var totalSlots = 0
  for i, n in m.nodes:
    slotBase[i] = totalSlots
    totalSlots += n.nOutputs
  var vals = newSeq[Tensor](totalSlots)
  var usesLeft = newSeq[int](totalSlots)
  for i, n in m.nodes:
    if n.op.kind == okConst:
      check(not n.op.value.isNil, "const node '" & n.name & "' has no value")
      vals[slotBase[i]] = n.op.value
    for e in n.inputs:
      if e.node >= 0 and e.node < m.nodes.len and e.slot >= 0 and
         e.slot < m.nodes[e.node].nOutputs:
        inc usesLeft[slotBase[e.node] + e.slot]
  for e in m.outputs:
    if e.node >= 0 and e.node < m.nodes.len and e.slot >= 0 and
       e.slot < m.nodes[e.node].nOutputs:
      inc usesLeft[slotBase[e.node] + e.slot]
  for k, e in m.inputs:
    check(e.node >= 0 and e.node < m.nodes.len, "invalid model input edge")
    check(e.slot >= 0 and e.slot < m.nodes[e.node].nOutputs, "invalid model input slot")
    check(inputs[k] != nil, "model input " & $k & " is nil")
    let src = m.nodes[e.node]
    check(src.op.kind == okSource, "model input edge must reference a source node")
    if overrideInputFacts.len > 0 or src.facts.len > 0:
      let f = if overrideInputFacts.len > 0: overrideInputFacts[k] else: src.facts[0]
      check(inputs[k].dtype == f.dtype, "input '" & src.name & "' dtype mismatch: expected " &
            $f.dtype & ", got " & $inputs[k].dtype)
      if f.isFullyConcrete:
        let want = f.concreteShape
        check(inputs[k].shape == want, "input '" & src.name & "' shape mismatch: expected " &
              $want & ", got " & $inputs[k].shape)
    vals[slotBase[e.node] + e.slot] = inputs[k]
  var insBuf: array[16, Tensor]
  for i, n in m.nodes:
    if n.op.kind in {okSource, okConst}:
      continue
    var insHeap: seq[Tensor]
    if n.inputs.len <= insBuf.len:
      for k, e in n.inputs:
        if e.node < 0:
          insBuf[k] = nil
        else:
          check(e.node < m.nodes.len, "invalid edge to node " & $e.node)
          check(e.slot >= 0 and e.slot < m.nodes[e.node].nOutputs, "invalid edge slot")
          insBuf[k] = vals[slotBase[e.node] + e.slot]
    else:
      insHeap = newSeq[Tensor](n.inputs.len)
      for k, e in n.inputs:
        if e.node < 0:
          insHeap[k] = nil
        else:
          check(e.node < m.nodes.len, "invalid edge to node " & $e.node)
          check(e.slot >= 0 and e.slot < m.nodes[e.node].nOutputs, "invalid edge slot")
          insHeap[k] = vals[slotBase[e.node] + e.slot]
    var outs: seq[Tensor]
    if n.op.kind == okIf:
      var nodeIns = newSeq[Tensor](n.inputs.len)
      for k in 0 ..< n.inputs.len:
        nodeIns[k] = if n.inputs.len <= insBuf.len: insBuf[k] else: insHeap[k]
      let subIdx = if boolValue(nodeIns[0]): 0 else: 1
      let subM = n.subModels[subIdx]
      outs = runModel(subM, nodeIns[1 ..< nodeIns.len])
    elif n.op.kind == okLoop:
      var nodeIns = newSeq[Tensor](n.inputs.len)
      for k in 0 ..< n.inputs.len:
        nodeIns[k] = if n.inputs.len <= insBuf.len: insBuf[k] else: insHeap[k]
      outs = runLoopNode(n, nodeIns)
    else:
      outs = if n.inputs.len <= insBuf.len:
               evalOp(n.op, insBuf[0 ..< n.inputs.len], n.nOutputs)
             else:
               evalOp(n.op, insHeap, n.nOutputs)
    check(outs.len == n.nOutputs, "node " & $i & " produced wrong output count")
    for s, t in outs:
      vals[slotBase[i] + s] = t
    for k, e in n.inputs:
      if n.inputs.len <= insBuf.len: insBuf[k] = nil
      else: insHeap[k] = nil
      if e.node >= 0 and e.slot >= 0:
        let slot = slotBase[e.node] + e.slot
        dec usesLeft[slot]
        if usesLeft[slot] == 0:
          vals[slot] = nil
  result = newSeq[Tensor](m.outputs.len)
  for k, e in m.outputs:
    check(e.node >= 0 and e.node < m.nodes.len and e.slot < m.nodes[e.node].nOutputs,
          "invalid model output edge")
    result[k] = vals[slotBase[e.node] + e.slot]
    check(result[k] != nil, "model output " & $k & " was not produced")

proc runModel*(m: Model, inputs: openArray[Tensor]): seq[Tensor] =
  ## Evaluate a model on concrete input tensors.
  runModelImpl(m, inputs, [])

proc `$`*(e: Edge): string =
  if e.node < 0: "<absent>"
  elif e.slot == 0: "node" & $e.node
  else: "node" & $e.node & ":" & $e.slot

proc summary*(m: Model): string =
  ## Short multi-line dump of the model, useful for debugging and CLI output.
  result = "Model: " & $m.nodes.len & " nodes, " & $m.inputs.len &
           " input(s), " & $m.outputs.len & " output(s)\n"
  for k, n in m.inputNames:
    result.add "  input[" & $k & "] " & n & " : "
    if m.inputs[k].node >= 0 and m.nodes[m.inputs[k].node].facts.len > 0:
      result.add $m.nodes[m.inputs[k].node].facts[0]
    result.add "\n"
  for k, n in m.outputNames:
    result.add "  output[" & $k & "] " & n & " : "
    if m.outputs[k].node >= 0 and m.nodes[m.outputs[k].node].facts.len > m.outputs[k].slot:
      result.add $m.nodes[m.outputs[k].node].facts[m.outputs[k].slot]
    result.add "\n"
