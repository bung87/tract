## Typed compute graph.
##
## A `Model` is a list of `Node`s in topological order. Each node holds an `Op`,
## edges to the nodes producing its inputs, and may produce several output
## slots (`Split`, `TopK`, `MaxPool` indices, `Dropout` mask, ...). An `Edge`
## addresses one output slot of one node; `node == -1` marks an absent optional
## input.
import errors, dim, tensor, fact, op, infer, eval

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
  Fact(dtype: t.dtype, dims: ds)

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
    let outs = inferOp(n.op, infos, n.nOutputs)
    check(outs.len == n.nOutputs, "node " & $i & " inferred " & $outs.len &
          " facts for " & $n.nOutputs & " outputs")
    n.facts = outs
  for k in 0..<m.outputs.len:
    discard m.outputFact(k)

proc runModel*(m: Model, inputs: openArray[Tensor]): seq[Tensor] =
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
    if src.facts.len > 0:
      let f = src.facts[0]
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
    let outs = if n.inputs.len <= insBuf.len:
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
