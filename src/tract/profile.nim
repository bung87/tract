## Per-operator execution profiling on concrete input tensors.
##
## Warmup runs execute the normal graph runner; timed runs execute the same
## optimized model with last-use slot release while measuring `evalOp` wall time
## per node with a monotonic clock. Control-flow nodes (`If`, `Loop`) report the
## total time of their nested subgraph execution as one node.
import std/[monotimes, times, tables, strutils]
import errors, dtype, tensor, fact, op, infer, model, eval, runtime

type
  NodeProfile* = object
    nodeId*: int
    name*: string
    opName*: string
    calls*: int
    meanMs*: float64
    share*: float64
    outputShape*: seq[int]
    outputDType*: DType

  OpProfileSummary* = object
    opName*: string
    nodeCount*: int
    meanMsPerRun*: float64
    share*: float64

  ModelProfile* = object
    runs*: int
    meanRunMs*: float64       ## instrumented wall mean across timed runs
    sumNodeMsPerRun*: float64 ## sum of per-node means (includes clock overhead)
    nodes*: seq[NodeProfile]  ## sorted by meanMs descending

proc profileModel*(m: Model, inputs: openArray[Tensor], runs = 10,
                   warmup = 2): ModelProfile =
  ## Profile an (already optimized) `Model`. Nodes are returned sorted by
  ## descending mean time per run; `share` is relative to `sumNodeMsPerRun`.
  check(m != nil, "profileModel: model is nil")
  check(runs >= 1, "profileModel: runs must be >= 1")
  check(warmup >= 0, "profileModel: warmup must be >= 0")
  for i in 0 ..< warmup:
    discard runModel(m, inputs)

  var slotBase = newSeq[int](m.nodes.len)
  var totalSlots = 0
  for i, n in m.nodes:
    slotBase[i] = totalSlots
    totalSlots += n.nOutputs
  var initialUses = newSeq[int](totalSlots)
  for n in m.nodes:
    for e in n.inputs:
      if e.node >= 0 and e.slot >= 0:
        inc initialUses[slotBase[e.node] + e.slot]
  for e in m.outputs:
    if e.node >= 0 and e.slot >= 0:
      inc initialUses[slotBase[e.node] + e.slot]

  var nodeNs = newSeq[int64](m.nodes.len)
  var nodeCalls = newSeq[int](m.nodes.len)
  var wallNsTotal = 0.0
  var vals = newSeq[Tensor](totalSlots)
  var usesLeft = newSeq[int](totalSlots)
  var insBuf: array[16, Tensor]

  for r in 0 ..< runs:
    if totalSlots > 0:
      copyMem(addr usesLeft[0], unsafeAddr initialUses[0], totalSlots * sizeof(int))
    for i, n in m.nodes:
      if n.op.kind == okConst: vals[slotBase[i]] = n.op.value
    for k, e in m.inputs:
      vals[slotBase[e.node] + e.slot] = inputs[k]
    let wall0 = getMonoTime()
    for i, n in m.nodes:
      if n.op.kind in {okSource, okConst}:
        continue
      var insHeap: seq[Tensor]
      if n.inputs.len <= insBuf.len:
        for k, e in n.inputs:
          insBuf[k] = (if e.node < 0: nil else: vals[slotBase[e.node] + e.slot])
      else:
        insHeap = newSeq[Tensor](n.inputs.len)
        for k, e in n.inputs:
          insHeap[k] = (if e.node < 0: nil else: vals[slotBase[e.node] + e.slot])
      let t0 = getMonoTime()
      var outs: seq[Tensor]
      if n.inputs.len <= insBuf.len:
        outs = evalOp(n.op, insBuf[0 ..< n.inputs.len], n.nOutputs)
      else:
        outs = evalOp(n.op, insHeap, n.nOutputs)
      let dtNs = (getMonoTime() - t0).inNanoseconds
      nodeNs[i] += dtNs
      inc nodeCalls[i]
      for s, t in outs:
        vals[slotBase[i] + s] = t
      for k, e in n.inputs:
        if n.inputs.len <= insBuf.len: insBuf[k] = nil
        elif insHeap.len > k: insHeap[k] = nil
        if e.node >= 0 and e.slot >= 0:
          let s = slotBase[e.node] + e.slot
          dec usesLeft[s]
          if usesLeft[s] == 0: vals[s] = nil
    wallNsTotal += float64((getMonoTime() - wall0).inNanoseconds)
    for s in 0 ..< totalSlots: vals[s] = nil

  result.runs = runs
  result.meanRunMs = wallNsTotal / float64(runs) / 1e6
  result.nodes = newSeq[NodeProfile](0)
  var sumNodeNs = 0.0
  for i, n in m.nodes:
    if n.op.kind in {okSource, okConst} or nodeCalls[i] == 0: continue
    sumNodeNs += float64(nodeNs[i])
    var sh: seq[int] = @[]
    var odt = dtF32
    if i < m.nodes.len and n.facts.len > 0:
      odt = n.facts[0].dtype
      if n.facts[0].isFullyConcrete: sh = n.facts[0].concreteShape
    result.nodes.add NodeProfile(nodeId: i, name: n.name, opName: n.op.opName(),
      calls: nodeCalls[i], meanMs: float64(nodeNs[i]) / float64(runs) / 1e6,
      outputShape: sh, outputDType: odt)
  result.sumNodeMsPerRun = sumNodeNs / float64(runs) / 1e6
  # Insertion-sort descending by meanMs (models have a few hundred nodes).
  for i in 1 ..< result.nodes.len:
    let v = result.nodes[i]
    var j = i - 1
    while j >= 0 and result.nodes[j].meanMs < v.meanMs:
      result.nodes[j + 1] = result.nodes[j]
      dec j
    result.nodes[j + 1] = v
  for i in 0 ..< result.nodes.len:
    result.nodes[i].share = (if result.sumNodeMsPerRun > 0:
      result.nodes[i].meanMs / result.sumNodeMsPerRun else: 0.0)

proc profile*(r: Runnable, inputs: openArray[Tensor], runs = 10,
              warmup = 2): ModelProfile =
  ## Profile an optimized `Runnable` produced by `intoRunnable`/`prepare`.
  check(r != nil, "profile: runnable is nil")
  profileModel(r.model, inputs, runs, warmup)

proc summarizeOps*(p: ModelProfile): seq[OpProfileSummary] =
  ## Aggregate node profile times by operator type, sorted by descending time.
  var sums = initTable[string, float64]()
  var counts = initTable[string, int]()
  for n in p.nodes:
    sums[n.opName] = sums.getOrDefault(n.opName, 0.0) + n.meanMs
    counts[n.opName] = counts.getOrDefault(n.opName, 0) + 1
  for k, v in sums.pairs:
    result.add OpProfileSummary(opName: k, nodeCount: counts[k],
      meanMsPerRun: v, share: (if p.sumNodeMsPerRun > 0: v / p.sumNodeMsPerRun else: 0.0))
  for i in 1 ..< result.len:
    let v = result[i]
    var j = i - 1
    while j >= 0 and result[j].meanMsPerRun < v.meanMsPerRun:
      result[j + 1] = result[j]
      dec j
    result[j + 1] = v

proc formatProfile*(p: ModelProfile, topN = 20): string =
  ## Format a compact per-op-type summary and top-N slowest nodes report.
  result.add "profile runs=" & $p.runs & " wall_mean_ms=" &
    formatFloat(p.meanRunMs, ffDecimal, 3) & " sum_node_ms=" &
    formatFloat(p.sumNodeMsPerRun, ffDecimal, 3) & "\n"
  result.add "by operator:\n  op                         count   mean_ms   share\n"
  for s in summarizeOps(p):
    var name = s.opName
    if name.len > 26: name = name[0 ..< 26]
    result.add "  " & name.alignLeft(26) & " " & align($s.nodeCount, 5) & "  " &
      align(formatFloat(s.meanMsPerRun, ffDecimal, 3), 8) & "  " &
      align(formatFloat(s.share * 100.0, ffDecimal, 1), 5) & "%\n"
  let k = min(topN, p.nodes.len)
  if k <= 0: return
  result.add "top nodes (" & $k & " of " & $p.nodes.len & "):\n"
  result.add "  id    op                     mean_ms   share  output_shape             name\n"
  for i in 0 ..< k:
    let n = p.nodes[i]
    var opName = n.opName
    if opName.len > 22: opName = opName[0 ..< 22]
    var shStr = $n.outputShape
    if shStr.len > 24: shStr = shStr[0 ..< 24]
    result.add "  " & align($n.nodeId, 4) & "  " & opName.alignLeft(22) & "  " &
      align(formatFloat(n.meanMs, ffDecimal, 4), 8) & "  " &
      align(formatFloat(n.share * 100.0, ffDecimal, 1), 5) & "%  " &
      shStr.alignLeft(24) & " " & n.name & "\n"
