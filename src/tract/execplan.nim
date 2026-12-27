## Static execution plans and per-State intermediate buffer reuse.
##
## A `PlanCache` builds `RunPlan`s for concrete input shape/dtype signatures of an
## optimized `Model`. Plans precompute slot layout, use counts, concrete output
## shapes and in-place eligibility, and retain a pool of exclusive intermediate
## Tensor buffers across runs. Model inputs, model outputs, constants and tensors
## sharing storage with another live view are never recycled or overwritten in
## place. A `PlanCache` belongs to one `State` and must stay on one thread.
import errors, dtype, dim, tensor, fact, op, infer, model, eval

type
  PlanStats* = object
    ## Cumulative statistics for the most recently used execution plan.
    runs*: int
    poolHits*: int
    ## Number of times a candidate buffer had to be allocated because no free
    ## pooled tensor with sufficient capacity existed.
    poolMisses*: int
    inPlaceOps*: int
    ## Number of free buffers retained by the pool after the last run.
    retainedBuffers*: int
    retainedBytes*: int

  RunPlan = ref object
    model: Model
    inputShapes: seq[seq[int]]
    inputDTypes: seq[DType]
    slotBase: seq[int]
    totalSlots: int
    initialUses: seq[int]
    outFacts: seq[Fact]
    outShapes: seq[seq[int]]
    outConcrete: seq[bool]
    outDTypes: seq[DType]
    protectedSlot: seq[bool]
    nodePoolable: seq[bool]
    nodeInPlace: seq[uint8]
    vals: seq[Tensor]
    usesLeft: seq[int]
    slotPoolable: seq[bool]
    freeBufs: seq[Tensor]
    stats: PlanStats

  PlanCache* = ref object
    plans: seq[RunPlan]
    checkedControlFlow: bool
    hasControlFlow: bool
    inPlace*: bool  ## opt-in in-place unary/binary on exclusive last-use buffers

const
  inPlaceUnaryLimit = 1'u8
  inPlaceClip = 2'u8
  inPlaceBinary = 3'u8

proc newPlanCache*(inPlace: bool = false): PlanCache =
  PlanCache(plans: @[], inPlace: inPlace)

proc sameShapeOpen(a: openArray[int], b: seq[int]): bool =
  if a.len != b.len: return false
  for i in 0 ..< a.len:
    if a[i] != b[i]: return false
  true

proc sameStorage(a, b: Tensor): bool =
  # Note: Tensor overloads `==` for deep value equality; compare ref identities.
  if a.isNil or b.isNil: return false
  if cast[pointer](a) == cast[pointer](b): return true
  if a.data.len > 0 and b.data.len > 0:
    return unsafeAddr(a.data[0]) == unsafeAddr(b.data[0])
  false

proc isInPlaceUnaryKind(k: OpKind): bool =
  k in {okNeg, okAbs, okReciprocal, okSqrt, okExp, okLog, okCeil, okFloor, okRound,
        okSign, okSin, okCos, okTan, okAsin, okAcos, okAtan, okSinh, okCosh,
        okSigmoid, okTanh, okRelu, okLeakyRelu, okElu, okSelu, okHardSigmoid,
        okHardSwish, okSoftplus, okSoftsign, okGelu, okMish, okSilu, okErf}

proc isDstCapableKind(k: OpKind): bool =
  isElementwiseBinary(k) or isElementwiseUnary(k) or
    k in {okClip, okSoftmax, okLogSoftmax, okMatMul, okGemm, okConv,
          okAveragePool, okGlobalAveragePool, okGlobalMaxPool,
          okBatchNorm, okLayerNorm}

proc modelHasControlFlow(m: Model): bool =
  for n in m.nodes:
    if n.op.kind in {okIf, okLoop}: return true
  false

proc buildRunPlan(m: Model, inputs: openArray[Tensor], enableInPlace: bool): RunPlan =
  result = RunPlan(model: m)
  result.inputShapes = newSeq[seq[int]](inputs.len)
  result.inputDTypes = newSeq[DType](inputs.len)
  for k, t in inputs:
    result.inputShapes[k] = t.shape
    result.inputDTypes[k] = t.dtype
  result.slotBase = newSeq[int](m.nodes.len)
  var totalSlots = 0
  for i, n in m.nodes:
    result.slotBase[i] = totalSlots
    totalSlots += n.nOutputs
  result.totalSlots = totalSlots
  result.initialUses = newSeq[int](totalSlots)
  result.outFacts = newSeq[Fact](totalSlots)
  result.outShapes = newSeq[seq[int]](totalSlots)
  result.outConcrete = newSeq[bool](totalSlots)
  result.outDTypes = newSeq[DType](totalSlots)
  result.protectedSlot = newSeq[bool](totalSlots)
  result.nodePoolable = newSeq[bool](m.nodes.len)
  result.nodeInPlace = newSeq[uint8](m.nodes.len)
  result.vals = newSeq[Tensor](totalSlots)
  result.usesLeft = newSeq[int](totalSlots)
  result.slotPoolable = newSeq[bool](totalSlots)

  for i, n in m.nodes:
    for e in n.inputs:
      if e.node >= 0 and e.node < m.nodes.len and e.slot >= 0 and
         e.slot < m.nodes[e.node].nOutputs:
        inc result.initialUses[result.slotBase[e.node] + e.slot]
  for e in m.outputs:
    if e.node >= 0 and e.node < m.nodes.len and e.slot >= 0 and
       e.slot < m.nodes[e.node].nOutputs:
      inc result.initialUses[result.slotBase[e.node] + e.slot]
      result.protectedSlot[result.slotBase[e.node] + e.slot] = true
  for e in m.inputs:
    if e.node >= 0 and e.node < m.nodes.len and e.slot >= 0 and
       e.slot < m.nodes[e.node].nOutputs:
      result.protectedSlot[result.slotBase[e.node] + e.slot] = true

  for i, n in m.nodes:
    let base = result.slotBase[i]
    if n.op.kind == okConst:
      check(not n.op.value.isNil, "const node '" & n.name & "' has no value")
      let f = factOfTensor(n.op.value)
      for s in 0 ..< n.nOutputs:
        result.outFacts[base + s] = f
        if f.isFullyConcrete:
          result.outShapes[base + s] = f.concreteShape
          result.outConcrete[base + s] = true
        result.outDTypes[base + s] = f.dtype
      continue
    if n.op.kind == okSource:
      for k, ie in m.inputs:
        if ie.node == i and ie.slot < n.nOutputs:
          let f = fact(inputs[k].dtype, inputs[k].shape)
          result.outFacts[base + ie.slot] = f
          result.outShapes[base + ie.slot] = inputs[k].shape
          result.outConcrete[base + ie.slot] = true
          result.outDTypes[base + ie.slot] = inputs[k].dtype
      continue

    var infos = newSeq[InputInfo](n.inputs.len)
    for k, e in n.inputs:
      if e.node < 0 or e.node >= m.nodes.len or e.slot < 0 or
         e.slot >= m.nodes[e.node].nOutputs:
        infos[k] = InputInfo(present: false)
      else:
        let ps = result.slotBase[e.node] + e.slot
        var inf = InputInfo(present: true, fact: result.outFacts[ps])
        let prod = m.nodes[e.node]
        if prod.op.kind == okConst: inf.value = prod.op.value
        infos[k] = inf
    let facts = inferOp(n.op, infos, n.nOutputs)
    if facts.len != n.nOutputs: continue
    for s in 0 ..< n.nOutputs:
      let f = facts[s]
      result.outFacts[base + s] = f
      result.outDTypes[base + s] = f.dtype
      if f.isFullyConcrete:
        result.outShapes[base + s] = f.concreteShape
        result.outConcrete[base + s] = true

    let outSlot = base
    if n.nOutputs == 1 and n.op.kind != okIdentity and
       n.op.kind != okReshape and n.op.kind != okFlatten and
       n.op.kind != okSqueeze and n.op.kind != okUnsqueeze and
       n.op.kind != okTranspose and n.op.kind != okCast and
       n.op.kind != okDropout and isDstCapableKind(n.op.kind) and
       result.outConcrete[outSlot]:
      result.nodePoolable[i] = true

    if enableInPlace and n.inputs.len >= 1 and result.outConcrete[outSlot]:
      let outDt = result.outDTypes[outSlot]
      if n.op.kind in {okAdd, okSub, okMul, okDiv, okMax, okMin, okMod} and
         n.inputs.len == 2 and outDt notin {dtF16, dtBF16}:
        let e0 = n.inputs[0]
        let e1 = n.inputs[1]
        if e0.node >= 0 and e1.node >= 0:
          let s0 = result.slotBase[e0.node] + e0.slot
          let s1 = result.slotBase[e1.node] + e1.slot
          if s0 < result.outConcrete.len and s1 < result.outConcrete.len and
             result.outConcrete[s0] and result.outConcrete[s1] and
             result.outDTypes[s0] == outDt and result.outDTypes[s1] == outDt and
             result.outShapes[s0] == result.outShapes[outSlot]:
            result.nodeInPlace[i] = inPlaceBinary
      if result.nodeInPlace[i] == 0 and
         isInPlaceUnaryKind(n.op.kind) and n.nOutputs == 1:
        let e0 = n.inputs[0]
        if e0.node >= 0:
          let s0 = result.slotBase[e0.node] + e0.slot
          if s0 < result.outDTypes.len and
             result.outDTypes[s0] == outDt and
             ((outDt in {dtF32, dtF64}) or
              (outDt.isInt and n.op.kind in {okNeg, okAbs, okRelu, okSign})):
            result.nodeInPlace[i] = inPlaceUnaryLimit
      if result.nodeInPlace[i] == 0 and n.op.kind == okClip and
         outDt notin {dtF16, dtBF16} and outDt.isFloat:
        result.nodeInPlace[i] = inPlaceClip

proc takeCandidate(plan: RunPlan, dtype: DType, shape: seq[int],
                   needBytes: int): tuple[t: Tensor, fromPool: bool] =
  var bestIdx = -1
  var bestSize = int.high
  for i in countdown(plan.freeBufs.len - 1, 0):
    let cap = plan.freeBufs[i].data.len
    if cap == needBytes:
      bestIdx = i
      break
    if cap >= needBytes and cap < bestSize:
      bestSize = cap
      bestIdx = i
  if bestIdx >= 0:
    result.t = plan.freeBufs[bestIdx]
    plan.freeBufs[bestIdx] = plan.freeBufs[^1]
    plan.freeBufs.setLen(plan.freeBufs.len - 1)
    result.fromPool = true
  else:
    result.t = newTensorRaw(dtype, shape)
    result.fromPool = false
  result.t.dtype = dtype
  if result.t.shape.len != shape.len:
    result.t.shape = newSeq[int](shape.len)
  for i in 0 ..< shape.len:
    result.t.shape[i] = shape[i]

proc inputsMatch(plan: RunPlan, inputs: openArray[Tensor]): bool =
  if inputs.len != plan.inputShapes.len: return false
  for k, t in inputs:
    if t.isNil or t.dtype != plan.inputDTypes[k] or
       not sameShapeOpen(t.shape, plan.inputShapes[k]):
      return false
  true

proc runPlan(plan: RunPlan, m: Model, inputs: openArray[Tensor]): seq[Tensor] =
  for k, e in m.inputs:
    check(inputs[k] != nil, "model input " & $k & " is nil")
    let src = m.nodes[e.node]
    if src.facts.len > 0:
      let f = src.facts[0]
      check(inputs[k].dtype == f.dtype, "input '" & src.name & "' dtype mismatch: expected " &
            $f.dtype & ", got " & $inputs[k].dtype)
      if f.isFullyConcrete:
        check(sameShapeOpen(inputs[k].shape, f.concreteShape),
              "input '" & src.name & "' shape mismatch: expected " &
              $f.concreteShape & ", got " & $inputs[k].shape)

  let totalSlots = plan.totalSlots
  if totalSlots > 0:
    copyMem(addr plan.usesLeft[0], unsafeAddr plan.initialUses[0],
            totalSlots * sizeof(int))
  for i in 0 ..< totalSlots:
    plan.vals[i] = nil
    plan.slotPoolable[i] = false
  for i, n in m.nodes:
    if n.op.kind == okConst:
      plan.vals[plan.slotBase[i]] = n.op.value
  for k, e in m.inputs:
    plan.vals[plan.slotBase[e.node] + e.slot] = inputs[k]

  template releaseInputSlot(s: int) =
    block:
      let si = s
      dec plan.usesLeft[si]
      if plan.usesLeft[si] == 0:
        if plan.slotPoolable[si] and not plan.protectedSlot[si]:
          plan.freeBufs.add(plan.vals[si])
        plan.vals[si] = nil
        plan.slotPoolable[si] = false

  var insBuf: array[16, Tensor]
  var inPlaceSlot = -1
  for i, n in m.nodes:
    if n.op.kind in {okSource, okConst}:
      continue
    let base = plan.slotBase[i]
    var insHeap: seq[Tensor]
    if n.inputs.len <= insBuf.len:
      for k, e in n.inputs:
        insBuf[k] = (if e.node < 0: nil else: plan.vals[plan.slotBase[e.node] + e.slot])
    else:
      insHeap = newSeq[Tensor](n.inputs.len)
      for k, e in n.inputs:
        insHeap[k] = (if e.node < 0: nil else: plan.vals[plan.slotBase[e.node] + e.slot])

    var dst: Tensor = nil
    inPlaceSlot = -1
    if n.nOutputs == 1 and plan.nodeInPlace[i] != 0 and n.inputs.len >= 1:
      let e0 = n.inputs[0]
      if e0.node >= 0:
        let s0 = plan.slotBase[e0.node] + e0.slot
        if plan.slotPoolable[s0] and not plan.protectedSlot[s0] and
           plan.usesLeft[s0] == 1 and not plan.vals[s0].isNil and
           plan.outConcrete[base] and
           plan.vals[s0].dtype == plan.outDTypes[base]:
          var shapeOk = plan.vals[s0].shape == plan.outShapes[base]
          if shapeOk and plan.nodeInPlace[i] == inPlaceBinary:
            # Every additional input must be a distinct slot; sharing the
            # in-place slot is already ruled out by usesLeft == 1, and equal
            # output/input0 shape keeps element indexing identical.
            for k in 1 ..< n.inputs.len:
              if n.inputs[k].node == e0.node and n.inputs[k].slot == e0.slot:
                shapeOk = false
          if shapeOk:
            dst = plan.vals[s0]
            inPlaceSlot = s0

    var usedPooledCandidate = false
    if dst == nil and plan.nodePoolable[i] and plan.outConcrete[base]:
      let needBytes = shapeNumel(plan.outShapes[base]) * dtypeSize(plan.outDTypes[base])
      let cand = takeCandidate(plan, plan.outDTypes[base], plan.outShapes[base], needBytes)
      dst = cand.t
      usedPooledCandidate = cand.fromPool
      if cand.fromPool:
        inc plan.stats.poolHits
      else:
        inc plan.stats.poolMisses

    var outs: seq[Tensor]
    if n.inputs.len <= insBuf.len:
      outs = evalOp(n.op, insBuf[0 ..< n.inputs.len], n.nOutputs, dst)
    else:
      outs = evalOp(n.op, insHeap, n.nOutputs, dst)
    check(outs.len == n.nOutputs, "node " & $i & " produced wrong output count")

    var candidateUsed = false
    for o in outs:
      if sameStorage(dst, o):
        candidateUsed = true
        break
    var transferredInPlace = false
    if inPlaceSlot >= 0 and outs.len == 1 and cast[pointer](outs[0]) == cast[pointer](dst):
      transferredInPlace = true
      inc plan.stats.inPlaceOps
    if dst != nil and not candidateUsed and inPlaceSlot < 0:
      # Candidate came from takeCandidate (not from an input slot), was not
      # returned by any output, and remains exclusively owned by this runner.
      plan.freeBufs.add(dst)

    for s in 0 ..< n.nOutputs:
      let os = base + s
      plan.vals[os] = outs[s]
      var poolable = outs[s] != nil and not plan.protectedSlot[os]
      if outs[s] != nil and not (transferredInPlace and s == 0):
        for k, e in n.inputs:
          if e.node >= 0:
            let islot = plan.slotBase[e.node] + e.slot
            let u = plan.vals[islot]
            if sameStorage(outs[s], u):
              poolable = false
              plan.slotPoolable[islot] = false
        for s2 in 0 ..< s:
          if sameStorage(outs[s], outs[s2]):
            poolable = false
            plan.slotPoolable[base + s2] = false
      plan.slotPoolable[os] = poolable

    if transferredInPlace:
      plan.slotPoolable[inPlaceSlot] = false
      plan.vals[inPlaceSlot] = nil

    for k, e in n.inputs:
      if n.inputs.len <= insBuf.len: insBuf[k] = nil
      elif insHeap.len > k: insHeap[k] = nil
      if e.node >= 0 and e.slot >= 0:
        let islot = plan.slotBase[e.node] + e.slot
        if transferredInPlace and islot == inPlaceSlot:
          dec plan.usesLeft[islot]
        else:
          releaseInputSlot(islot)

  result = newSeq[Tensor](m.outputs.len)
  for k, e in m.outputs:
    result[k] = plan.vals[plan.slotBase[e.node] + e.slot]
    check(result[k] != nil, "model output " & $k & " was not produced")

  var retainedBytes = 0
  for i in 0 ..< totalSlots:
    if plan.vals[i] != nil and plan.slotPoolable[i] and not plan.protectedSlot[i]:
      plan.freeBufs.add(plan.vals[i])
    plan.vals[i] = nil
    plan.slotPoolable[i] = false
  for b in plan.freeBufs:
    retainedBytes += b.data.len
  inc plan.stats.runs
  plan.stats.retainedBuffers = plan.freeBufs.len
  plan.stats.retainedBytes = retainedBytes

proc runCached*(cache: PlanCache, m: Model, inputs: openArray[Tensor]): seq[Tensor] =
  ## Run an optimized model through a cached static plan when possible, falling
  ## back to `runModel` for control flow or highly dynamic shape signatures.
  check(cache != nil and m != nil, "plan cache or model is nil")
  if not cache.checkedControlFlow:
    cache.hasControlFlow = modelHasControlFlow(m)
    cache.checkedControlFlow = true
  if cache.hasControlFlow or inputs.len != m.inputs.len:
    return runModel(m, inputs)
  for p in cache.plans:
    if inputsMatch(p, inputs):
      return runPlan(p, m, inputs)
  if cache.plans.len < 8:
    let p = buildRunPlan(m, inputs, cache.inPlace)
    cache.plans.add p
    return runPlan(p, m, inputs)
  runModel(m, inputs)

proc lastPlanStats*(cache: PlanCache, inputs: openArray[Tensor]): PlanStats =
  ## Stats of the cached plan matching `inputs` (or an empty PlanStats value).
  if cache == nil: return PlanStats()
  for p in cache.plans:
    if inputsMatch(p, inputs): return p.stats
