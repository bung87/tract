## ONNX importer: turns a parsed `OnnxModel` into the typed `Model` graph and
## exposes an `InferenceModel` with a tract-like API (`set_input_fact`,
## `analyse`, `into_model`).
import std/[tables, strutils, sets, os]
import errors, dtype, tensor, fact, op, model, onnx_proto, runtime

type
  Importer = ref object
    m: Model
    names: Table[string, Edge]
    opset: int64
    parent: Importer
    seqSplits: Table[string, tuple[src: string, axis: int]]

  InferenceModel* = ref object
    model*: Model
    onnx*: OnnxModel
    analysed*: bool

  OnnxLoader* = object
    baseDir*: string

# ---------------------------------------------------------------------------
# Attribute accessors
# ---------------------------------------------------------------------------

proc findAttr(n: OnnxNode, name: string): int =
  for i, a in n.attrs:
    if a.name == name: return i
  -1

proc hasAttr(n: OnnxNode, name: string): bool = findAttr(n, name) >= 0

proc intAttr(n: OnnxNode, name: string, default: int64): int64 =
  let i = findAttr(n, name)
  if i < 0: return default
  let a = n.attrs[i]
  case a.kind
  of oaInt: a.i
  else: default

proc floatAttr(n: OnnxNode, name: string, default: float32): float32 =
  let i = findAttr(n, name)
  if i < 0: return default
  let a = n.attrs[i]
  case a.kind
  of oaFloat: a.f
  else: default

proc intsAttr(n: OnnxNode, name: string): seq[int64] =
  let i = findAttr(n, name)
  if i < 0: return @[]
  let a = n.attrs[i]
  case a.kind
  of oaInts: a.ints
  of oaInt: @[a.i]
  else: @[]

proc floatsAttr(n: OnnxNode, name: string): seq[float32] =
  let i = findAttr(n, name)
  if i < 0: return @[]
  let a = n.attrs[i]
  case a.kind
  of oaFloats: a.floats
  of oaFloat: @[a.f]
  else: @[]

proc strAttr(n: OnnxNode, name: string, default: string): string =
  let i = findAttr(n, name)
  if i < 0: return default
  let a = n.attrs[i]
  case a.kind
  of oaString: a.s
  else: default

proc tensorAttr(n: OnnxNode, name: string): Tensor =
  let i = findAttr(n, name)
  if i < 0: return nil
  let a = n.attrs[i]
  case a.kind
  of oaTensor: a.t
  else: nil

proc toInts(v: seq[int64]): seq[int] =
  result = newSeq[int](v.len)
  for i, x in v: result[i] = int(x)

# ---------------------------------------------------------------------------
# Tensor helpers for synthesized constant inputs
# ---------------------------------------------------------------------------

proc i64Vec(vals: seq[int64]): Tensor =
  fromSlice[int64](@[vals.len], vals)

proc i64Vec1(v: int64): Tensor =
  fromSlice[int64](@[1], @[v])

proc f32Scalar(v: float32): Tensor =
  let shape: seq[int] = @[]
  fromSlice[float32](shape, @[v])

proc f32Vec(vals: seq[float32]): Tensor =
  fromSlice[float32](@[vals.len], vals)

proc shapeOfSlice(vals: seq[int64]): Tensor = i64Vec(vals)

# ---------------------------------------------------------------------------
# Importer helpers
# ---------------------------------------------------------------------------

proc resolveInput(imp: Importer, name: string): Edge =
  if name.len == 0: return absentEdge()
  if imp.names.hasKey(name): return imp.names[name]
  tractError("onnx: reference to unknown tensor '" & name & "'")

proc synthConst(imp: var Importer, node: OnnxNode, t: Tensor, suffix: string): Edge =
  imp.m.addConst(t, node.name & "/" & suffix)

proc newNode(imp: var Importer, op: Op, inputs: seq[Edge], nOutputs: int,
             node: OnnxNode): Edge =
  let name = if node.name.len > 0: node.name else: node.opType
  result = imp.m.addNode(op, inputs, nOutputs, name)

# ---------------------------------------------------------------------------
# Constant operator payload
# ---------------------------------------------------------------------------

proc constantTensor(node: OnnxNode): Tensor =
  if hasAttr(node, "value"):
    result = tensorAttr(node, "value")
    if result.isNil:
      tractError("onnx: Constant node '" & node.name & "' has non-tensor value attribute")
  elif hasAttr(node, "value_float"):
    result = f32Scalar(floatAttr(node, "value_float", 0.0))
  elif hasAttr(node, "value_floats"):
    result = f32Vec(floatsAttr(node, "value_floats"))
  elif hasAttr(node, "value_int"):
    result = i64Vec1(intAttr(node, "value_int", 0))
  elif hasAttr(node, "value_ints"):
    result = i64Vec(intsAttr(node, "value_ints"))
  else:
    tractError("onnx: Constant node '" & node.name & "' has no supported value attribute")

proc findSplitSource(imp: Importer, seqName: string,
                     srcName: var string, axis: var int): bool =
  var cur = imp
  while cur != nil:
    if cur.seqSplits.hasKey(seqName):
      let entry = cur.seqSplits[seqName]
      srcName = entry.src
      axis = entry.axis
      return true
    cur = cur.parent
  result = false

proc outerRefsOf(g: OnnxGraph, parent: Importer): seq[string] =
  ## Ordered unique outer-scope tensor names referenced by nodes of `g`.
  ## `SequenceAt` on a parent SplitToSequence contributes the split's source
  ## tensor instead of the sequence value itself.
  var localDefs = initHashSet[string]()
  for vi in g.inputs: localDefs.incl(vi.name)
  for init in g.initializers: localDefs.incl(init.name)
  for n in g.nodes:
    for o in n.outputs:
      if o.len > 0: localDefs.incl(o)

  var seen = initHashSet[string]()
  template addOuter(name: string) =
    if name.len > 0 and name notin localDefs and name notin seen:
      seen.incl(name)
      result.add name

  for n in g.nodes:
    for k, inName in n.inputs:
      if n.opType == "SequenceAt" and k == 0:
        var srcName = ""
        var axis = 0
        if not findSplitSource(parent, inName, srcName, axis):
          tractError("onnx: SequenceAt on unknown sequence '" & inName & "'")
        addOuter(srcName)
      else:
        addOuter(inName)

proc importSubModel(g: OnnxGraph, parent: Importer,
                    outerNames: seq[string]): Model
proc importNodes(imp: var Importer, nodes: seq[OnnxNode])

proc graphAttr(node: OnnxNode, name: string): OnnxGraph =
  let i = findAttr(node, name)
  if i < 0 or node.attrs[i].kind != oaGraph or node.attrs[i].g.isNil:
    tractError("onnx: node '" & node.name & "' missing graph attribute '" & name & "'")
  result = node.attrs[i].g[]

# ---------------------------------------------------------------------------
# ONNX op -> typed Op
# ---------------------------------------------------------------------------

proc buildOp(imp: var Importer, node: OnnxNode, opType: string,
             edges: var seq[Edge], nOutputs: int): Op =
  template newSimple(kind: OpKind): Op =
    newOp(kind, if node.name.len > 0: node.name else: node.opType)

  case opType
  # --- element-wise binary -------------------------------------------------
  of "Add": return newSimple(okAdd)
  of "Sub": return newSimple(okSub)
  of "Mul": return newSimple(okMul)
  of "Div": return newSimple(okDiv)
  of "Pow": return newSimple(okPow)
  of "Max": return newSimple(okMax)
  of "Min": return newSimple(okMin)
  of "Mod":
    result = newSimple(okMod)
    result.fmod = intAttr(node, "fmod", 0) != 0
    return
  of "PRelu": return newSimple(okPRelu)
  of "Sum": return newSimple(okSum)
  of "Mean": return newSimple(okMean)

  # --- element-wise unary --------------------------------------------------
  of "Neg": return newSimple(okNeg)
  of "Abs": return newSimple(okAbs)
  of "Reciprocal": return newSimple(okReciprocal)
  of "Sqrt": return newSimple(okSqrt)
  of "Exp": return newSimple(okExp)
  of "Log": return newSimple(okLog)
  of "Ceil": return newSimple(okCeil)
  of "Floor": return newSimple(okFloor)
  of "Round": return newSimple(okRound)
  of "Sign": return newSimple(okSign)
  of "Sin": return newSimple(okSin)
  of "Cos": return newSimple(okCos)
  of "Tan": return newSimple(okTan)
  of "Asin": return newSimple(okAsin)
  of "Acos": return newSimple(okAcos)
  of "Atan": return newSimple(okAtan)
  of "Sinh": return newSimple(okSinh)
  of "Cosh": return newSimple(okCosh)
  of "Sigmoid": return newSimple(okSigmoid)
  of "Tanh": return newSimple(okTanh)
  of "Relu": return newSimple(okRelu)
  of "Softplus": return newSimple(okSoftplus)
  of "Softsign": return newSimple(okSoftsign)
  of "Mish": return newSimple(okMish)
  of "Silu", "Swish": return newSimple(okSilu)
  of "Erf": return newSimple(okErf)
  of "LeakyRelu":
    result = newSimple(okLeakyRelu)
    result.alpha = floatAttr(node, "alpha", 0.01)
    result.beta = floatAttr(node, "beta", 0.0)
    return
  of "Elu":
    result = newSimple(okElu)
    result.alpha = floatAttr(node, "alpha", 1.0)
    result.beta = floatAttr(node, "beta", 0.0)
    return
  of "Selu":
    result = newSimple(okSelu)
    result.alpha = floatAttr(node, "alpha", 1.6732631921768188'f32)
    result.gamma = floatAttr(node, "gamma", 1.0507010221481323'f32)
    result.beta = floatAttr(node, "beta", 0.0)
    return
  of "HardSigmoid":
    result = newSimple(okHardSigmoid)
    result.alpha = floatAttr(node, "alpha", 0.2'f32)
    result.beta = floatAttr(node, "beta", 0.5'f32)
    result.gamma = floatAttr(node, "gamma", 0.0)
    return
  of "HardSwish": return newSimple(okHardSwish)
  of "Gelu":
    result = newSimple(okGelu)
    result.mode = strAttr(node, "approximate", "none")
    return
  of "Clip":
    result = newSimple(okClip)
    if imp.opset < 11 and (hasAttr(node, "min") or hasAttr(node, "max")):
      var x = if edges.len >= 1: edges[0] else: absentEdge()
      var inset: seq[Edge] = @[x]
      let hasMin = hasAttr(node, "min")
      let hasMax = hasAttr(node, "max")
      if hasMin:
        inset.add imp.synthConst(node, f32Scalar(floatAttr(node, "min", 0.0)), "min")
      elif hasMax:
        inset.add absentEdge()
      if hasMax:
        inset.add imp.synthConst(node, f32Scalar(floatAttr(node, "max", 0.0)), "max")
      edges = inset
    return

  # --- comparisons and logic ----------------------------------------------
  of "Equal": return newSimple(okEqual)
  of "Greater": return newSimple(okGreater)
  of "GreaterOrEqual": return newSimple(okGreaterOrEqual)
  of "Less": return newSimple(okLess)
  of "LessOrEqual": return newSimple(okLessOrEqual)
  of "And": return newSimple(okAnd)
  of "Or": return newSimple(okOr)
  of "Xor": return newSimple(okXor)
  of "Not": return newSimple(okNot)
  of "IsNaN": return newSimple(okIsNaN)
  of "Where": return newSimple(okWhere)

  # --- softmax -------------------------------------------------------------
  of "Softmax", "LogSoftmax":
    result = newSimple(if opType == "Softmax": okSoftmax else: okLogSoftmax)
    result.legacySoftmax = imp.opset < 13
    result.axis = int(intAttr(node, "axis", if imp.opset < 13: 1 else: -1))
    result.hasAxis = true
    return

  # --- linear algebra ------------------------------------------------------
  of "MatMul": return newSimple(okMatMul)
  of "Gemm":
    result = newSimple(okGemm)
    result.alpha = floatAttr(node, "alpha", 1.0)
    result.beta = floatAttr(node, "beta", 1.0)
    result.transA = intAttr(node, "transA", 0) != 0
    result.transB = intAttr(node, "transB", 0) != 0
    return
  of "Conv":
    result = newSimple(okConv)
    result.group = int(intAttr(node, "group", 1))
    result.strides = toInts(intsAttr(node, "strides"))
    result.dilations = toInts(intsAttr(node, "dilations"))
    result.kernelShape = toInts(intsAttr(node, "kernel_shape"))
    result.pads = toInts(intsAttr(node, "pads"))
    result.autoPad = strAttr(node, "auto_pad", "NOTSET")
    return
  of "ConvTranspose":
    result = newSimple(okConvTranspose)
    result.group = int(intAttr(node, "group", 1))
    result.strides = toInts(intsAttr(node, "strides"))
    result.dilations = toInts(intsAttr(node, "dilations"))
    result.kernelShape = toInts(intsAttr(node, "kernel_shape"))
    result.pads = toInts(intsAttr(node, "pads"))
    result.outputPadding = toInts(intsAttr(node, "output_padding"))
    result.outputShape = toInts(intsAttr(node, "output_shape"))
    result.autoPad = strAttr(node, "auto_pad", "NOTSET")
    return

  # --- pooling -------------------------------------------------------------
  of "MaxPool", "AveragePool":
    result = newSimple(if opType == "MaxPool": okMaxPool else: okAveragePool)
    result.kernelShape = toInts(intsAttr(node, "kernel_shape"))
    result.strides = toInts(intsAttr(node, "strides"))
    result.dilations = toInts(intsAttr(node, "dilations"))
    result.pads = toInts(intsAttr(node, "pads"))
    result.autoPad = strAttr(node, "auto_pad", "NOTSET")
    result.ceilMode = intAttr(node, "ceil_mode", 0) != 0
    if opType == "AveragePool":
      result.countIncludePad = intAttr(node, "count_include_pad", 0) != 0
    return
  of "GlobalAveragePool": return newSimple(okGlobalAveragePool)
  of "GlobalMaxPool": return newSimple(okGlobalMaxPool)

  # --- normalization -------------------------------------------------------
  of "BatchNormalization":
    result = newSimple(okBatchNorm)
    result.epsilon = floatAttr(node, "epsilon", 1e-5'f32)
    return
  of "LayerNormalization":
    result = newSimple(okLayerNorm)
    result.axis = int(intAttr(node, "axis", -1))
    result.hasAxis = true
    result.epsilon = floatAttr(node, "epsilon", 1e-5'f32)
    return

  # --- shape / array -------------------------------------------------------
  of "Reshape":
    result = newSimple(okReshape)
    result.allowzero = intAttr(node, "allowzero", 0) != 0
    return
  of "Flatten":
    result = newSimple(okFlatten)
    result.axis = int(intAttr(node, "axis", 1))
    result.hasAxis = true
    return
  of "Squeeze":
    result = newSimple(okSqueeze)
    if not hasAttr(node, "axes") and edges.len < 2 and imp.opset >= 13:
      # axes input absent is fine: squeeze every unit dimension
      discard
    if imp.opset < 13 and hasAttr(node, "axes"):
      let axesE = imp.synthConst(node, i64Vec(intsAttr(node, "axes")), "axes")
      if edges.len >= 2: edges[1] = axesE else: edges.add axesE
    return
  of "Unsqueeze":
    result = newSimple(okUnsqueeze)
    if hasAttr(node, "axes") and edges.len < 2:
      let axesE = imp.synthConst(node, i64Vec(intsAttr(node, "axes")), "axes")
      if edges.len >= 2: edges[1] = axesE else: edges.add axesE
    return
  of "Transpose":
    result = newSimple(okTranspose)
    if hasAttr(node, "perm"):
      result.axes = toInts(intsAttr(node, "perm"))
      result.hasAxes = true
    return
  of "Concat":
    result = newSimple(okConcat)
    result.axis = int(intAttr(node, "axis", 0))
    result.hasAxis = true
    return
  of "Split":
    result = newSimple(okSplit)
    result.axis = int(intAttr(node, "axis", 0))
    result.hasAxis = true
    if hasAttr(node, "split") and edges.len < 2:
      let spE = imp.synthConst(node, i64Vec(intsAttr(node, "split")), "split")
      if edges.len >= 2: edges[1] = spE else: edges.add spE
    return
  of "Slice":
    result = newSimple(okSlice)
    if imp.opset < 10:
      var ne: seq[Edge] = @[]
      if edges.len >= 1: ne.add edges[0] else: ne.add absentEdge()
      ne.add imp.synthConst(node, i64Vec(intsAttr(node, "starts")), "starts")
      ne.add imp.synthConst(node, i64Vec(intsAttr(node, "ends")), "ends")
      if hasAttr(node, "axes"):
        ne.add imp.synthConst(node, i64Vec(intsAttr(node, "axes")), "axes")
      edges = ne
    return
  of "Gather":
    result = newSimple(okGather)
    let axis = int(intAttr(node, "axis", 0))
    result.axis = axis
    result.hasAxis = true
    result.gatherAxis = axis
    return
  of "GatherElements":
    result = newSimple(okGatherElements)
    result.axis = int(intAttr(node, "axis", 0))
    result.hasAxis = true
    return
  of "Pad":
    result = newSimple(okPad)
    result.mode = strAttr(node, "mode", "constant")
    result.pads = toInts(intsAttr(node, "pads"))
    if imp.opset < 11:
      var ne: seq[Edge] = @[]
      if edges.len >= 1: ne.add edges[0] else: ne.add absentEdge()
      ne.add imp.synthConst(node, i64Vec(intsAttr(node, "pads")), "pads")
      if hasAttr(node, "value"):
        ne.add imp.synthConst(node, f32Scalar(floatAttr(node, "value", 0.0)), "value")
      edges = ne
    return
  of "Tile": return newSimple(okTile)
  of "Expand": return newSimple(okExpand)
  of "Shape":
    result = newSimple(okShape)
    if hasAttr(node, "start"):
      result.hasShapeStart = true
      result.shapeStart = int(intAttr(node, "start", 0))
    if hasAttr(node, "end"):
      result.hasShapeEnd = true
      result.shapeEnd = int(intAttr(node, "end", 0))
    return
  of "ConstantOfShape":
    result = newSimple(okConstantOfShape)
    if hasAttr(node, "value"):
      result.value = tensorAttr(node, "value")
    return
  of "Range": return newSimple(okRange)
  of "Cast":
    result = newSimple(okCast)
    result.toDType = onnxDType(int32(intAttr(node, "to", 1)))
    return
  of "Identity": return newSimple(okIdentity)
  of "Dropout": return newSimple(okDropout)

  # --- resize --------------------------------------------------------------
  of "Resize":
    result = newSimple(okResize)
    result.mode = strAttr(node, "mode", "nearest")
    result.coordMode = strAttr(node, "coordinate_transformation_mode",
                               if imp.opset <= 10: "asymmetric" else: "half_pixel")
    result.nearestMode = strAttr(node, "nearest_mode", "round_prefer_floor")
    result.excludeOutside = intAttr(node, "exclude_outside", 0) != 0
    result.antialias = intAttr(node, "antialias", 0) != 0
    if hasAttr(node, "axes"):
      result.axes = toInts(intsAttr(node, "axes"))
      result.hasAxes = true
    return
  of "Upsample":
    result = newSimple(okResize)
    result.mode = strAttr(node, "mode", "nearest")
    result.coordMode = "asymmetric"
    result.nearestMode = "floor"
    if hasAttr(node, "scales") and edges.len < 2:
      let scE = imp.synthConst(node, f32Vec(floatsAttr(node, "scales")), "scales")
      edges.add scE
    return

  # --- reductions ----------------------------------------------------------
  of "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd",
     "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare":
    let kind = case opType
      of "ReduceSum": okReduceSum
      of "ReduceMean": okReduceMean
      of "ReduceMax": okReduceMax
      of "ReduceMin": okReduceMin
      of "ReduceProd": okReduceProd
      of "ReduceL1": okReduceL1
      of "ReduceL2": okReduceL2
      of "ReduceLogSum": okReduceLogSum
      of "ReduceLogSumExp": okReduceLogSumExp
      else: okReduceSumSquare
    result = newSimple(kind)
    result.keepDims = intAttr(node, "keepdims", 1) != 0
    result.hasKeepDims = true
    result.noopWithEmptyAxes = intAttr(node, "noop_with_empty_axes", 0) != 0
    if hasAttr(node, "axes"):
      let axE = imp.synthConst(node, i64Vec(intsAttr(node, "axes")), "axes")
      if edges.len >= 2: edges[1] = axE else: edges.add axE
    return
  of "ArgMax", "ArgMin":
    result = newSimple(if opType == "ArgMax": okArgMax else: okArgMin)
    let axis = int(intAttr(node, "axis", 0))
    result.axis = axis
    result.hasAxis = true
    result.keepDims = intAttr(node, "keepdims", 1) != 0
    result.hasKeepDims = true
    result.selectLastIndex = intAttr(node, "select_last_index", 0) != 0
    return
  of "CumSum":
    result = newSimple(okCumSum)
    result.exclusive = intAttr(node, "exclusive", 0) != 0
    result.reverse = intAttr(node, "reverse", 0) != 0
    return
  of "TopK":
    result = newSimple(okTopK)
    let axis = int(intAttr(node, "axis", -1))
    result.axis = axis
    result.hasAxis = true
    result.largest = intAttr(node, "largest", 1) != 0
    result.sorted = intAttr(node, "sorted", 1) != 0
    if hasAttr(node, "k") and edges.len < 2:
      let kE = imp.synthConst(node, i64Vec1(intAttr(node, "k", 0)), "k")
      edges.add kE
    return
  of "QuantizeLinear":
    result = newSimple(okQuantizeLinear)
    result.axis = int(intAttr(node, "axis", 1))
    result.hasAxis = true
    return
  of "DequantizeLinear":
    result = newSimple(okDequantizeLinear)
    result.axis = int(intAttr(node, "axis", 1))
    result.hasAxis = true
    return
  of "InstanceNormalization":
    result = newSimple(okInstanceNorm)
    result.epsilon = floatAttr(node, "epsilon", 1e-5'f32)
    return
  of "ScatterND":
    result = newSimple(okScatterND)
    result.mode = strAttr(node, "reduction", "none")
    return
  of "ScatterElements":
    result = newSimple(okScatterElements)
    result.axis = int(intAttr(node, "axis", 0))
    result.hasAxis = true
    result.mode = strAttr(node, "reduction", "none")
    return
  of "STFT":
    result = newSimple(okSTFT)
    result.onesided = intAttr(node, "onesided", 1) != 0
    return
  of "LSTM":
    result = newSimple(okLSTM)
    result.mode = strAttr(node, "direction", "forward")
    check(intAttr(node, "input_forget", 0) == 0,
          "onnx: LSTM input_forget=1 is not supported")
    check(not hasAttr(node, "clip") or floatAttr(node, "clip", 0.0'f32) == 0.0'f32,
          "onnx: LSTM clip is not supported")
    return
  of "RandomNormalLike":
    result = newSimple(okRandomNormalLike)
    result.toDType = onnxDType(int32(intAttr(node, "dtype", 1)))
    result.alpha = floatAttr(node, "mean", 0.0'f32)
    result.beta = floatAttr(node, "scale", 1.0'f32)
    if hasAttr(node, "seed"): result.seed = int64(floatAttr(node, "seed", 0.0'f32))
    return
  of "RandomUniformLike":
    result = newSimple(okRandomUniformLike)
    result.toDType = onnxDType(int32(intAttr(node, "dtype", 1)))
    result.alpha = floatAttr(node, "low", 0.0'f32)
    result.beta = floatAttr(node, "high", 1.0'f32)
    if hasAttr(node, "seed"): result.seed = int64(floatAttr(node, "seed", 0.0'f32))
    return
  else:
    tractError("onnx: unsupported operator '" & opType & "' (node '" &
               node.name & "')")

# ---------------------------------------------------------------------------
# Graph import
# ---------------------------------------------------------------------------

proc mapOutputs(imp: Importer, node: OnnxNode, first: Edge) =
  for slot in 0 ..< node.outputs.len:
    let outName = node.outputs[slot]
    if outName.len == 0: continue
    imp.names[outName] = Edge(node: first.node, slot: slot)

proc importNodes(imp: var Importer, nodes: seq[OnnxNode]) =
  for node in nodes:
    if node.domain.len > 0 and node.domain != "ai.onnx":
      tractError("onnx: unsupported operator domain '" & node.domain &
                 "' (node '" & node.name & "')")
    if node.opType == "Constant":
      check(node.outputs.len >= 1 and node.outputs[0].len > 0,
            "onnx: Constant node has no output")
      let t = constantTensor(node)
      let e = imp.m.addConst(t, if node.name.len > 0: node.name else: node.outputs[0])
      imp.names[node.outputs[0]] = e
      if node.outputs.len > 1:
        for k in 1..<node.outputs.len:
          if node.outputs[k].len > 0: imp.names[node.outputs[k]] = e
      continue

    # Sequence values are lowered to plain tensor edges: SplitToSequence records
    # its source, SequenceAt becomes Gather along axis, and an append-only
    # SequenceInsert chain becomes Concat(axis=0) so ConcatFromSequence(axis=0)
    # over the accumulated 1D chunks is the accumulator itself.
    if node.opType == "SplitToSequence":
      let axis = int(intAttr(node, "axis", 0))
      imp.seqSplits[node.outputs[0]] = (src: node.inputs[0], axis: axis)
      continue
    if node.opType == "SequenceEmpty":
      let dt = onnxDType(int32(intAttr(node, "dtype", 1)))
      let e = imp.m.addConst(zeros(dt, [0]), node.name)
      imp.names[node.outputs[0]] = e
      continue
    if node.opType == "SequenceAt":
      var srcName = ""
      var axis = 0
      check(findSplitSource(imp, node.inputs[0], srcName, axis),
            "onnx: SequenceAt on unsupported sequence '" & node.inputs[0] & "'")
      let srcE = imp.resolveInput(srcName)
      let idxE = imp.resolveInput(node.inputs[1])
      let rOp = newOp(okReshape, node.name & "/idx1d")
      let shapeE = imp.m.addConst(i64Vec1(-1), node.name & "/idx_shape")
      let flatIdxE = imp.m.addNode(rOp, [idxE, shapeE], 1, node.name & "/idx1d")
      let gOp = newOp(okGather, node.name)
      gOp.axis = axis
      gOp.hasAxis = true
      gOp.gatherAxis = axis
      let e = imp.m.addNode(gOp, [srcE, flatIdxE], 1, node.name)
      imp.mapOutputs(node, e)
      continue
    if node.opType == "SequenceInsert":
      check(node.inputs.len == 2,
            "onnx: SequenceInsert with explicit position is not supported")
      let seqE = imp.resolveInput(node.inputs[0])
      let itemE = imp.resolveInput(node.inputs[1])
      let cOp = newOp(okConcat, node.name)
      cOp.axis = 0
      cOp.hasAxis = true
      let e = imp.m.addNode(cOp, [seqE, itemE], 1, node.name)
      imp.mapOutputs(node, e)
      continue
    if node.opType == "ConcatFromSequence":
      check(intAttr(node, "axis", 0) == 0,
            "onnx: ConcatFromSequence only supports axis=0")
      imp.names[node.outputs[0]] = imp.resolveInput(node.inputs[0])
      continue

    var edges = newSeq[Edge](node.inputs.len)
    for k, inName in node.inputs:
      edges[k] = imp.resolveInput(inName)
    let nOut = max(1, node.outputs.len)
    if node.opType == "If" or node.opType == "Loop":
      let nodeName = if node.name.len > 0: node.name else: node.opType
      var subModels: seq[Model]
      var outerNames: seq[string]
      if node.opType == "If":
        let thenG = graphAttr(node, "then_branch")
        let elseG = graphAttr(node, "else_branch")
        outerNames = outerRefsOf(thenG, imp)
        var seen = initHashSet[string]()
        for nm in outerNames: seen.incl(nm)
        for nm in outerRefsOf(elseG, imp):
          if nm notin seen:
            seen.incl(nm)
            outerNames.add nm
        subModels = @[importSubModel(thenG, imp, outerNames),
                     importSubModel(elseG, imp, outerNames)]
      else:
        let bodyG = graphAttr(node, "body")
        let nCarried = node.inputs.len - 2
        check(nCarried >= 0 and bodyG.inputs.len == 2 + nCarried,
              "onnx: Loop formal carried inputs mismatch")
        outerNames = outerRefsOf(bodyG, imp)
        subModels = @[importSubModel(bodyG, imp, outerNames)]
      for nm in outerNames: edges.add imp.resolveInput(nm)
      let op = newOp(if node.opType == "If": okIf else: okLoop, nodeName)
      let first = imp.m.addNode(op, edges, nOut, nodeName)
      imp.m.nodes[first.node].subModels = subModels
      imp.mapOutputs(node, first)
      continue

    let op = imp.buildOp(node, node.opType, edges, nOut)
    let first = imp.newNode(op, edges, nOut, node)
    imp.mapOutputs(node, first)

proc importSubModel(g: OnnxGraph, parent: Importer,
                    outerNames: seq[string]): Model =
  var subImp = Importer(m: newModel(), names: initTable[string, Edge](),
                        opset: parent.opset, parent: parent,
                        seqSplits: initTable[string, tuple[src: string, axis: int]]())
  for init in g.initializers:
    let e = subImp.m.addConst(init.tensor, init.name)
    subImp.names[init.name] = e
  let placeholder = Fact(dtype: dtF32, dims: @[])
  for vi in g.inputs:
    let e = subImp.m.addInput(vi.name, placeholder)
    subImp.names[vi.name] = e
  for name in outerNames:
    if subImp.names.hasKey(name): continue
    let e = subImp.m.addInput(name, placeholder)
    subImp.names[name] = e

  importNodes(subImp, g.nodes)

  let m = subImp.m
  for vi in g.outputs:
    check(subImp.names.hasKey(vi.name),
          "onnx: subgraph output '" & vi.name & "' is not produced")
    m.outputs.add subImp.names[vi.name]
    m.outputNames.add vi.name
  result = m

proc importOnnxModel(om: OnnxModel): Model =
  var imp = Importer(m: newModel(), names: initTable[string, Edge](),
                     opset: om.opsetVersion,
                     seqSplits: initTable[string, tuple[src: string, axis: int]]())
  let g = om.graph

  for init in g.initializers:
    let e = imp.m.addConst(init.tensor, init.name)
    imp.names[init.name] = e

  for vi in g.inputs:
    if imp.names.hasKey(vi.name):
      # Listed both as graph input and initializer (common in old exporters).
      continue
    check(vi.hasType, "onnx: graph input '" & vi.name & "' has no tensor type")
    check(vi.hasShape, "onnx: graph input '" & vi.name & "' has no shape")
    let f = factWithDims(vi.elemType, vi.dims)
    let e = imp.m.addInput(vi.name, f)
    imp.names[vi.name] = e

  importNodes(imp, g.nodes)

  for vi in g.outputs:
    check(imp.names.hasKey(vi.name),
          "onnx: graph output '" & vi.name & "' is not produced by any node")
    let e = imp.names[vi.name]
    imp.m.outputs.add e
    imp.m.outputNames.add vi.name

  result = imp.m

# ---------------------------------------------------------------------------
# InferenceModel API
# ---------------------------------------------------------------------------

proc wrap(om: OnnxModel): InferenceModel =
  let m = importOnnxModel(om)
  InferenceModel(model: m, onnx: om, analysed: false)

proc inputCount*(im: InferenceModel): int = im.model.inputNames.len
proc outputCount*(im: InferenceModel): int = im.model.outputNames.len

proc inputName*(im: InferenceModel, i: int): string =
  check(i >= 0 and i < im.model.inputNames.len, "input index " & $i & " out of range")
  im.model.inputNames[i]

proc outputName*(im: InferenceModel, i: int): string =
  check(i >= 0 and i < im.model.outputNames.len, "output index " & $i & " out of range")
  im.model.outputNames[i]

proc inputFact*(im: InferenceModel, i: int): Fact =
  im.model.inputFact(i)

proc inputFactByName*(im: InferenceModel, name: string): Fact =
  for i, n in im.model.inputNames:
    if n == name: return im.model.inputFact(i)
  tractError("no input named '" & name & "'")

proc setInputFact*(im: InferenceModel, i: int, f: Fact): void =
  im.model.setInputFact(i, f)
  im.analysed = false

proc setInputFact*(im: InferenceModel, name: string, f: Fact): void =
  for i, n in im.model.inputNames:
    if n == name:
      im.model.setInputFact(i, f)
      im.analysed = false
      return
  tractError("no input named '" & name & "'")

proc setInputFacts*(im: InferenceModel, facts: openArray[Fact]): void =
  check(facts.len == im.model.inputNames.len,
        "expected " & $im.model.inputNames.len & " input facts, got " & $facts.len)
  for i, f in facts:
    im.model.setInputFact(i, f)
  im.analysed = false

proc analyse*(im: InferenceModel, checkRanks = true): void =
  ## Run shape / dtype inference and verify the declared graph outputs.
  ## `checkRanks = false` allows dynamic-shape graphs where symbolic dimension
  ## approximations prevent static unit-axis elimination (e.g. rank-changing
  ## Squeeze driven by shape guards) to skip the static output rank assertion;
  ## runtime evaluation still computes concrete output shapes dynamically.
  im.model.inferModelFacts()
  let g = im.onnx.graph
  check(g.outputs.len == im.model.outputs.len, "output count mismatch")
  for k, vi in g.outputs:
    let f = im.model.outputFact(k)
    if vi.hasType:
      check(f.dtype == vi.elemType, "output '" & vi.name & "' dtype mismatch: declared " &
            $vi.elemType & ", inferred " & $f.dtype)
    if vi.hasShape and checkRanks:
      # Ranks are structural for concrete inputs; concrete dims are trusted from
      # inference because callers may override input facts (e.g. dynamic batch).
      check(f.dims.len == vi.dims.len, "output '" & vi.name & "' rank mismatch: declared " &
            $vi.dims.len & ", inferred " & $f.dims.len)
  im.analysed = true

proc intoModel*(im: InferenceModel): Model =
  if not im.analysed:
    im.analyse()
  im.model

proc intoRunnable*(im: InferenceModel): Runnable =
  intoRunnable(im.intoModel())

proc outputFact*(im: InferenceModel, i: int): Fact =
  if not im.analysed:
    im.analyse()
  im.model.outputFact(i)

# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

proc onnx*(): OnnxLoader =
  OnnxLoader(baseDir: "")

proc load*(loader: OnnxLoader, path: string): InferenceModel =
  let om = loadOnnxModel(path)
  wrap(om)

proc load*(path: string): InferenceModel =
  load(onnx(), path)

proc parseOnnxBuffer*(data: string, name = ""): InferenceModel =
  ## Parse a serialized ONNX model held in memory. `name` is an optional
  ## file name used to resolve external tensor data.
  var baseDir = ""
  if name.len > 0:
    baseDir = parentDir(name)
    if baseDir.len == 0: baseDir = "."
  wrap(parseOnnxModel(data, baseDir))

proc loadOnnx*(path: string): InferenceModel = load(path)

proc loadOnnxBuffer*(data: string, name = ""): InferenceModel =
  parseOnnxBuffer(data, name)
