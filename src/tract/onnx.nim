## ONNX importer: turns a parsed `OnnxModel` into the typed `Model` graph and
## exposes an `InferenceModel` with a tract-like API (`set_input_fact`,
## `analyse`, `into_model`).
import std/[tables, strutils]
import errors, tensor, fact, op, model, onnx_proto, runtime

type
  Importer = object
    m: Model
    names: Table[string, Edge]
    opset: int64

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
  else:
    tractError("onnx: unsupported operator '" & opType & "' (node '" &
               node.name & "')")

# ---------------------------------------------------------------------------
# Graph import
# ---------------------------------------------------------------------------

proc importOnnxModel(om: OnnxModel): Model =
  var imp = Importer(m: newModel(), names: initTable[string, Edge](),
                     opset: om.opsetVersion)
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

  for node in g.nodes:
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

    var edges = newSeq[Edge](node.inputs.len)
    for k, inName in node.inputs:
      edges[k] = imp.resolveInput(inName)
    let nOut = max(1, node.outputs.len)
    let op = imp.buildOp(node, node.opType, edges, nOut)
    let first = imp.newNode(op, edges, nOut, node)
    for slot in 0..<node.outputs.len:
      let outName = node.outputs[slot]
      if outName.len == 0: continue
      imp.names[outName] = Edge(node: first.node, slot: slot)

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

proc analyse*(im: InferenceModel): void =
  ## Run shape / dtype inference and verify the declared graph outputs.
  im.model.inferModelFacts()
  let g = im.onnx.graph
  check(g.outputs.len == im.model.outputs.len, "output count mismatch")
  for k, vi in g.outputs:
    let f = im.model.outputFact(k)
    if vi.hasType:
      check(f.dtype == vi.elemType, "output '" & vi.name & "' dtype mismatch: declared " &
            $vi.elemType & ", inferred " & $f.dtype)
    if vi.hasShape:
      # Ranks are structural; concrete dims are trusted from inference because
      # callers are allowed to override input facts (e.g. dynamic batch size).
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
  let idx = name.rfind('/')
  if idx > 0: baseDir = name[0 ..< idx]
  wrap(parseOnnxModel(data, baseDir))

proc loadOnnx*(path: string): InferenceModel = load(path)

proc loadOnnxBuffer*(data: string, name = ""): InferenceModel =
  parseOnnxBuffer(data, name)
