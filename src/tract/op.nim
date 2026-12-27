## Operator descriptors for the typed graph. Each node of a `Model` holds an
## `Op` plus edges; `inferOp` computes output facts and `evalOp` computes
## output tensors on the CPU runtime.
import dtype, tensor

type
  OpKind* = enum
    okConst, okSource

    # element-wise binary
    okAdd, okSub, okMul, okDiv, okPow, okMax, okMin, okMod, okPRelu
    # variadic element-wise
    okSum, okMean
    # element-wise unary
    okNeg, okAbs, okReciprocal, okSqrt, okExp, okLog, okCeil, okFloor, okRound, okSign
    okSin, okCos, okTan, okAsin, okAcos, okAtan, okSinh, okCosh, okSigmoid, okTanh
    okRelu, okLeakyRelu, okElu, okSelu, okHardSigmoid, okHardSwish, okSoftplus
    okSoftsign, okGelu, okMish, okSilu, okErf, okClip
    # comparisons and logic
    okEqual, okGreater, okGreaterOrEqual, okLess, okLessOrEqual
    okAnd, okOr, okXor, okNot, okIsNaN, okWhere
    # normalized exponentials
    okSoftmax, okLogSoftmax
    # linear algebra
    okMatMul, okGemm, okConv, okConvTranspose
    # pooling
    okMaxPool, okAveragePool, okGlobalAveragePool, okGlobalMaxPool
    # normalization
    okBatchNorm, okLayerNorm, okInstanceNorm
    # shape and array manipulation
    okReshape, okFlatten, okSqueeze, okUnsqueeze, okTranspose, okConcat, okSplit
    okSlice, okGather, okGatherElements, okPad, okTile, okExpand, okShape, okConstantOfShape, okRange
    okCast, okIdentity, okDropout, okResize
    # reductions and indexing
    okReduceSum, okReduceMean, okReduceMax, okReduceMin, okReduceProd
    okReduceL1, okReduceL2, okReduceLogSum, okReduceLogSumExp, okReduceSumSquare
    okArgMax, okArgMin, okCumSum, okTopK
    # indexing
    okScatterND, okScatterElements
    # quantization
    okQuantizeLinear, okDequantizeLinear
    # signal processing
    okSTFT
    # recurrent and random ops
    okLSTM, okRandomNormalLike, okRandomUniformLike
    # control flow (evaluated by Model's runner with nested subgraph models)
    okIf, okLoop

  Op* = ref object
    kind*: OpKind
    name*: string
    ## Constant payload (okConst) or fill value tensor (okConstantOfShape).
    value*: Tensor
    axis*: int
    hasAxis*: bool
    axes*: seq[int]            ## permutation (Transpose), resize axes, ...
    hasAxes*: bool
    keepDims*: bool
    hasKeepDims*: bool
    noopWithEmptyAxes*: bool
    alpha*, beta*, gamma*: float32
    epsilon*: float32
    transA*, transB*: bool
    toDType*: DType
    mode*: string              ## gelu approximate / pad mode / resize mode
    autoPad*: string           ## NOTSET, SAME_UPPER, SAME_LOWER, VALID
    group*: int
    strides*, dilations*, kernelShape*, pads*, outputPadding*, outputShape*: seq[int]
    ceilMode*, countIncludePad*: bool
    coordMode*, nearestMode*: string
    excludeOutside*, antialias*: bool
    gatherAxis*: int
    largest*, sorted*: bool
    legacySoftmax*: bool
    fmod*: bool
    onesided*: bool
    selectLastIndex*: bool
    exclusive*, reverse*: bool
    allowzero*: bool
    hasShapeStart*, hasShapeEnd*: bool
    shapeStart*, shapeEnd*: int
    ## Activation fused into a Conv or Gemm epilogue by the optimizer:
    ## 0 = none, 1 = Relu (Conv), 2 = Clip to [fusedActMin, fusedActMax] (Conv),
    ## 3 = exact (erf) GELU (Gemm).
    fusedAct*: uint8
    fusedActMin*, fusedActMax*: float32
    ## When true, a Conv adds an extra residual-skip input after its bias
    ## input, and a LayerNormalization normalizes `x + inputs[3]` (4th input
    ## appended after scale/bias), before any normalization/activation.
    fusedAdd*: bool
    seed*: int64

proc newOp*(kind: OpKind, name = ""): Op =
  result = Op(kind: kind, name: name, group: 1, largest: true, sorted: true)
  if kind in {okMatMul, okGemm}: result.alpha = 1.0'f32
  if kind == okSTFT: result.onesided = true

proc constOp*(t: Tensor, name = ""): Op =
  result = newOp(okConst, name)
  result.value = t

proc cloneOp*(op: Op): Op =
  ## Shallow structural copy of an operator descriptor.
  result = Op()
  result[] = op[]

proc opName*(op: Op): string =
  ## Human-readable operator name, matching the ONNX op type where applicable.
  case op.kind
  of okConst: "Const"
  of okSource: "Source"
  of okAdd: "Add"
  of okSub: "Sub"
  of okMul: "Mul"
  of okDiv: "Div"
  of okPow: "Pow"
  of okMax: "Max"
  of okMin: "Min"
  of okMod: "Mod"
  of okPRelu: "PRelu"
  of okSum: "Sum"
  of okMean: "Mean"
  of okNeg: "Neg"
  of okAbs: "Abs"
  of okReciprocal: "Reciprocal"
  of okSqrt: "Sqrt"
  of okExp: "Exp"
  of okLog: "Log"
  of okCeil: "Ceil"
  of okFloor: "Floor"
  of okRound: "Round"
  of okSign: "Sign"
  of okSin: "Sin"
  of okCos: "Cos"
  of okTan: "Tan"
  of okAsin: "Asin"
  of okAcos: "Acos"
  of okAtan: "Atan"
  of okSinh: "Sinh"
  of okCosh: "Cosh"
  of okSigmoid: "Sigmoid"
  of okTanh: "Tanh"
  of okRelu: "Relu"
  of okLeakyRelu: "LeakyRelu"
  of okElu: "Elu"
  of okSelu: "Selu"
  of okHardSigmoid: "HardSigmoid"
  of okHardSwish: "HardSwish"
  of okSoftplus: "Softplus"
  of okSoftsign: "Softsign"
  of okGelu: "Gelu"
  of okMish: "Mish"
  of okSilu: "Silu"
  of okErf: "Erf"
  of okClip: "Clip"
  of okEqual: "Equal"
  of okGreater: "Greater"
  of okGreaterOrEqual: "GreaterOrEqual"
  of okLess: "Less"
  of okLessOrEqual: "LessOrEqual"
  of okAnd: "And"
  of okOr: "Or"
  of okXor: "Xor"
  of okNot: "Not"
  of okIsNaN: "IsNaN"
  of okWhere: "Where"
  of okSoftmax: "Softmax"
  of okLogSoftmax: "LogSoftmax"
  of okMatMul: "MatMul"
  of okGemm: "Gemm"
  of okConv: "Conv"
  of okConvTranspose: "ConvTranspose"
  of okMaxPool: "MaxPool"
  of okAveragePool: "AveragePool"
  of okGlobalAveragePool: "GlobalAveragePool"
  of okGlobalMaxPool: "GlobalMaxPool"
  of okBatchNorm: "BatchNormalization"
  of okLayerNorm: "LayerNormalization"
  of okReshape: "Reshape"
  of okFlatten: "Flatten"
  of okSqueeze: "Squeeze"
  of okUnsqueeze: "Unsqueeze"
  of okTranspose: "Transpose"
  of okConcat: "Concat"
  of okSplit: "Split"
  of okSlice: "Slice"
  of okGather: "Gather"
  of okGatherElements: "GatherElements"
  of okPad: "Pad"
  of okTile: "Tile"
  of okExpand: "Expand"
  of okShape: "Shape"
  of okConstantOfShape: "ConstantOfShape"
  of okRange: "Range"
  of okCast: "Cast"
  of okIdentity: "Identity"
  of okDropout: "Dropout"
  of okResize: "Resize"
  of okReduceSum: "ReduceSum"
  of okReduceMean: "ReduceMean"
  of okReduceMax: "ReduceMax"
  of okReduceMin: "ReduceMin"
  of okReduceProd: "ReduceProd"
  of okReduceL1: "ReduceL1"
  of okReduceL2: "ReduceL2"
  of okReduceLogSum: "ReduceLogSum"
  of okReduceLogSumExp: "ReduceLogSumExp"
  of okReduceSumSquare: "ReduceSumSquare"
  of okArgMax: "ArgMax"
  of okArgMin: "ArgMin"
  of okCumSum: "CumSum"
  of okTopK: "TopK"
  of okQuantizeLinear: "QuantizeLinear"
  of okDequantizeLinear: "DequantizeLinear"
  of okInstanceNorm: "InstanceNormalization"
  of okScatterND: "ScatterND"
  of okScatterElements: "ScatterElements"
  of okSTFT: "STFT"
  of okLSTM: "LSTM"
  of okRandomNormalLike: "RandomNormalLike"
  of okRandomUniformLike: "RandomUniformLike"
  of okIf: "If"
  of okLoop: "Loop"

proc isPure*(op: Op): bool =
  ## True if evaluation is deterministic and side-effect free (foldable).
  op.kind notin {okSource, okDropout, okRandomNormalLike, okRandomUniformLike,
                 okIf, okLoop}

proc isElementwiseUnary*(k: OpKind): bool =
  k in {okNeg, okAbs, okReciprocal, okSqrt, okExp, okLog, okCeil, okFloor, okRound,
        okSign, okSin, okCos, okTan, okAsin, okAcos, okAtan, okSinh, okCosh,
        okSigmoid, okTanh,
        okRelu, okLeakyRelu, okElu, okSelu, okHardSigmoid, okHardSwish, okSoftplus,
        okSoftsign, okGelu, okMish, okSilu, okErf, okNot}

proc isElementwiseBinary*(k: OpKind): bool =
  k in {okAdd, okSub, okMul, okDiv, okPow, okMax, okMin, okMod, okPRelu,
        okEqual, okGreater, okGreaterOrEqual, okLess, okLessOrEqual,
        okAnd, okOr, okXor}
