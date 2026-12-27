## Runtime operator dispatch: evaluates one `Op` on concrete input tensors.
import errors, dtype, tensor, op
import eval_math, eval_conv, eval_array, eval_reduce, eval_rnn, eval_dsp

proc evalOp*(op: Op, inputs: openArray[Tensor], nOutputs: int,
             dst: Tensor = nil): seq[Tensor] =
  ## Evaluate `op` given its already evaluated inputs. Missing optional inputs
  ## are represented by `nil` entries. Returns one tensor per declared output.
  ## `dst`, when supplied, is candidate storage for a single-output kernel;
  ## kernels reuse it only when dtype, shape and capacity match and always
  ## return their actual output tensor(s).
  case op.kind
  of okConst:
    result = @[op.value]
  of okSource:
    tractError("Source op cannot be evaluated directly")
  of okAdd, okSub, okMul, okDiv, okPow, okMax, okMin, okMod, okPRelu,
     okEqual, okGreater, okGreaterOrEqual, okLess, okLessOrEqual,
     okAnd, okOr, okXor:
    result = @[evalBinary(op, inputs, dst)]
  of okSum, okMean:
    result = @[evalVariadic(op, inputs)]
  of okWhere:
    result = @[evalWhere(op, inputs)]
  of okNeg, okAbs, okReciprocal, okSqrt, okExp, okLog, okCeil, okFloor, okRound, okSign,
     okSin, okCos, okTan, okAsin, okAcos, okAtan, okSinh, okCosh, okSigmoid, okTanh,
     okRelu, okLeakyRelu, okElu, okSelu, okHardSigmoid, okHardSwish, okSoftplus,
     okSoftsign, okGelu, okMish, okSilu, okErf, okNot:
    result = @[evalUnary(op, inputs, dst)]
  of okClip:
    result = @[evalClip(op, inputs, dst)]
  of okIsNaN:
    result = @[evalIsNaN(op, inputs)]
  of okSoftmax, okLogSoftmax:
    result = @[evalSoftmax(op, inputs, dst)]
  of okMatMul:
    result = @[evalMatMul(op, inputs, dst)]
  of okGemm:
    result = @[evalGemm(op, inputs, dst)]
  of okConv:
    result = @[evalConv(op, inputs, dst)]
  of okConvTranspose:
    result = @[evalConvTranspose(op, inputs)]
  of okMaxPool:
    result = evalMaxPool(op, inputs, nOutputs)
  of okAveragePool:
    result = @[evalAveragePool(op, inputs, dst)]
  of okGlobalAveragePool, okGlobalMaxPool:
    result = @[evalGlobalPool(op, inputs, dst)]
  of okBatchNorm:
    result = @[evalBatchNorm(op, inputs, dst)]
  of okLayerNorm:
    result = @[evalLayerNorm(op, inputs, dst)]
  of okInstanceNorm:
    result = @[evalInstanceNorm(op, inputs)]
  of okScatterND:
    result = @[evalScatterND(op, inputs)]
  of okScatterElements:
    result = @[evalScatterElements(op, inputs)]
  of okSTFT:
    result = @[evalSTFT(op, inputs)]
  of okLSTM:
    result = evalLSTM(op, inputs, nOutputs)
  of okRandomNormalLike:
    result = @[evalRandomNormalLike(op, inputs)]
  of okRandomUniformLike:
    result = @[evalRandomUniformLike(op, inputs)]
  of okIf, okLoop:
    tractError(opName(op) & ": control flow nodes are evaluated by runModel")
  of okReshape:
    result = @[evalReshape(op, inputs)]
  of okFlatten:
    result = @[evalFlatten(op, inputs)]
  of okSqueeze:
    result = @[evalSqueeze(op, inputs)]
  of okUnsqueeze:
    result = @[evalUnsqueeze(op, inputs)]
  of okTranspose:
    result = @[evalTranspose(op, inputs)]
  of okConcat:
    result = @[evalConcat(op, inputs)]
  of okSplit:
    result = evalSplit(op, inputs, nOutputs)
  of okSlice:
    result = @[evalSlice(op, inputs)]
  of okGather:
    result = @[evalGather(op, inputs)]
  of okGatherElements:
    result = @[evalGatherElements(op, inputs)]
  of okPad:
    result = @[evalPad(op, inputs)]
  of okTile:
    result = @[evalTile(op, inputs)]
  of okExpand:
    result = @[evalExpand(op, inputs)]
  of okShape:
    result = @[evalShape(op, inputs)]
  of okConstantOfShape:
    result = @[evalConstantOfShape(op, inputs)]
  of okRange:
    result = @[evalRange(op, inputs)]
  of okCast:
    result = @[evalCast(op, inputs)]
  of okIdentity:
    result = @[inputs[0]]
  of okDropout:
    result = @[inputs[0]]
    if nOutputs >= 2:
      var mask = newTensorUninit(dtBool, inputs[0].shape)
      if mask.data.len > 0:
        let p = cast[ptr UncheckedArray[byte]](addr mask.data[0])
        for i in 0..<mask.data.len: p[i] = 1
      result.add mask
  of okResize:
    result = @[evalResize(op, inputs)]
  of okReduceSum, okReduceMean, okReduceMax, okReduceMin, okReduceProd,
     okReduceL1, okReduceL2, okReduceLogSum, okReduceLogSumExp, okReduceSumSquare:
    result = @[evalReduce(op, inputs)]
  of okArgMax, okArgMin:
    result = @[evalArgMinMax(op, inputs)]
  of okCumSum:
    result = @[evalCumSum(op, inputs)]
  of okTopK:
    result = evalTopK(op, inputs, nOutputs)
  of okQuantizeLinear:
    result = @[evalQuantizeLinear(op, inputs)]
  of okDequantizeLinear:
    result = @[evalDequantizeLinear(op, inputs)]
  if result.len != nOutputs:
    tractError(opName(op) & ": expected " & $nOutputs & " output(s), produced " & $result.len)
