#!/usr/bin/env python3
"""Generate small ONNX fixture models and golden outputs for the Nim tests.

Requires: numpy, onnx, onnxruntime (run inside a venv or with `pip install`).
Outputs are written to tests/data/fixtures/*.onnx and tests/data/golden/*.npy.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
FIX = ROOT / "tests" / "data" / "fixtures"
GOLD = ROOT / "tests" / "data" / "golden"
FIX.mkdir(parents=True, exist_ok=True)
GOLD.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(20240607)


def f32(arr):
    return np.asarray(arr, dtype=np.float32)


def i64(arr):
    return np.asarray(arr, dtype=np.int64)


def T(name, arr):
    return numpy_helper.from_array(arr, name=name)


def enum_of(dt):
    dt = np.dtype(dt)
    for code in (TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16,
                 TensorProto.UINT8, TensorProto.INT8, TensorProto.INT32,
                 TensorProto.INT64, TensorProto.BOOL, TensorProto.UINT32,
                 TensorProto.UINT64, TensorProto.INT16, TensorProto.UINT16):
        if helper.tensor_dtype_to_np_dtype(code) == dt:
            return code
    raise ValueError(f"unsupported dtype {dt}")


def finish(name, inputs, nodes, outputs, inits=(), opset=13):
    """Build, save, run through ORT, and save golden outputs.

    inputs: list of (name, np.ndarray)
    outputs: list of (name, np.dtype-compatible)
    """
    in_vis = [helper.make_tensor_value_info(n, enum_of(a.dtype), list(a.shape))
              for n, a in inputs]
    placeholder_shape = [None]
    out_vis = [helper.make_tensor_value_info(n, enum_of(dt), placeholder_shape)
               for n, dt in outputs]
    graph = helper.make_graph(nodes, name, in_vis, out_vis, initializer=list(inits))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 8
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as exc:  # pragma: no cover - shape inference is best effort
        print(f"  shape inference failed for {name}: {exc}")
    out_names = [n for n, _ in outputs]
    feed = {n: a for n, a in inputs}
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=sess_opts,
                                providers=["CPUExecutionProvider"])
    results = sess.run(out_names, feed)
    # Replace placeholder output shapes with the real shapes observed at runtime.
    del model.graph.output[:]
    for out_name, res in zip(out_names, results):
        model.graph.output.append(
            helper.make_tensor_value_info(out_name, enum_of(res.dtype), list(res.shape)))
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as exc:  # pragma: no cover
        print(f"  shape inference failed for {name}: {exc}")
    onnx.checker.check_model(model)
    path = FIX / f"{name}.onnx"
    onnx.save(model, path)
    for k, (in_name, arr) in enumerate(inputs):
        np.save(GOLD / f"{name}.in{k}.npy", arr)
    for k, (out_name, res) in enumerate(zip(out_names, results)):
        np.save(GOLD / f"{name}.out{k}.npy", res)
    print(f"{name}: {len(nodes)} nodes, {len(inputs)} input(s), {len(outputs)} output(s)")


# ---------------------------------------------------------------------------
# Binary element-wise
# ---------------------------------------------------------------------------

a = f32(rng.uniform(-2.0, 2.0, (2, 3, 4)))
b = f32(rng.uniform(0.5, 2.0, (3, 4)))
slope = f32(rng.uniform(0.05, 0.3, (3, 4)))
nodes = [
    helper.make_node("Add", ["a", "b"], ["add"]),
    helper.make_node("Sub", ["a", "b"], ["sub"]),
    helper.make_node("Mul", ["a", "b"], ["mul"]),
    helper.make_node("Div", ["a", "b"], ["div"]),
    helper.make_node("Max", ["a", "b"], ["max"]),
    helper.make_node("Min", ["a", "b"], ["min"]),
    helper.make_node("Sum", ["a", "b"], ["sum"]),
    helper.make_node("Mean", ["a", "b"], ["mean"]),
    helper.make_node("PRelu", ["a", "slope"], ["prelu"]),
    helper.make_node("Greater", ["a", "b"], ["greater"]),
    helper.make_node("Less", ["a", "b"], ["less"]),
    helper.make_node("GreaterOrEqual", ["a", "b"], ["ge"]),
    helper.make_node("LessOrEqual", ["a", "b"], ["le"]),
    helper.make_node("Equal", ["a", "b"], ["equal"]),
]
outputs = [("add", np.float32), ("sub", np.float32), ("mul", np.float32),
           ("div", np.float32), ("max", np.float32), ("min", np.float32),
           ("sum", np.float32), ("mean", np.float32), ("prelu", np.float32),
           ("greater", np.bool_), ("less", np.bool_), ("ge", np.bool_),
           ("le", np.bool_), ("equal", np.bool_)]
finish("binary", [("a", a), ("b", b)], nodes, outputs, [T("slope", slope)])

# Pow with positive operands
pa = f32(rng.uniform(0.2, 2.0, (2, 3, 4)))
pb = f32(rng.uniform(0.5, 2.5, (3, 4)))
finish("pow", [("a", pa), ("b", pb)],
       [helper.make_node("Pow", ["a", "b"], ["out"])],
       [("out", np.float32)])

# Integer arithmetic
ia = i64(rng.integers(1, 20, (2, 3)))
ib = i64(rng.integers(1, 7, (2, 3)))
nodes = [
    helper.make_node("Add", ["a", "b"], ["add"]),
    helper.make_node("Sub", ["a", "b"], ["sub"]),
    helper.make_node("Mul", ["a", "b"], ["mul"]),
    helper.make_node("Div", ["a", "b"], ["div"]),
    helper.make_node("Mod", ["a", "b"], ["mod"]),
    helper.make_node("Max", ["a", "b"], ["max"]),
    helper.make_node("Min", ["a", "b"], ["min"]),
    helper.make_node("Neg", ["a"], ["neg"]),
    helper.make_node("Abs", ["a"], ["abs"]),
    helper.make_node("Sign", ["a"], ["sign"]),
]
outputs = [(n, np.int64) for n in
           ["add", "sub", "mul", "div", "mod", "max", "min", "neg", "abs", "sign"]]
finish("int_arith", [("a", ia), ("b", ib)], nodes, outputs)

# ---------------------------------------------------------------------------
# Unary
# ---------------------------------------------------------------------------

ux = f32(rng.uniform(-1.5, 2.5, (2, 3, 4)))
uxs = f32(rng.uniform(-0.85, 0.85, (2, 3, 4)))
uxp = f32(rng.uniform(0.25, 2.5, (2, 3, 4)))
nodes = [
    helper.make_node("Neg", ["x"], ["neg"]),
    helper.make_node("Abs", ["x"], ["abs"]),
    helper.make_node("Ceil", ["x"], ["ceil"]),
    helper.make_node("Floor", ["x"], ["floor"]),
    helper.make_node("Round", ["x"], ["round"]),
    helper.make_node("Sign", ["x"], ["sign"]),
    helper.make_node("Sin", ["xs"], ["sin"]),
    helper.make_node("Cos", ["xs"], ["cos"]),
    helper.make_node("Tan", ["xs"], ["tan"]),
    helper.make_node("Asin", ["xs"], ["asin"]),
    helper.make_node("Acos", ["xs"], ["acos"]),
    helper.make_node("Atan", ["x"], ["atan"]),
    helper.make_node("Sinh", ["x"], ["sinh"]),
    helper.make_node("Cosh", ["x"], ["cosh"]),
    helper.make_node("Exp", ["x"], ["exp"]),
    helper.make_node("Sqrt", ["xp"], ["sqrt"]),
    helper.make_node("Log", ["xp"], ["log"]),
    helper.make_node("Reciprocal", ["xp"], ["reciprocal"]),
    helper.make_node("Relu", ["x"], ["relu"]),
    helper.make_node("LeakyRelu", ["x"], ["leakyrelu"], alpha=0.2),
    helper.make_node("Elu", ["x"], ["elu"], alpha=0.7),
    helper.make_node("Selu", ["x"], ["selu"]),
    helper.make_node("HardSigmoid", ["x"], ["hardsigmoid"], alpha=0.2, beta=0.5),
    helper.make_node("Softplus", ["x"], ["softplus"]),
    helper.make_node("Softsign", ["x"], ["softsign"]),
    helper.make_node("Sigmoid", ["x"], ["sigmoid"]),
    helper.make_node("Tanh", ["x"], ["tanh"]),
    helper.make_node("Erf", ["x"], ["erf"]),
    helper.make_node("Clip", ["xp", "clip_min", "clip_max"], ["clip"]),
]
unary_outputs = ["neg", "abs", "ceil", "floor", "round", "sign", "sin", "cos",
                 "tan", "asin", "acos", "atan", "sinh", "cosh", "exp", "sqrt",
                 "log", "reciprocal", "relu", "leakyrelu", "elu", "selu",
                 "hardsigmoid", "softplus", "softsign", "sigmoid", "tanh",
                 "erf", "clip"]
inits = [T("clip_min", np.array(0.1, dtype=np.float32)),
         T("clip_max", np.array(0.9, dtype=np.float32))]
finish("unary_basic", [("x", ux), ("xs", uxs), ("xp", uxp)], nodes,
       [(n, np.float32) for n in unary_outputs], inits)

ux2 = f32(rng.uniform(-2.0, 2.0, (2, 3, 4)))
finish("unary_gelu", [("x", ux2)],
       [helper.make_node("Gelu", ["x"], ["gelu"]),
        helper.make_node("Gelu", ["x"], ["gelu_tanh"], approximate="tanh")],
       [("gelu", np.float32), ("gelu_tanh", np.float32)], opset=20)
finish("unary_mish", [("x", ux2)],
       [helper.make_node("Mish", ["x"], ["mish"]),
        helper.make_node("HardSwish", ["x"], ["hardswish"])],
       [("mish", np.float32), ("hardswish", np.float32)], opset=22)
finish("unary_swish", [("x", ux2)],
       [helper.make_node("Swish", ["x"], ["swish"])],
       [("swish", np.float32)], opset=24)

# ---------------------------------------------------------------------------
# Logic / comparisons / where / cast
# ---------------------------------------------------------------------------

la = f32(rng.uniform(-1, 1, (2, 3)))
lb = f32(rng.uniform(-1, 1, (2, 3)))
lp = rng.integers(0, 2, (2, 3)).astype(bool)
lq = rng.integers(0, 2, (2, 3)).astype(bool)
lcond = rng.integers(0, 2, (2, 3)).astype(bool)
nodes = [
    helper.make_node("And", ["p", "q"], ["and_"]),
    helper.make_node("Or", ["p", "q"], ["or_"]),
    helper.make_node("Xor", ["p", "q"], ["xor_"]),
    helper.make_node("Not", ["p"], ["not_"]),
    helper.make_node("Where", ["cond", "a", "b"], ["where"]),
    helper.make_node("Cast", ["a"], ["cast_i32"], to=TensorProto.INT32),
    helper.make_node("Cast", ["cast_i32"], ["cast_f32"], to=TensorProto.FLOAT),
    helper.make_node("Cast", ["p"], ["cast_bool_f32"], to=TensorProto.FLOAT),
]
outputs = [("and_", np.bool_), ("or_", np.bool_), ("xor_", np.bool_),
           ("not_", np.bool_), ("where", np.float32), ("cast_i32", np.int32),
           ("cast_f32", np.float32), ("cast_bool_f32", np.float32)]
finish("logic", [("a", la), ("b", lb), ("p", lp), ("q", lq), ("cond", lcond)],
       nodes, outputs)

# ---------------------------------------------------------------------------
# MatMul / Gemm
# ---------------------------------------------------------------------------

mA = f32(rng.uniform(-1, 1, (2, 3, 4)))
mB = f32(rng.uniform(-1, 1, (4, 5)))
mv = f32(rng.uniform(-1, 1, (4,)))
mX = f32(rng.uniform(-1, 1, (3, 4)))
mW = f32(rng.uniform(-1, 1, (5, 4)))
mbias = f32(rng.uniform(-1, 1, (5,)))
nodes = [
    helper.make_node("MatMul", ["A", "B"], ["mm"]),
    helper.make_node("MatMul", ["A", "v"], ["mv"]),
    helper.make_node("MatMul", ["v", "B"], ["vB"]),
    helper.make_node("Gemm", ["X", "W", "bias"], ["gemm"], transB=1, alpha=0.5, beta=0.7),
]
outputs = [("mm", np.float32), ("mv", np.float32), ("vB", np.float32),
           ("gemm", np.float32)]
finish("matmul", [("A", mA), ("B", mB), ("v", mv), ("X", mX)], nodes, outputs,
       [T("W", mW), T("bias", mbias)])

# ---------------------------------------------------------------------------
# Conv / ConvTranspose / pooling / normalization
# ---------------------------------------------------------------------------

cx = f32(rng.uniform(-1, 1, (1, 3, 8, 8)))
cxg = f32(rng.uniform(-1, 1, (1, 4, 6, 6)))
cxdt = f32(rng.uniform(-1, 1, (1, 4, 6, 6)))
cxt = f32(rng.uniform(-1, 1, (1, 2, 3, 3)))
cw = f32(rng.normal(0, 0.3, (4, 3, 3, 3)))
cb = f32(rng.normal(0, 0.2, (4,)))
cwg = f32(rng.normal(0, 0.3, (4, 2, 3, 3)))
cwdt = f32(rng.normal(0, 0.3, (4, 1, 3, 3)))
cws = f32(rng.normal(0, 0.3, (2, 3, 5, 5)))
cwt = f32(rng.normal(0, 0.3, (2, 3, 3, 3)))
nodes = [
    helper.make_node("Conv", ["x", "w", "bias"], ["conv"], pads=[1, 1, 1, 1],
                     strides=[2, 2], dilations=[1, 1], group=1),
    helper.make_node("Conv", ["xg", "wg"], ["conv_group"], group=2),
    helper.make_node("Conv", ["xdt", "wdt"], ["conv_dw"], group=4),
    helper.make_node("Conv", ["x", "ws"], ["conv_same"], auto_pad="SAME_UPPER",
                     strides=[2, 2]),
    helper.make_node("ConvTranspose", ["xt", "wt"], ["conv_transpose"],
                     pads=[1, 1, 1, 1], strides=[2, 2], output_padding=[1, 1]),
]
finish("conv", [("x", cx), ("xg", cxg), ("xdt", cxdt), ("xt", cxt)], nodes,
       [("conv", np.float32), ("conv_group", np.float32),
        ("conv_dw", np.float32), ("conv_same", np.float32),
        ("conv_transpose", np.float32)],
       [T("w", cw), T("bias", cb), T("wg", cwg), T("wdt", cwdt),
        T("ws", cws), T("wt", cwt)])

px = f32(rng.uniform(-1, 1, (1, 3, 7, 7)))
nodes = [
    helper.make_node("MaxPool", ["x"], ["mp"], kernel_shape=[3, 3],
                     strides=[2, 2], pads=[1, 1, 1, 1]),
    helper.make_node("MaxPool", ["x"], ["mp_ceil"], kernel_shape=[3, 3],
                     strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1),
    helper.make_node("MaxPool", ["x"], ["mp_dil"], kernel_shape=[2, 2],
                     strides=[1, 1], dilations=[2, 2]),
    helper.make_node("MaxPool", ["x"], ["mp2", "mp2_idx"], kernel_shape=[3, 3],
                     strides=[2, 2], pads=[1, 1, 1, 1]),
    helper.make_node("AveragePool", ["x"], ["ap"], kernel_shape=[3, 3],
                     strides=[2, 2], pads=[1, 1, 1, 1], count_include_pad=0),
    helper.make_node("AveragePool", ["x"], ["ap_cip"], kernel_shape=[3, 3],
                     strides=[2, 2], pads=[1, 1, 1, 1], count_include_pad=1),
    helper.make_node("AveragePool", ["x"], ["ap_ceil"], kernel_shape=[3, 3],
                     strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1,
                     count_include_pad=0),
    helper.make_node("AveragePool", ["x"], ["ap_ceil_cip"], kernel_shape=[3, 3],
                     strides=[2, 2], pads=[1, 1, 1, 1], ceil_mode=1,
                     count_include_pad=1),
    helper.make_node("GlobalAveragePool", ["x"], ["gap"]),
    helper.make_node("GlobalMaxPool", ["x"], ["gmp"]),
]
outputs = [("mp", np.float32), ("mp_ceil", np.float32), ("mp_dil", np.float32),
           ("mp2", np.float32), ("mp2_idx", np.int64), ("ap", np.float32),
           ("ap_cip", np.float32), ("ap_ceil", np.float32),
           ("ap_ceil_cip", np.float32), ("gap", np.float32), ("gmp", np.float32)]
finish("pool", [("x", px)], nodes, outputs)

nx1 = f32(rng.uniform(-1, 1, (1, 4, 5, 5)))
nx2 = f32(rng.uniform(-1, 1, (1, 4, 5, 5)))
nxln = f32(rng.uniform(-1, 1, (2, 3, 4)))
ncw = f32(rng.normal(0, 0.3, (4, 4, 3, 3)))
ncb = f32(rng.normal(0, 0.2, (4,)))
ngamma = f32(rng.uniform(0.5, 1.5, (4,)))
nbeta = f32(rng.normal(0, 0.2, (4,)))
nmean = f32(rng.normal(0, 0.2, (4,)))
nvar = f32(rng.uniform(0.5, 2.0, (4,)))
ngamma2 = f32(rng.uniform(0.5, 1.5, (4,)))
nbeta2 = f32(rng.normal(0, 0.2, (4,)))
nmean2 = f32(rng.normal(0, 0.2, (4,)))
nvar2 = f32(rng.uniform(0.5, 2.0, (4,)))
nln_scale = f32(rng.uniform(0.5, 1.5, (4,)))
nln_bias = f32(rng.normal(0, 0.2, (4,)))
nodes = [
    helper.make_node("Conv", ["x1", "w", "bias"], ["c1"], pads=[1, 1, 1, 1]),
    helper.make_node("BatchNormalization", ["c1", "gamma", "beta", "mean", "var"],
                     ["bn1"], epsilon=1e-3),
    helper.make_node("Conv", ["x2", "w", "bias"], ["c2"], pads=[1, 1, 1, 1]),
    helper.make_node("BatchNormalization", ["c2", "gamma2", "beta2", "mean2",
                                            "var2"], ["bn2"], epsilon=1e-5),
    helper.make_node("LayerNormalization", ["xln", "ln_scale", "ln_bias"], ["ln"],
                     axis=-1, epsilon=1e-5),
]
inits = [T("w", ncw), T("bias", ncb), T("gamma", ngamma), T("beta", nbeta),
         T("mean", nmean), T("var", nvar), T("gamma2", ngamma2),
         T("beta2", nbeta2), T("mean2", nmean2), T("var2", nvar2),
         T("ln_scale", nln_scale), T("ln_bias", nln_bias)]
finish("norm", [("x1", nx1), ("x2", nx2), ("xln", nxln)], nodes,
       [("bn1", np.float32), ("bn2", np.float32), ("ln", np.float32)],
       inits, opset=17)

# ---------------------------------------------------------------------------
# Shape manipulation
# ---------------------------------------------------------------------------

sx = f32(rng.uniform(-1, 1, (2, 3, 4)))
sy = f32(rng.uniform(-1, 1, (2, 2, 4)))
sxsq = f32(rng.uniform(-1, 1, (2, 1, 3, 1)))
sinits = [T("shape_38", i64([3, 8])), T("shape_0m1", i64([0, -1])),
          T("axes1", i64([1])), T("axes02", i64([0, 2])),
          T("split_sizes", i64([1, 2]))]
nodes = [
    helper.make_node("Reshape", ["x", "shape_38"], ["r1"]),
    helper.make_node("Reshape", ["x", "shape_0m1"], ["r2"]),
    helper.make_node("Flatten", ["x"], ["f1"], axis=1),
    helper.make_node("Flatten", ["x"], ["f2"], axis=2),
    helper.make_node("Flatten", ["x"], ["f0"], axis=0),
    helper.make_node("Squeeze", ["xsq", "axes1"], ["sq1"]),
    helper.make_node("Squeeze", ["xsq"], ["sq_all"]),
    helper.make_node("Unsqueeze", ["x", "axes02"], ["unsq"]),
    helper.make_node("Transpose", ["x"], ["tr1"], perm=[2, 0, 1]),
    helper.make_node("Transpose", ["x"], ["tr_rev"]),
    helper.make_node("Concat", ["x", "y"], ["concat"], axis=1),
    helper.make_node("Split", ["x"], ["sp0", "sp1"], axis=0),
    helper.make_node("Split", ["x", "split_sizes"], ["sp2", "sp3"], axis=1),
]
outputs = ["r1", "r2", "f1", "f2", "f0", "sq1", "sq_all", "unsq", "tr1",
           "tr_rev", "concat", "sp0", "sp1", "sp2", "sp3"]
finish("shape_basic", [("x", sx), ("y", sy), ("xsq", sxsq)], nodes,
       [(n, np.float32) for n in outputs], sinits)

ix = f32(rng.uniform(-1, 1, (2, 3, 4)))
ixe = f32(rng.uniform(-1, 1, (1, 3, 1)))
iinits = [
    T("sl_starts", i64([0])), T("sl_ends", i64([3])), T("sl_axes", i64([1])),
    T("sl_steps", i64([2])),
    T("sl_neg_starts", i64([-2])), T("sl_neg_ends", i64([-1])), T("sl_neg_axes", i64([0])),
    T("sl_multi_starts", i64([0, 1])), T("sl_multi_ends", i64([2, 3])),
    T("sl_multi_axes", i64([0, 2])),
    T("g_idx", i64([2, 0])), T("g_idx0", i64([1, 0])), T("g_scalar", i64(1)),
    T("pad_const", i64([1, 0, 1, 0, 1, 2])),
    T("pad_val", np.array(1.5, dtype=np.float32)),
    T("pad_reflect", i64([0, 1, 0, 0, 1, 0])),
    T("pad_edge", i64([1, 0, 0, 1, 0, 0])),
    T("tile_reps", i64([2, 2, 1])),
    T("expand_shape", i64([2, 3, 4])),
    T("cos_shape", i64([2, 3])),
    T("range_start", np.array(0.0, dtype=np.float32)),
    T("range_limit", np.array(5.0, dtype=np.float32)),
    T("range_delta", np.array(1.5, dtype=np.float32)),
]
nodes = [
    helper.make_node("Slice", ["x", "sl_starts", "sl_ends", "sl_axes", "sl_steps"], ["slice_step"]),
    helper.make_node("Slice", ["x", "sl_neg_starts", "sl_neg_ends", "sl_neg_axes"], ["slice_neg"]),
    helper.make_node("Slice", ["x", "sl_multi_starts", "sl_multi_ends", "sl_multi_axes"], ["slice_multi"]),
    helper.make_node("Gather", ["x", "g_idx"], ["gather_ax1"], axis=1),
    helper.make_node("Gather", ["x", "g_idx0"], ["gather_ax0"], axis=0),
    helper.make_node("Gather", ["x", "g_scalar"], ["gather_scalar"], axis=0),
    helper.make_node("Pad", ["x", "pad_const", "pad_val"], ["pad_const_out"]),
    helper.make_node("Pad", ["x", "pad_reflect"], ["pad_reflect_out"], mode="reflect"),
    helper.make_node("Pad", ["x", "pad_edge"], ["pad_edge_out"], mode="edge"),
    helper.make_node("Tile", ["x", "tile_reps"], ["tile_out"]),
    helper.make_node("Expand", ["xe", "expand_shape"], ["expand_out"]),
    helper.make_node("Shape", ["x"], ["shape_out"]),
    helper.make_node("Shape", ["x"], ["shape_slice"], start=1, end=3),
    helper.make_node("ConstantOfShape", ["cos_shape"], ["cos_out"], value=T("cos_tensor", f32([2.5]))),
    helper.make_node("Range", ["range_start", "range_limit", "range_delta"], ["range_out"]),
]
outputs = [("slice_step", np.float32), ("slice_neg", np.float32),
           ("slice_multi", np.float32), ("gather_ax1", np.float32),
           ("gather_ax0", np.float32), ("gather_scalar", np.float32),
           ("pad_const_out", np.float32), ("pad_reflect_out", np.float32),
           ("pad_edge_out", np.float32), ("tile_out", np.float32),
           ("expand_out", np.float32), ("shape_out", np.int64),
           ("shape_slice", np.int64), ("cos_out", np.float32),
           ("range_out", np.float32)]
finish("indexing", [("x", ix), ("xe", ixe)], nodes, outputs, iinits, opset=15)

# ---------------------------------------------------------------------------
# Reductions / ArgMax / CumSum / TopK
# ---------------------------------------------------------------------------

rx = f32(rng.uniform(0.5, 2.5, (2, 3, 4)))
rxr = f32([[1.0, 3.0, 3.0, 2.0, 1.0], [5.0, 5.0, 0.5, 5.0, 2.0]])
rinits = [
    T("axes_1", i64([1])), T("axes_12", i64([1, 2])), T("axes_2", i64([2])),
    T("axes_0", i64([0])), T("k_init", i64([2])),
    T("cumsum_axis", i64(1)),
]
nodes = [
    helper.make_node("ReduceSum", ["x", "axes_1"], ["rs1"], keepdims=1),
    helper.make_node("ReduceSum", ["x", "axes_1"], ["rs2"], keepdims=0),
    helper.make_node("ReduceSum", ["x"], ["rsall"], keepdims=0),
    helper.make_node("ReduceMean", ["x"], ["rm"], axes=[1, 2], keepdims=1),
    helper.make_node("ReduceMax", ["x"], ["rmax"], axes=[2], keepdims=0),
    helper.make_node("ReduceMin", ["x"], ["rmin"], axes=[0], keepdims=1),
    helper.make_node("ReduceProd", ["x"], ["rprod"], axes=[1], keepdims=1),
    helper.make_node("ReduceL1", ["x"], ["rl1"], axes=[1], keepdims=1),
    helper.make_node("ReduceL2", ["x"], ["rl2"], axes=[1], keepdims=1),
    helper.make_node("ReduceLogSum", ["x"], ["rls"], axes=[1], keepdims=1),
    helper.make_node("ReduceLogSumExp", ["x"], ["rlse"], axes=[1], keepdims=1),
    helper.make_node("ReduceSumSquare", ["x"], ["rss"], axes=[1], keepdims=1),
    helper.make_node("ArgMax", ["xr"], ["am1"], axis=1, keepdims=1),
    helper.make_node("ArgMax", ["xr"], ["amfirst"], axis=1, keepdims=0, select_last_index=0),
    helper.make_node("ArgMax", ["xr"], ["amlast"], axis=1, keepdims=0, select_last_index=1),
    helper.make_node("ArgMin", ["xr"], ["amin"], axis=1, keepdims=0),
    helper.make_node("CumSum", ["x", "cumsum_axis"], ["cs"]),
    helper.make_node("CumSum", ["x", "cumsum_axis"], ["cs_ex"], exclusive=1),
    helper.make_node("CumSum", ["x", "cumsum_axis"], ["cs_rev"], reverse=1),
    helper.make_node("CumSum", ["x", "cumsum_axis"], ["cs_exrev"], exclusive=1, reverse=1),
    helper.make_node("TopK", ["x", "k_init"], ["tk_val", "tk_idx"], axis=1, largest=1, sorted=1),
    helper.make_node("TopK", ["x", "k_init"], ["tk_small_val", "tk_small_idx"], axis=1, largest=0, sorted=1),
]
outputs = [("rs1", np.float32), ("rs2", np.float32), ("rsall", np.float32),
           ("rm", np.float32), ("rmax", np.float32), ("rmin", np.float32),
           ("rprod", np.float32), ("rl1", np.float32), ("rl2", np.float32),
           ("rls", np.float32), ("rlse", np.float32), ("rss", np.float32),
           ("am1", np.int64), ("amfirst", np.int64), ("amlast", np.int64),
           ("amin", np.int64), ("cs", np.float32), ("cs_ex", np.float32),
           ("cs_rev", np.float32), ("cs_exrev", np.float32),
           ("tk_val", np.float32), ("tk_idx", np.int64),
           ("tk_small_val", np.float32), ("tk_small_idx", np.int64)]
finish("reduce", [("x", rx), ("xr", rxr)], nodes, outputs, rinits)

# ---------------------------------------------------------------------------
# Softmax (modern and legacy)
# ---------------------------------------------------------------------------

smx = f32(rng.normal(0, 1.5, (2, 3, 4)))
nodes = [
    helper.make_node("Softmax", ["x"], ["sm_last"], axis=-1),
    helper.make_node("Softmax", ["x"], ["sm_ax1"], axis=1),
    helper.make_node("LogSoftmax", ["x"], ["lsm_ax1"], axis=1),
    helper.make_node("LogSoftmax", ["x"], ["lsm_last"]),
]
finish("softmax", [("x", smx)], nodes,
       [(n, np.float32) for n in ["sm_last", "sm_ax1", "lsm_ax1", "lsm_last"]])

nodes = [
    helper.make_node("Softmax", ["x"], ["sm_legacy"], axis=1),
    helper.make_node("Softmax", ["x"], ["sm_legacy_default"]),
    helper.make_node("LogSoftmax", ["x"], ["lsm_legacy"], axis=1),
]
finish("softmax_legacy", [("x", smx)], nodes,
       [(n, np.float32) for n in ["sm_legacy", "sm_legacy_default", "lsm_legacy"]],
       opset=11)

# ---------------------------------------------------------------------------
# Resize / Upsample
# ---------------------------------------------------------------------------

rzx = f32(rng.uniform(-1, 1, (1, 1, 2, 3)))
rz_inits = [T("scales", f32([1.0, 1.0, 2.0, 3.0])),
            T("sizes", i64([1, 1, 3, 5]))]
nodes = [
    helper.make_node("Resize", ["x", "", "scales", ""], ["rz_near"], mode="nearest",
                     coordinate_transformation_mode="half_pixel",
                     nearest_mode="round_prefer_floor"),
    helper.make_node("Resize", ["x", "", "scales", ""], ["rz_lin"], mode="linear",
                     coordinate_transformation_mode="half_pixel"),
    helper.make_node("Resize", ["x", "", "", "sizes"], ["rz_align"], mode="linear",
                     coordinate_transformation_mode="align_corners"),
    helper.make_node("Resize", ["x", "", "", "sizes"], ["rz_asym"], mode="nearest",
                     coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
    helper.make_node("Resize", ["x", "", "", "sizes"], ["rz_torch"], mode="linear",
                     coordinate_transformation_mode="pytorch_half_pixel"),
]
finish("resize", [("x", rzx)], nodes,
       [(n, np.float32) for n in ["rz_near", "rz_lin", "rz_align", "rz_asym", "rz_torch"]],
       rz_inits)

upx = f32(rng.uniform(-1, 1, (1, 1, 2, 3)))
finish("upsample", [("x", upx)],
       [helper.make_node("Upsample", ["x", "scales"], ["up"],
                         mode="nearest")],
       [("up", np.float32)], [T("scales", f32([1.0, 1.0, 2.0, 2.0]))], opset=9)

finish("upsample_attr", [("x", upx)],
       [helper.make_node("Upsample", ["x"], ["up"],
                         mode="nearest", scales=[1.0, 1.0, 2.0, 2.0])],
       [("up", np.float32)], opset=7)

# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------

qx = f32(rng.uniform(-2.0, 2.0, (2, 3, 4)))
qinits = [
    T("scale_s", np.array(0.1, dtype=np.float32)),
    T("zp_s", np.array(128, dtype=np.uint8)),
    T("scale_ax", f32([0.1, 0.2, 0.15])),
    T("zp_ax", np.asarray([128, 120, 130], dtype=np.uint8)),
]
nodes = [
    helper.make_node("QuantizeLinear", ["x", "scale_s", "zp_s"], ["q_s"]),
    helper.make_node("DequantizeLinear", ["q_s", "scale_s", "zp_s"], ["dq_s"]),
    helper.make_node("QuantizeLinear", ["x", "scale_ax", "zp_ax"], ["q_ax"], axis=1),
    helper.make_node("DequantizeLinear", ["q_ax", "scale_ax", "zp_ax"], ["dq_ax"], axis=1),
]
finish("quant", [("x", qx)], nodes,
       [("q_s", np.uint8), ("dq_s", np.float32), ("q_ax", np.uint8),
        ("dq_ax", np.float32)], qinits)

# ---------------------------------------------------------------------------
# Constant folding / constant nodes
# ---------------------------------------------------------------------------

ctx = f32(rng.uniform(-1, 1, (2, 3)))
nodes = [
    helper.make_node("Constant", [], ["c_val"],
                     value=T("c_val_t", f32([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))),
    helper.make_node("Constant", [], ["c_f"], value_float=2.0),
    helper.make_node("Constant", [], ["c_ints"], value_ints=[1, 2, 3]),
    helper.make_node("Constant", [], ["c_floats"], value_floats=[0.5, 1.5, 2.5]),
    helper.make_node("Add", ["x", "c_val"], ["add_val"]),
    helper.make_node("Add", ["x", "c_f"], ["add_f"]),
    helper.make_node("Cast", ["c_ints"], ["c_ints_f"], to=TensorProto.FLOAT),
    helper.make_node("Add", ["x", "c_ints_f"], ["add_ints"]),
    helper.make_node("Add", ["x", "c_floats"], ["add_floats"]),
]
finish("constants", [("x", ctx)], nodes,
       [(n, np.float32) for n in ["add_val", "add_f", "add_ints", "add_floats"]])

# A purely constant graph: the optimizer should fold everything.
cinits = [T("ca", f32([1.0, 2.0, 3.0, 4.0])), T("cb", f32([2.0, 3.0, 4.0, 5.0]))]
nodes = [
    helper.make_node("Add", ["ca", "cb"], ["s"]),
    helper.make_node("Mul", ["s", "ca"], ["m"]),
    helper.make_node("Reshape", ["m", "shape"], ["out"]),
]
finish("const_fold", [("unused", f32(rng.uniform(-1, 1, (1, 2))))], nodes,
       [("out", np.float32)], cinits + [T("shape", i64([2, 2]))])

# ---------------------------------------------------------------------------
# Legacy opset 11 features
# ---------------------------------------------------------------------------

lx = f32(rng.uniform(-1, 1, (2, 1, 3, 4)))
lxp = f32(rng.uniform(0.2, 1.8, (2, 3)))
lx3 = f32(rng.normal(0, 1.2, (2, 3, 4)))
linits = [
    T("pad_val", np.array(1.0, dtype=np.float32)),
    T("pads_2d", i64([1, 1, 1, 1])),
    T("clip_min", np.array(0.2, dtype=np.float32)),
    T("clip_max", np.array(1.8, dtype=np.float32)),
    T("k2", i64([2])),
]
nodes = [
    helper.make_node("Squeeze", ["x"], ["sq"], axes=[1]),
    helper.make_node("Unsqueeze", ["xp"], ["unsq"], axes=[0]),
    helper.make_node("Split", ["xp"], ["sp0", "sp1"], axis=1, split=[1, 2]),
    helper.make_node("ReduceSum", ["xp"], ["rsum"], axes=[1], keepdims=0),
    helper.make_node("Clip", ["xp", "clip_min", "clip_max"], ["clip"]),
    helper.make_node("Pad", ["xp", "pads_2d", "pad_val"], ["pad"], mode="constant"),
    helper.make_node("TopK", ["xp", "k2"], ["topk_val", "topk_idx"], axis=-1),
    helper.make_node("Softmax", ["x3"], ["sm_legacy"], axis=1),
    helper.make_node("LogSoftmax", ["x3"], ["lsm_legacy"], axis=1),
]
outputs = [("sq", np.float32), ("unsq", np.float32), ("sp0", np.float32),
           ("sp1", np.float32), ("rsum", np.float32), ("clip", np.float32),
           ("pad", np.float32), ("topk_val", np.float32), ("topk_idx", np.int64),
           ("sm_legacy", np.float32), ("lsm_legacy", np.float32)]
finish("legacy_opset11", [("x", lx), ("xp", lxp), ("x3", lx3)], nodes,
       outputs, linits, opset=11)

# Legacy opset 9: attribute-based Slice / Pad / Clip / Reduce / Split / Squeeze
l9x = f32(rng.uniform(-1, 1, (2, 3, 4)))
l9xp = f32(rng.uniform(0.2, 1.8, (2, 3)))
l9xs = f32(rng.uniform(-1, 1, (2, 1, 3, 1)))
nodes = [
    helper.make_node("Slice", ["x"], ["slice"], axes=[1], starts=[1], ends=[3]),
    helper.make_node("Squeeze", ["xs"], ["sq"], axes=[1]),
    helper.make_node("Unsqueeze", ["x"], ["unsq"], axes=[0]),
    helper.make_node("Pad", ["xp"], ["pad"], mode="constant", pads=[1, 1, 1, 1], value=1.0),
    helper.make_node("Clip", ["xp"], ["clip"], min=0.2, max=1.8),
    helper.make_node("ReduceSum", ["xp"], ["rsum"], axes=[1], keepdims=0),
    helper.make_node("Split", ["xp"], ["sp0", "sp1"], axis=1, split=[1, 2]),
    helper.make_node("Softmax", ["x"], ["sm_legacy"], axis=1),
    helper.make_node("TopK", ["xp"], ["topk_val", "topk_idx"], axis=-1, k=2),
]
outputs = [("slice", np.float32), ("sq", np.float32), ("unsq", np.float32),
           ("pad", np.float32), ("clip", np.float32), ("rsum", np.float32),
           ("sp0", np.float32), ("sp1", np.float32), ("sm_legacy", np.float32),
           ("topk_val", np.float32), ("topk_idx", np.int64)]
finish("legacy_opset9", [("x", l9x), ("xp", l9xp), ("xs", l9xs)], nodes,
       outputs, opset=9)

# GatherElements (fixed values so this block is independent of global RNG order)
ge_d = f32([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
ge_idx = np.array([[0, -1, 2, -4], [1, 3, -2, 0]], dtype=np.int64)
ge_di = np.array([10, 20, 30, 40], dtype=np.int32)
ge_d3 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
ge_3d_idx = np.array(
    [2, 0, 1, 0, 2, -1, 1, 1, 0,
     0, 1, 2, 2, 0, 1, 1, -1, 0], dtype=np.int32).reshape(2, 3, 3)
ge_inits = [
    T("ge_i_idx", i64([3, 0, -1])),
    T("ge_default_idx", np.array([[2, 0], [-1, -3]], dtype=np.int32)),
    T("ge_neg_idx", np.array([[-1, 0, 2], [1, -2, 0]], dtype=np.int64)),
    T("ge_3d_idx", ge_3d_idx),
]
ge_nodes = [
    helper.make_node("GatherElements", ["data", "indices"], ["ge_axis1"], axis=1),
    helper.make_node("GatherElements", ["data_i", "ge_i_idx"], ["ge_int"], axis=0),
    helper.make_node("GatherElements", ["data3", "ge_3d_idx"], ["ge_3d"], axis=2),
    helper.make_node("GatherElements", ["data", "ge_default_idx"], ["ge_default"]),
    helper.make_node("GatherElements", ["data", "ge_neg_idx"], ["ge_neg_axis"], axis=-1),
]
ge_outputs = [("ge_axis1", np.float32), ("ge_int", np.int32), ("ge_3d", np.float32),
              ("ge_default", np.float32), ("ge_neg_axis", np.float32)]
finish("gather_elements",
       [("data", ge_d), ("indices", ge_idx), ("data_i", ge_di), ("data3", ge_d3)],
       ge_nodes, ge_outputs, ge_inits, opset=15)

# STFT (opset 17; fixed values independent of global RNG order)
st_sig = f32(np.sin(np.linspace(0, 5, 24)) + np.linspace(-0.5, 0.5, 24)).reshape(1, 24, 1)
st_sig2 = f32(np.arange(40) * 0.1 - 2.0).reshape(2, 20)
st_sig64 = np.linspace(-1.0, 2.0, 20, dtype=np.float64).reshape(1, 20, 1)
st_win8 = f32(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(8) / 8.0))
st_win6 = f32([0.7, 1.0, 0.8, 0.5, 0.9, 0.6])
st_win64 = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(8) / 8.0)).astype(np.float64)
st_inits = [
    T("st_win8", st_win8),
    T("st_win6", st_win6),
    T("st_win64", st_win64),
    T("st_step", np.array(4, dtype=np.int64)),
    T("st_step_i32", np.array(4, dtype=np.int32)),
    T("st_len_i32", np.array(8, dtype=np.int32)),
    T("st_len_i64", np.array(8, dtype=np.int64)),
]
st_nodes = [
    helper.make_node("STFT", ["signal", "st_step", "st_win8"], ["st_win_default"]),
    helper.make_node("STFT", ["signal", "st_step_i32", "", "st_len_i32"], ["st_rect_full"], onesided=0),
    helper.make_node("STFT", ["signal", "st_step_i32", "st_win6"], ["st_nonpow2"], onesided=1),
    helper.make_node("STFT", ["signal2", "st_step", "", "st_len_i64"], ["st_rank2"], onesided=1),
    helper.make_node("STFT", ["signal64", "st_step", "st_win64"], ["st_f64"], onesided=1),
]
st_outputs = [("st_win_default", np.float32), ("st_rect_full", np.float32),
              ("st_nonpow2", np.float32), ("st_rank2", np.float32),
              ("st_f64", np.float64)]
finish("stft",
       [("signal", st_sig), ("signal2", st_sig2), ("signal64", st_sig64)],
       st_nodes, st_outputs, st_inits, opset=17)

# IsNaN (opset 17)
in_x = f32([[0.0, np.nan, 2.0, -1.0, np.nan], [5.0, np.nan, -3.0, 0.0, np.nan]])
in_z = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero")
in_nodes = [
    helper.make_node("IsNaN", ["x"], ["mask"]),
    helper.make_node("Where", ["mask", "zero", "x"], ["clean"]),
]
in_outputs = [("mask", np.bool_), ("clean", np.float32)]
finish("isnan", [("x", in_x)], in_nodes, in_outputs, [in_z], opset=17)

print("all fixtures generated in", FIX)
