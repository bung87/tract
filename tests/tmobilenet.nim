## End-to-end MobileNetV2 test on the grace_hopper image.
## Expects the model and raw input in tests/data/ (run `nimble mobilenet`) or
## paths given via TRACT_MOBILENET / TRACT_HOPPER environment variables.
import std/[os, strutils]
import tract

const defaultModel = "tests/data/mobilenetv2-7.onnx"
const defaultInput = "tests/data/grace_hopper_3_224_224.f32.raw"

let modelPath = getEnv("TRACT_MOBILENET", defaultModel)
let inputPath = getEnv("TRACT_HOPPER", defaultInput)

if not fileExists(modelPath) or not fileExists(inputPath):
  echo "SKIP tmobilenet: test model or input not found."
  echo "  expected: ", modelPath
  echo "  expected: ", inputPath
  echo "  run `nimble mobilenet` to download them."
  quit(0)

# Reference values produced by upstream tract (and onnxruntime) for this input.
const refTop5Idx = [652, 834, 457, 906, 465]
const refTop5Val = [12.316527, 10.489528, 9.989577, 9.377787, 8.874619]
const refFirst5 = [4.7082286, -0.8079841, 3.3110363, 0.8027861, 1.2710423]

let raw = readFile(inputPath)
doAssert raw.len == 1 * 3 * 224 * 224 * sizeof(float32),
  "unexpected grace_hopper input size: " & $raw.len
var bytes = newSeq[byte](raw.len)
for i, c in raw: bytes[i] = byte(ord(c))
let input = fromRawBytes(dtF32, @[1, 3, 224, 224], bytes)

let im = loadOnnx(modelPath)
doAssert im.inputCount() == 1
doAssert im.outputCount() == 1
doAssert im.inputName(0) == "data"
doAssert $im.inputFact(0) == "1,3,224,224,f32"

im.analyse()
doAssert $im.outputFact(0) == "1,1000,f32"
doAssert im.outputName(0) == "mobilenetv20_output_flatten0_reshape0"

let runnable = im.intoRunnable()
# BatchNormalization nodes must be folded into the convolutions.
var bnNodes = 0
for n in runnable.model.nodes:
  if n.op.kind == okBatchNorm: inc bnNodes
doAssert bnNodes == 0, "expected BatchNormalization to be folded, found " & $bnNodes
echo "mobilenet: ", runnable.model.nodes.len, " nodes after optimization (raw graph: ",
     im.onnx.graph.nodes.len, " nodes)"

let state = spawnState(runnable)
let outs = state.run(@[input])
doAssert outs.len == 1
doAssert outs[0].shape == @[1, 1000]
doAssert outs[0].dtype == dtF32

let vals = outs[0].toFloats()
var argmax = 0
for i in 1 ..< vals.len:
  if vals[i] > vals[argmax]: argmax = i
doAssert argmax == 652, "expected argmax 652 (daisy), got " & $argmax

# top-5 selection (descending)
let k = 5
var idx = newSeq[int](vals.len)
for i in 0 ..< vals.len: idx[i] = i
for i in 0 ..< k:
  var best = i
  for j in i + 1 ..< vals.len:
    if vals[idx[j]] > vals[idx[best]]: best = j
  swap(idx[i], idx[best])
for i in 0 ..< k:
  doAssert idx[i] == refTop5Idx[i], "top-" & $k & " index " & $i & " mismatch: got " &
    $idx[i] & ", want " & $refTop5Idx[i]
  doAssert abs(vals[idx[i]] - refTop5Val[i]) < 1e-3,
    "top-" & $k & " value " & $i & " mismatch: got " & $vals[idx[i]] &
    ", want " & $refTop5Val[i]
for i in 0 ..< 5:
  doAssert abs(vals[i] - refFirst5[i]) < 1e-3,
    "logit " & $i & " mismatch: got " & $vals[i] & ", want " & $refFirst5[i]

echo "mobilenet: argmax=", argmax, " top5=", idx[0 ..< k],
     " top1=", vals[idx[0]], " -- OK"
