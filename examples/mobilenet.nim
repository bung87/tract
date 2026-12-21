## Minimal MobileNetV2 example: runs the model on the grace_hopper raw input
## and prints the top-5 ImageNet classes.
##
##   nim c -r --path:src examples/mobilenet.nim [model.onnx] [input.f32.raw]
import std/[os, strutils]
import tract

let modelPath = if paramCount() >= 1: paramStr(1) else: "tests/data/mobilenetv2-7.onnx"
let inputPath = if paramCount() >= 2: paramStr(2)
                else: "tests/data/grace_hopper_3_224_224.f32.raw"

if not fileExists(modelPath) or not fileExists(inputPath):
  echo "Missing model or input. Run `nimble mobilenet` first, or pass paths:"
  echo "  examples/mobilenet <model.onnx> <input.f32.raw>"
  quit(1)

let im = onnx().load(modelPath)
echo "input  : ", im.inputName(0), " ", im.inputFact(0)
im.analyse()
echo "output : ", im.outputName(0), " ", im.outputFact(0)

let runnable = im.intoRunnable()
let state = spawnState(runnable)

# Load the raw little-endian f32 bytes.
let raw = readFile(inputPath)
var bytes = newSeq[byte](raw.len)
for i, c in raw: bytes[i] = byte(ord(c))
let input = fromRawBytes(dtF32, @[1, 3, 224, 224], bytes)

let outs = state.run(@[input])
let vals = outs[0].toFloats()

var idx = newSeq[int](vals.len)
for i in 0 ..< vals.len: idx[i] = i
for i in 0 ..< 5:
  var best = i
  for j in i + 1 ..< vals.len:
    if vals[idx[j]] > vals[idx[best]]: best = j
  swap(idx[i], idx[best])

echo "top-5:"
for i in 0 ..< 5:
  echo "  #", i, " class ", idx[i], " score ", vals[idx[i]]
