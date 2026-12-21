## Runs every generated ONNX fixture through the Nim runtime and compares the
## outputs against the golden .npy files produced by onnxruntime.
import std/[os, strutils, algorithm]
import tract

let fixtureDir = getEnv("TRACT_FIXTURE_DIR", "tests/data/fixtures")
let goldenDir = getEnv("TRACT_GOLDEN_DIR", "tests/data/golden")

proc floatClose(a, b: Tensor, atol = 1e-4, rtol = 1e-4): tuple[ok: bool, maxDiff: float64, bad: int] =
  let fa = a.toFloats()
  let fb = b.toFloats()
  result.ok = true
  for i in 0 ..< fa.len:
    let diff = abs(fa[i] - fb[i])
    let tol = atol + rtol * abs(fb[i])
    if diff > tol:
      result.ok = false
      inc result.bad
      if diff > result.maxDiff:
        result.maxDiff = diff
        if result.bad <= 3:
          echo "    mismatch at flat index ", i, ": got ", fa[i], " want ", fb[i],
               " diff ", diff

var files: seq[string] = @[]
for p in walkFiles(fixtureDir / "*.onnx"):
  files.add p
files.sort()

if files.len == 0:
  echo "no fixtures found in ", fixtureDir
  quit(1)

var totalOutputs = 0
var failures = 0

for path in files:
  let (_, fname, _) = splitFile(path)
  try:
    let im = loadOnnx(path)
    var inputs = newSeq[Tensor](im.inputCount())
    for k in 0 ..< im.inputCount():
      let inPath = goldenDir / (fname & ".in" & $k & ".npy")
      check(fileExists(inPath), "missing golden input " & inPath)
      inputs[k] = loadNpy(inPath)
    let r = im.intoRunnable()
    let outs = r.run(inputs)
    if outs.len != im.outputCount():
      echo "FAIL ", fname, ": output count ", outs.len, " != ", im.outputCount()
      inc failures
      continue
    var fixtureOk = true
    for k in 0 ..< outs.len:
      let goldPath = goldenDir / (fname & ".out" & $k & ".npy")
      let want = loadNpy(goldPath)
      inc totalOutputs
      if outs[k].dtype != want.dtype:
        echo "FAIL ", fname, " out", k, " (", im.outputName(k), "): dtype ", outs[k].dtype,
             " != ", want.dtype
        fixtureOk = false
      elif outs[k].shape != want.shape:
        echo "FAIL ", fname, " out", k, " (", im.outputName(k), "): shape ", outs[k].shape,
             " != ", want.shape
        fixtureOk = false
      elif outs[k].dtype.isFloat:
        let cmp = floatClose(outs[k], want)
        if not cmp.ok:
          echo "FAIL ", fname, " out", k, " (", im.outputName(k), "): ", cmp.bad,
               " mismatching element(s), max diff ", cmp.maxDiff
          fixtureOk = false
      else:
        if outs[k].data != want.data:
          var bad = 0
          for i in 0 ..< min(outs[k].data.len, want.data.len):
            if outs[k].data[i] != want.data[i]: inc bad
          echo "FAIL ", fname, " out", k, " (", im.outputName(k), "): ",
               bad, " differing byte(s)"
          fixtureOk = false
    if not fixtureOk:
      inc failures
    else:
      echo "ok   ", fname, " (", outs.len, " outputs, ", r.model.nodes.len, " optimized nodes)"
  except CatchableError as e:
    echo "FAIL ", fname, ": exception: ", e.msg
    inc failures

echo "---"
if failures > 0:
  echo "fixtures: ", failures, " failure(s) across ", files.len, " models (", totalOutputs, " outputs)"
  quit(1)
echo "fixtures: all ", files.len, " models passed (", totalOutputs, " outputs)"
