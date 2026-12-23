## tract — a tiny, no-nonsense, self-contained neural network inference engine
## for Nim, ported from Sonos' tract (https://github.com/sonos/tract).
##
## This file is both the library entry point (`import tract`) and the `tract`
## command line tool.
import tract/[errors, dtype, dim, tensor, fact, npy, op, shapes, infer,
             model, optim, runtime, onnx, parallel]

export errors, dtype, dim, tensor, fact, npy, op, shapes, infer, model,
       optim, runtime, onnx, parallel

when isMainModule:
  import std/[monotimes, os, strutils, tables, times]

  const usageText = """tract - Nim port of the tract inference engine

Usage:
  tract info  <model.onnx>
  tract dump  <model.onnx> [--optimize]
  tract run   <model.onnx> [<input-file>] [--input name=file]... [--fact spec]
              [--raw] [--output out.npy] [--top N]
  tract bench <model.onnx> [<input-file>] [--input name=file]... [--fact spec]
              [--raw] [--runs N] [--warmup N]

Global options:
  --threads N   number of worker threads (default: performance cores, or
                TRACT_THREADS env var)

Inputs are loaded from .npy files by default. With `--raw` the file is read as
raw little-endian bytes matching either the model input fact or `--fact`
(for example `--fact 1,3,224,224,f32`).
"""

  proc fail(msg: string) {.noreturn.} =
    stderr.writeLine("error: " & msg)
    quit(1)

  proc printTopK(vals: seq[float64], k: int, labelPrefix = "  ") =
    if k <= 0 or vals.len == 0: return
    let kk = min(k, vals.len)
    var idx = newSeq[int](vals.len)
    for i in 0..<vals.len: idx[i] = i
    # partial selection sort for the top k entries
    for i in 0..<kk:
      var best = i
      for j in i + 1 ..< vals.len:
        if vals[idx[j]] > vals[idx[best]]: best = j
      swap(idx[i], idx[best])
      echo labelPrefix, "#", i, ": index=", idx[i], " value=", vals[idx[i]]

  proc describeTensor(t: Tensor, topK: int) =
    echo "  dtype=", t.dtype, " shape=", t.shape, " numel=", t.numel
    if t.numel == 0: return
    let vals = t.toFloats()
    var mn = vals[0]
    var mx = vals[0]
    var sum = 0.0
    for v in vals:
      if v < mn: mn = v
      if v > mx: mx = v
      sum += v
    echo "  min=", mn, " max=", mx, " mean=", sum / float64(vals.len)
    if topK > 0:
      if t.shape.len <= 1:
        printTopK(vals, topK)
      else:
        # Top-k over the first batch entry along the last axis.
        var stride = 1
        for i in 1 ..< t.shape.len: stride *= t.shape[i]
        let count = t.shape[^1]
        let rowStart = 0
        let row = vals[rowStart ..< rowStart + count]
        echo "  top-", min(topK, count), " (first entry along last axis, size ", count, "):"
        printTopK(row, topK)

  proc parseRawInput(path, factSpec: string, defaultFact: Fact): Tensor =
    let data = readFile(path)
    let f = if factSpec.len > 0: parseFact(factSpec) else: defaultFact
    check(f.isFullyConcrete, "raw input needs a fully concrete shape fact (use --fact)")
    let shape = f.concreteShape
    var need = 1
    for d in shape: need *= d
    need *= dtypeSize(f.dtype)
    if data.len != need:
      fail("raw input " & path & " has " & $data.len & " bytes, expected " & $need &
           " for fact " & $f)
    var bytes = newSeq[byte](data.len)
    for i, c in data: bytes[i] = byte(ord(c))
    fromRawBytes(f.dtype, shape, bytes)

  proc loadInput(path: string, factSpec: string, raw: bool, defaultFact: Fact): Tensor =
    if not raw and path.toLowerAscii().endsWith(".npy"):
      return loadNpy(path)
    # Raw bytes: with --fact it is raw; without --fact and a non-.npy extension
    # we also treat it as raw when a concrete default fact exists.
    parseRawInput(path, factSpec, defaultFact)

  proc collectInputs(im: InferenceModel, args: seq[string], start: int,
                     factSpec: string, raw: bool):
      tuple[inputs: seq[Tensor], positional: seq[string]] =
    var named = initTable[string, string]()
    var positional: seq[string] = @[]
    var i = start
    while i < args.len:
      let a = args[i]
      if a == "--input":
        if i + 1 >= args.len: fail("--input needs name=file")
        let kv = args[i + 1]
        let eq = kv.find('=')
        if eq <= 0: fail("--input expects name=file, got '" & kv & "'")
        named[kv[0 ..< eq]] = kv[eq + 1 .. ^1]
        i += 2
      elif a in ["--fact", "--output", "-o", "--top", "--runs", "--warmup", "--threads"]:
        i += 2  # option with a value; handled by the command itself
      elif a.startsWith("--"):
        i += 1  # boolean flag
      else:
        positional.add a
        i += 1
    var inputs = newSeq[Tensor](im.inputCount())
    for k in 0..<im.inputCount():
      let name = im.inputName(k)
      var path = ""
      if named.hasKey(name): path = named[name]
      elif im.inputCount() == 1 and positional.len >= 1: path = positional[0]
      elif k < positional.len: path = positional[k]
      if path.len == 0:
        fail("no input provided for '" & name & "' (use --input " & name & "=file.npy)")
      let defaultFact = im.inputFact(k)
      inputs[k] = loadInput(path, factSpec, raw, defaultFact)
    result = (inputs, positional)

  proc getOption(args: seq[string], name: string, default: string): string =
    result = default
    for i in 0 ..< args.len:
      if args[i] == name and i + 1 < args.len:
        result = args[i + 1]
      elif args[i].startsWith(name & "="):
        result = args[i][name.len + 1 .. ^1]

  proc hasFlag(args: seq[string], name: string): bool =
    for a in args:
      if a == name: return true

  proc cmdInfo(args: seq[string]) =
    if args.len < 1: fail("usage: tract info <model.onnx>")
    let path = args[0]
    let im = loadOnnx(path)
    echo "model: ", path
    echo "  ir_version=", im.onnx.irVersion, " opset=", im.onnx.opsetVersion,
         " graph_nodes=", im.onnx.graph.nodes.len, " initializers=",
         im.onnx.graph.initializers.len
    echo "  inputs (", im.inputCount(), "):"
    for k in 0..<im.inputCount():
      echo "    ", im.inputName(k), " : ", im.inputFact(k)
    echo "  outputs (", im.outputCount(), "):"
    im.analyse()
    for k in 0..<im.outputCount():
      echo "    ", im.outputName(k), " : ", im.outputFact(k)

  proc cmdDump(args: seq[string]) =
    if args.len < 1: fail("usage: tract dump <model.onnx> [--optimize]")
    let path = args[0]
    let im = loadOnnx(path)
    echo "model: ", path
    if hasFlag(args, "--optimize"):
      let m = intoRunnable(im).model
      echo "[optimized graph]"
      echo m.summary()
      for i, n in m.nodes:
        echo "  ", i, " ", n.op.opName(), " '", n.name, "' -> ", n.nOutputs, " out"
      return
    let m = im.intoModel()
    echo m.summary()
    var counts = initTable[string, int]()
    for n in m.nodes:
      let k = n.op.opName()
      counts[k] = counts.getOrDefault(k, 0) + 1
    var keys: seq[string] = @[]
    for k in counts.keys: keys.add k
    # simple insertion sort for deterministic listing
    for i in 1 ..< keys.len:
      let key = keys[i]
      var j = i - 1
      while j >= 0 and keys[j] > key:
        keys[j + 1] = keys[j]
        dec j
      keys[j + 1] = key
    echo "  operators:"
    for k in keys:
      echo "    ", k, ": ", counts[k]

  proc cmdRun(args: seq[string]) =
    if args.len < 1: fail("usage: tract run <model.onnx> [<input-file>] [options]")
    let path = args[0]
    let factSpec = getOption(args, "--fact", "")
    let outPath = getOption(args, "--output", getOption(args, "-o", ""))
    let topK = parseInt(getOption(args, "--top", "5"))
    let raw = hasFlag(args, "--raw")
    let im = loadOnnx(path)
    let (inputs, _) = collectInputs(im, args, 1, factSpec, raw)
    let r = im.intoRunnable()
    let outs = r.run(inputs)
    echo "model: ", path, " (optimized nodes: ", r.model.nodes.len, ")"
    for k in 0..<im.outputCount():
      echo "output ", k, " '", im.outputName(k), "':"
      describeTensor(outs[k], topK)
    if outPath.len > 0:
      if outs.len == 1:
        saveNpy(outs[0], outPath)
        echo "saved ", outPath
      else:
        let dot = outPath.rfind('.')
        let stem = if dot > 0: outPath[0 ..< dot] else: outPath
        let ext = if dot > 0: outPath[dot .. ^1] else: ".npy"
        for k, t in outs:
          let p = stem & "_" & $k & ext
          saveNpy(t, p)
          echo "saved ", p

  proc cmdBench(args: seq[string]) =
    if args.len < 1: fail("usage: tract bench <model.onnx> [<input-file>] [options]")
    let path = args[0]
    let factSpec = getOption(args, "--fact", "")
    let raw = hasFlag(args, "--raw")
    let runs = max(1, parseInt(getOption(args, "--runs", "10")))
    let warmup = max(0, parseInt(getOption(args, "--warmup", "2")))
    let im = loadOnnx(path)
    let (inputs, _) = collectInputs(im, args, 1, factSpec, raw)
    let r = im.intoRunnable()
    echo "model: ", path, " optimized nodes: ", r.model.nodes.len,
         " runs=", runs, " warmup=", warmup
    for i in 0..<warmup:
      discard r.run(inputs)
    var times: seq[float64] = @[]
    for i in 0..<runs:
      let t0 = getMonoTime()
      discard r.run(inputs)
      let dt = (getMonoTime() - t0).inNanoseconds.float64 / 1e6
      times.add dt
    var total = 0.0
    var mn = times[0]
    var mx = times[0]
    for t in times:
      total += t
      if t < mn: mn = t
      if t > mx: mx = t
    var sorted = times
    for i in 1 ..< sorted.len:
      let v = sorted[i]
      var j = i - 1
      while j >= 0 and sorted[j] > v:
        sorted[j + 1] = sorted[j]
        dec j
      sorted[j + 1] = v
    let median = sorted[sorted.len div 2]
    echo "min=", mn, " ms  median=", median, " ms  avg=", total / float64(runs), " ms"
    echo "throughput: ", 1000.0 / (total / float64(runs)), " runs/s"

  proc main() =
    let args = commandLineParams()
    if args.len == 0 or args[0] in ["-h", "--help", "help"]:
      stdout.write usageText
      return
    # --threads / --threads=N is global (applies to every command)
    for k in 0..<args.len:
      var val = ""
      if args[k] == "--threads" and k + 1 < args.len:
        val = args[k + 1]
      elif args[k].startsWith("--threads="):
        val = args[k]["--threads=".len .. ^1]
      if val.len > 0:
        try:
          setThreadCount(parseInt(val))
        except ValueError:
          fail("--threads expects a positive integer, got '" & val & "'")
    let cmd = args[0]
    let rest = if args.len > 1: args[1 .. ^1] else: @[]
    try:
      case cmd
      of "info": cmdInfo(rest)
      of "dump": cmdDump(rest)
      of "run": cmdRun(rest)
      of "bench": cmdBench(rest)
      else:
        fail("unknown command '" & cmd & "' (try `tract --help`)")
    except TractError as e:
      fail(e.msg)

  main()
