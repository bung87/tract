## CPU kernels for convolution, transposed convolution, pooling and
## normalization layers.
import std/[math, sequtils]
import errors, dtype, tensor, op, shapes
import eval_math, parallel, x86simd
when defined(macosx) and not defined(tractNoAmx):
  import amx
when not defined(tractNoConvBlas) and not defined(tractNoBlas):
  import sysblas

# Let LLVM fuse `acc += w * x` into vector FMA instructions (aarch64 `fmla.4s`).
{.passC: "-ffp-contract=fast".}
{.push boundChecks: off, overflowChecks: off, rangeChecks: off.}

template epiVal(v, idx: untyped, ACT: static int, ADD: static bool, lo, hi, sp: untyped): untyped =
  ## Epilogue fused into convolution output stores: optional residual add from
  ## `sp[idx]`, then optional activation. `ACT`/`ADD` are compile-time
  ## constants so unused branches vanish before the store loop is vectorized.
  block:
    var r = v
    when ADD:
      r = r + sp[idx]
    when ACT == 1:
      if r < 0: r = 0
    elif ACT == 2:
      if r < lo: r = lo
      elif r > hi: r = hi
    r

proc applyEpilogueBuf[T](p, sp: ptr UncheckedArray[T], n, act: int, add: bool,
                         lo, hi: T) {.nimcall, gcsafe.} =
  for i in 0..<n:
    var v = p[i]
    if add: v = v + sp[i]
    if act == 1:
      if v < T(0): v = T(0)
    elif act == 2:
      if v < lo: v = lo
      elif v > hi: v = hi
    p[i] = v

# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

type
  SpatialSpec = object
    kernel, strides, dilations, padB, padE, outSp: seq[int]

proc computeOutDim(inDim, k, stride, dilation, pb, pe: int, autoPad: string, ceilMode: bool): int =
  let effK = dilation * (k - 1) + 1
  if autoPad in ["SAME_UPPER", "SAME_LOWER"]:
    return (inDim + stride - 1) div stride
  elif autoPad == "VALID":
    return floorDiv(inDim - effK, stride) + 1
  elif ceilMode:
    # ceil((inDim + pb + pe - effK) / stride) + 1
    let num = inDim + pb + pe - effK
    return floorDiv(num + stride - 1, stride) + 1
  else:
    return floorDiv(inDim + pb + pe - effK, stride) + 1

proc resolveSpec(op: Op, inSp: seq[int], kernel, strides, dilations, pads: seq[int],
                 autoPad: string, ceilMode = false): SpatialSpec =
  let spatial = inSp.len
  result.kernel = kernel
  result.strides = strides
  result.dilations = dilations
  result.padB = newSeq[int](spatial)
  result.padE = newSeq[int](spatial)
  result.outSp = newSeq[int](spatial)
  for i in 0..<spatial:
    var pb = if pads.len == 2 * spatial: pads[i] else: 0
    var pe = if pads.len == 2 * spatial: pads[spatial + i] else: 0
    if autoPad in ["SAME_UPPER", "SAME_LOWER"]:
      let inDim = inSp[i]
      let outDim = (inDim + strides[i] - 1) div strides[i]
      let effK = dilations[i] * (kernel[i] - 1) + 1
      let total = max((outDim - 1) * strides[i] + effK - inDim, 0)
      if autoPad == "SAME_UPPER":
        pb = total div 2
        pe = total - pb
      else:
        pe = total div 2
        pb = total - pe
    elif autoPad == "VALID":
      pb = 0
      pe = 0
    result.padB[i] = pb
    result.padE[i] = pe
    result.outSp[i] = computeOutDim(inSp[i], kernel[i], strides[i], dilations[i],
                                    pb, pe, autoPad, ceilMode)

proc checkSpec(op: Op, spec: SpatialSpec, spatial: int): void =
  check(spec.kernel.len == spatial, opName(op) & ": kernel_shape length mismatch")
  check(spec.strides.len == spatial, opName(op) & ": strides length mismatch")
  check(spec.dilations.len == spatial, opName(op) & ": dilations length mismatch")
  check(spec.padB.len == spatial, opName(op) & ": pads length mismatch")
  for k in spec.kernel: check(k > 0, opName(op) & ": kernel values must be positive")
  for s in spec.strides: check(s > 0, opName(op) & ": strides must be positive")
  for d in spec.dilations: check(d > 0, opName(op) & ": dilations must be positive")

# ---------------------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------------------

const c1x1MR = 4
const c1x1NR = 16
const ChunkMult {.intdefine.} = 4

template conv1x1RangeBody[T; ACT: static int; ADD: static bool](
    xp, wp, bp, outp, sp: ptr UncheckedArray[T],
    N, IC, OC, HW, ocStart, ocEnd: int,
    tileStart, tileEnd: int, doTail: bool, lo, hi: T) {.dirty.} =
  ## Optimized 1x1 convolution (group 1, stride 1, no padding, no dilation):
  ## C[oc, hw] = bias[oc] + sum_ic W[oc, ic] * X[ic, hw].
  ## Tiled 4 output channels x 16 spatial columns: the 16 columns form four
  ## 128-bit NEON vectors and the 16 accumulators stay in registers, so the
  ## inner loop runs as back-to-back vector FMA (~80-90 GFLOPS on Apple M1).
  ## Column tiles are the outer loop so the weight block streams once per tile;
  ## leftover columns are handled in 4-wide tiles, then 4-way unrolled scalar.
  const MR = c1x1MR
  const NR = c1x1NR
  var acc: array[MR * NR, T]
  var wv: array[MR, T]
  for n in 0..<N:
    let xBase = n * IC * HW
    let oBase = n * OC * HW
    var n0 = tileStart * NR
    let lim = if doTail: HW else: tileEnd * NR
    while n0 + NR <= lim:
      var oc = ocStart
      while oc + MR <= ocEnd:
        let wBase = oc * IC
        for r in 0..<MR:
          let b = if bp != nil: bp[oc + r] else: T(0)
          for j in 0..<NR: acc[r * NR + j] = b
        var ic = 0
        while ic + 4 <= IC:
          for u in 0..<4:
            for r in 0..<MR: wv[r] = wp[wBase + r * IC + ic + u]
            let bbase = xBase + (ic + u) * HW + n0
            for r in 0..<MR:
              for j in 0..<NR:
                acc[r * NR + j] += wv[r] * xp[bbase + j]
          ic += 4
        while ic < IC:
          for r in 0..<MR: wv[r] = wp[wBase + r * IC + ic]
          let bbase = xBase + ic * HW + n0
          for r in 0..<MR:
            for j in 0..<NR:
              acc[r * NR + j] += wv[r] * xp[bbase + j]
          inc ic
        let cbase = oBase + oc * HW + n0
        for r in 0..<MR:
          for j in 0..<NR: outp[cbase + r * HW + j] = epiVal(acc[r * NR + j], cbase + r * HW + j, ACT, ADD, lo, hi, sp)
        oc += MR
      while oc < ocEnd:
        let wBase = oc * IC
        let b = if bp != nil: bp[oc] else: T(0)
        for j in 0..<NR: acc[j] = b
        for ic in 0..<IC:
          let w = wp[wBase + ic]
          let bbase = xBase + ic * HW + n0
          for j in 0..<NR: acc[j] += w * xp[bbase + j]
        let cbase = oBase + oc * HW + n0
        for j in 0..<NR: outp[cbase + j] = epiVal(acc[j], cbase + j, ACT, ADD, lo, hi, sp)
        inc oc
      n0 += NR
    if doTail:
      # 4-column tail tiles (one vector wide)
      while n0 + 4 <= HW:
        var oc = ocStart
        while oc + MR <= ocEnd:
          let wBase = oc * IC
          for r in 0..<MR:
            let b = if bp != nil: bp[oc + r] else: T(0)
            for j in 0..<4: acc[r * 4 + j] = b
          for ic in 0..<IC:
            for r in 0..<MR: wv[r] = wp[wBase + r * IC + ic]
            let bbase = xBase + ic * HW + n0
            for r in 0..<MR:
              for j in 0..<4: acc[r * 4 + j] += wv[r] * xp[bbase + j]
          let cbase = oBase + oc * HW + n0
          for r in 0..<MR:
            for j in 0..<4: outp[cbase + r * HW + j] = epiVal(acc[r * 4 + j], cbase + r * HW + j, ACT, ADD, lo, hi, sp)
          oc += MR
        while oc < ocEnd:
          let wBase = oc * IC
          let b = if bp != nil: bp[oc] else: T(0)
          for j in 0..<4: acc[j] = b
          for ic in 0..<IC:
            let w = wp[wBase + ic]
            let bbase = xBase + ic * HW + n0
            for j in 0..<4: acc[j] += w * xp[bbase + j]
          let cbase = oBase + oc * HW + n0
          for j in 0..<4: outp[cbase + j] = epiVal(acc[j], cbase + j, ACT, ADD, lo, hi, sp)
          inc oc
        n0 += 4
      # remaining columns (1..3): scalar, with 4 output rows x 4-way K
      # unrolling so 16 independent FMA chains hide the scalar pipeline latency
      while n0 < HW:
        var oc = ocStart
        while oc + MR <= ocEnd:
          let wBase = oc * IC
          var s: array[MR * 4, T]
          for i in 0..<MR * 4: s[i] = T(0)
          var ic = 0
          while ic + 4 <= IC:
            let x0 = xp[xBase + ic * HW + n0]
            let x1 = xp[xBase + (ic + 1) * HW + n0]
            let x2 = xp[xBase + (ic + 2) * HW + n0]
            let x3 = xp[xBase + (ic + 3) * HW + n0]
            for r in 0..<MR:
              let wr = wBase + r * IC + ic
              s[r * 4] += wp[wr] * x0
              s[r * 4 + 1] += wp[wr + 1] * x1
              s[r * 4 + 2] += wp[wr + 2] * x2
              s[r * 4 + 3] += wp[wr + 3] * x3
            ic += 4
          while ic < IC:
            let xv = xp[xBase + ic * HW + n0]
            for r in 0..<MR: s[r * 4] += wp[wBase + r * IC + ic] * xv
            inc ic
          let cbase = oBase + oc * HW + n0
          for r in 0..<MR:
            let b = if bp != nil: bp[oc + r] else: T(0)
            outp[cbase + r * HW] = epiVal(b + ((s[r * 4] + s[r * 4 + 1]) + (s[r * 4 + 2] + s[r * 4 + 3])), cbase + r * HW, ACT, ADD, lo, hi, sp)
          oc += MR
        while oc < ocEnd:
          let wBase = oc * IC
          var s0 = T(0); var s1 = T(0); var s2 = T(0); var s3 = T(0)
          var ic = 0
          while ic + 4 <= IC:
            s0 += wp[wBase + ic] * xp[xBase + ic * HW + n0]
            s1 += wp[wBase + ic + 1] * xp[xBase + (ic + 1) * HW + n0]
            s2 += wp[wBase + ic + 2] * xp[xBase + (ic + 2) * HW + n0]
            s3 += wp[wBase + ic + 3] * xp[xBase + (ic + 3) * HW + n0]
            ic += 4
          while ic < IC:
            s0 += wp[wBase + ic] * xp[xBase + ic * HW + n0]
            inc ic
          let b = if bp != nil: bp[oc] else: T(0)
          outp[oBase + oc * HW + n0] = epiVal(b + ((s0 + s1) + (s2 + s3)), oBase + oc * HW + n0, ACT, ADD, lo, hi, sp)
          inc oc
        inc n0

proc conv1x1Range[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                     N, IC, OC, HW, ocStart, ocEnd: int,
                     tileStart, tileEnd: int, doTail: bool, lo, hi: T) =
  conv1x1RangeBody[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, ocStart, ocEnd, tileStart, tileEnd, doTail, lo, hi)

when x86simd.x86TargetSupported:
  proc conv1x1RangeAvx2[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                       N, IC, OC, HW, ocStart, ocEnd: int,
                       tileStart, tileEnd: int, doTail: bool, lo, hi: T) {.
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#",
      noinline, gcsafe.} =
    conv1x1RangeBody[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, ocStart, ocEnd, tileStart, tileEnd, doTail, lo, hi)

  proc conv1x1RangeAvx512[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                         N, IC, OC, HW, ocStart, ocEnd: int,
                         tileStart, tileEnd: int, doTail: bool, lo, hi: T) {.
      codegenDecl: "__attribute__((target(\"avx512f,fma\"))) $# $#$#",
      noinline, gcsafe.} =
    conv1x1RangeBody[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, ocStart, ocEnd, tileStart, tileEnd, doTail, lo, hi)

proc conv1x1RangeDispatch[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                         N, IC, OC, HW, ocStart, ocEnd: int,
                         tileStart, tileEnd: int, doTail: bool, lo, hi: T) {.gcsafe.} =
  when x86simd.x86TargetSupported:
    case x86simd.x86SimdLevel()
    of 3: conv1x1RangeAvx512[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, ocStart, ocEnd, tileStart, tileEnd, doTail, lo, hi)
    of 2: conv1x1RangeAvx2[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, ocStart, ocEnd, tileStart, tileEnd, doTail, lo, hi)
    else: conv1x1Range[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, ocStart, ocEnd, tileStart, tileEnd, doTail, lo, hi)
  else:
    conv1x1Range[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, ocStart, ocEnd, tileStart, tileEnd, doTail, lo, hi)

type
  Conv1x1Task[T] = object
    xp, wp, bp, outp, sp: ptr UncheckedArray[T]
    N, IC, OC, HW: int
    lo, hi: T
    splitSpatial: bool

proc conv1x1Chunk[T; ACT: static int; ADD: static bool](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let t = cast[ptr Conv1x1Task[T]](arg)
  if t.splitSpatial:
    let fullTiles = t.HW div c1x1NR
    let t0 = (chunk * fullTiles) div nChunks
    let t1 = ((chunk + 1) * fullTiles) div nChunks
    if t1 <= t0: return
    conv1x1RangeDispatch[T, ACT, ADD](t.xp, t.wp, t.bp, t.outp, t.sp, t.N, t.IC, t.OC, t.HW,
                    0, t.OC, t0, t1, t1 == fullTiles, t.lo, t.hi)
  else:
    let blocks = (t.OC + c1x1MR - 1) div c1x1MR
    let b0 = (chunk * blocks) div nChunks
    let b1 = ((chunk + 1) * blocks) div nChunks
    if b1 <= b0: return
    let ocEnd = min(t.OC, b1 * c1x1MR)
    conv1x1RangeDispatch[T, ACT, ADD](t.xp, t.wp, t.bp, t.outp, t.sp, t.N, t.IC, t.OC, t.HW,
                    b0 * c1x1MR, ocEnd, 0, t.HW div c1x1NR, true, t.lo, t.hi)

proc conv1x1Launch[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                      N, IC, OC, HW: int, lo, hi: T) =
  let nt = threadCount()
  let work = int64(N) * int64(OC) * int64(IC) * int64(HW)
  if nt > 1 and work >= 500_000:
    let fullTiles = HW div c1x1NR
    # Splitting the spatial tiles keeps weights streaming per tile and avoids
    # every thread re-reading the whole input; it is preferred whenever there
    # are enough tiles. Small spatial maps fall back to splitting output rows.
    let splitSpatial = fullTiles >= 2 * nt and fullTiles >= 4
    var nChunks = 0
    if splitSpatial:
      nChunks = min(fullTiles, nt * ChunkMult)
    else:
      let blocks = (OC + c1x1MR - 1) div c1x1MR
      if blocks >= 2: nChunks = min(blocks, nt * ChunkMult)
    if nChunks >= 2:
      var task = Conv1x1Task[T](xp: xp, wp: wp, bp: bp, outp: outp, sp: sp,
                                N: N, IC: IC, OC: OC, HW: HW,
                                lo: lo, hi: hi,
                                splitSpatial: splitSpatial)
      parallelFor(nChunks, conv1x1Chunk[T, ACT, ADD], addr task)
    else:
      conv1x1RangeDispatch[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, 0, OC,
                      0, fullTiles, true, lo, hi)
  else:
    conv1x1RangeDispatch[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, OC, HW, 0, OC,
                    0, HW div c1x1NR, true, lo, hi)

proc gemv1x1Range[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                     IC, OC, ocStart, ocEnd: int, lo, hi: T) =
  ## 1x1 convolution on a 1x1 spatial map is a matrix-vector product along OC.
  ## Vectorize along IC with four independent 4-lane accumulators (16 vector
  ## FMAs in flight per 16 K values) and reduce horizontally once per channel.
  for oc in ocStart..<ocEnd:
    let wBase = oc * IC
    var v0 = [T(0), T(0), T(0), T(0)]
    var v1 = [T(0), T(0), T(0), T(0)]
    var v2 = [T(0), T(0), T(0), T(0)]
    var v3 = [T(0), T(0), T(0), T(0)]
    var ic = 0
    while ic + 16 <= IC:
      for j in 0..<4:
        v0[j] += wp[wBase + ic + j] * xp[ic + j]
        v1[j] += wp[wBase + ic + 4 + j] * xp[ic + 4 + j]
        v2[j] += wp[wBase + ic + 8 + j] * xp[ic + 8 + j]
        v3[j] += wp[wBase + ic + 12 + j] * xp[ic + 12 + j]
      ic += 16
    while ic + 4 <= IC:
      for j in 0..<4:
        v0[j] += wp[wBase + ic + j] * xp[ic + j]
      ic += 4
    var s = T(0)
    for j in 0..<4: s += (v0[j] + v1[j]) + (v2[j] + v3[j])
    while ic < IC:
      s += wp[wBase + ic] * xp[ic]
      inc ic
    if bp != nil: s += bp[oc]
    let idx = oc
    outp[idx] = epiVal(s, idx, ACT, ADD, lo, hi, sp)

type
  Gemv1x1Task[T] = object
    xp, wp, bp, outp, sp: ptr UncheckedArray[T]
    IC, OC: int
    lo, hi: T

proc gemv1x1Chunk[T; ACT: static int; ADD: static bool](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let t = cast[ptr Gemv1x1Task[T]](arg)
  let o0 = (chunk * t.OC) div nChunks
  let o1 = ((chunk + 1) * t.OC) div nChunks
  if o1 <= o0: return
  gemv1x1Range[T, ACT, ADD](t.xp, t.wp, t.bp, t.outp, t.sp, t.IC, t.OC, o0, o1, t.lo, t.hi)

proc gemv1x1Kernel[T](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                      IC, OC: int, act: int, add: bool, lo, hi: T) =
  template launch(T, A, B) =
    let work = int64(IC) * int64(OC)
    if threadCount() > 1 and work >= 200_000 and OC >= 8:
      let nChunks = min(max(1, OC div 8), threadCount() * ChunkMult)
      var task = Gemv1x1Task[T](xp: xp, wp: wp, bp: bp, outp: outp, sp: sp,
                                IC: IC, OC: OC, lo: lo, hi: hi)
      parallelFor(nChunks, gemv1x1Chunk[T, A, B], addr task)
    else:
      gemv1x1Range[T, A, B](xp, wp, bp, outp, sp, IC, OC, 0, OC, lo, hi)
  if add:
    case act
    of 1: launch(T, 1, true)
    of 2: launch(T, 2, true)
    else: launch(T, 0, true)
  else:
    case act
    of 1: launch(T, 1, false)
    of 2: launch(T, 2, false)
    else: launch(T, 0, false)

when not defined(tractNoConvBlas) and not defined(tractNoBlas):
  type SysConv1x1Job = object
    xp, wp, bp, outp, sp: ptr UncheckedArray[float32]
    N, IC, OC, HW: int
    lo, hi: float32

  proc sysConvEpiBlock[ACT: static int; ADD: static bool](
      outp, bp, sp: ptr UncheckedArray[float32],
      OC, HW, r0, r1: int, lo, hi: float32) {.gcsafe.} =
    if ACT == 0 and not ADD and bp == nil: return
    for row in r0 ..< r1:
      let b = if bp != nil: bp[row mod OC] else: 0.0'f32
      let base = row * HW
      for i in 0 ..< HW:
        let v = outp[base + i] + b
        outp[base + i] = epiVal(v, base + i, ACT, ADD, lo, hi, sp)

  proc sysConv1x1Slice[ACT: static int; ADD: static bool](
      arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr SysConv1x1Job](arg)
    sysblas.sysBlasWorkerSingleThread()
    let totalRows = j.N * j.OC
    let rowBlocks = (totalRows + 15) div 16
    let r0 = ((chunk * rowBlocks) div nChunks) * 16
    let r1 = min(totalRows, ((chunk + 1) * rowBlocks) div nChunks * 16)
    if r1 <= r0: return
    var r = r0
    while r < r1:
      let n = r div j.OC
      let nEnd = min(r1, (n + 1) * j.OC)
      let oc0 = r - n * j.OC
      let m = nEnd - r
      sysblas.sysSgemmRowMajorLd(m, j.HW, j.IC,
        addr j.wp[oc0 * j.IC], addr j.xp[n * j.IC * j.HW], addr j.outp[r * j.HW],
        j.IC, j.HW, j.HW, false, false, 1.0'f32, 0.0'f32)
      r = nEnd
    sysConvEpiBlock[ACT, ADD](j.outp, j.bp, j.sp, j.OC, j.HW, r0, r1, j.lo, j.hi)

  proc sysConvEpiColsBand[ACT: static int; ADD: static bool](
      j: ptr SysConv1x1Job, c0, c1: int) {.gcsafe.} =
    if ACT == 0 and not ADD and j.bp == nil: return
    for n in 0 ..< j.N:
      for oc in 0 ..< j.OC:
        let b = if j.bp != nil: j.bp[oc] else: 0.0'f32
        let base = (n * j.OC + oc) * j.HW
        for i in c0 ..< c1:
          let v = j.outp[base + i] + b
          j.outp[base + i] = epiVal(v, base + i, ACT, ADD, j.lo, j.hi, j.sp)

  proc sysConv1x1SliceCols[ACT: static int; ADD: static bool](
      arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr SysConv1x1Job](arg)
    sysblas.sysBlasWorkerSingleThread()
    let colBlocks = (j.HW + 15) div 16
    let c0 = ((chunk * colBlocks) div nChunks) * 16
    let c1 = min(j.HW, ((chunk + 1) * colBlocks) div nChunks * 16)
    if c1 <= c0: return
    for n in 0 ..< j.N:
      sysblas.sysSgemmRowMajorLd(j.OC, c1 - c0, j.IC,
        unsafeAddr j.wp[0], addr j.xp[n * j.IC * j.HW + c0],
        addr j.outp[n * j.OC * j.HW + c0], j.IC, j.HW, j.HW,
        false, false, 1.0'f32, 0.0'f32)
    sysConvEpiColsBand[ACT, ADD](j, c0, c1)

  proc sysConv1x1Dispatch(xp, wp, bp, outp, sp: ptr UncheckedArray[float32],
                          N, IC, OC, HW: int, act: int, add: bool,
                          lo, hi: float32): bool =
    if not systemBlasAvailable() or N <= 0 or OC <= 0 or IC <= 0 or HW <= 0:
      return false
    let work = int64(N) * int64(OC) * int64(IC) * int64(HW)
    if work < 65_536: return false
    let nt = threadCount()
    let totalRows = N * OC
    let colBlocks = (HW + 15) div 16
    let rowBlocks = (totalRows + 15) div 16
    let canSplitCols = HW >= 256 and colBlocks >= nt
    # On macOS our custom 4x16 conv kernel beats outer-parallel BLAS slices on
    # multi-core runs, whereas single-threaded BLAS wins for main-thread slices
    # and single-threaded runs. On other POSIX platforms outer-parallel OpenBLAS
    # is used whenever threading control is available.
    when defined(macosx):
      if nt > 1 and work >= 500_000: return false
      let canParallel = false
    else:
      let canParallel = nt > 1 and sysblas.sysBlasHasThreadControl() and work >= 262_144 and
                        (if canSplitCols: colBlocks >= nt else: rowBlocks >= nt)
    template runSlice(A: static int, D: static bool) =
      if canParallel:
        var j = SysConv1x1Job(xp: xp, wp: wp, bp: bp, outp: outp, sp: sp,
                              N: N, IC: IC, OC: OC, HW: HW, lo: lo, hi: hi)
        let tok = sysblas.sysBlasBeginParallel()
        if canSplitCols:
          parallelFor(min(colBlocks, nt * 4), sysConv1x1SliceCols[A, D], addr j)
        else:
          parallelFor(min(rowBlocks, nt * 4), sysConv1x1Slice[A, D], addr j)
        sysblas.sysBlasEndParallel(tok)
        return true
      else:
        let tok = sysblas.sysBlasBeginParallel()
        for n in 0 ..< N:
          sysblas.sysSgemmRowMajor(OC, HW, IC, unsafeAddr wp[0],
            addr xp[n * IC * HW], addr outp[n * OC * HW], false, false, 1.0'f32, 0.0'f32)
        sysConvEpiBlock[A, D](outp, bp, sp, OC, HW, 0, totalRows, lo, hi)
        sysblas.sysBlasEndParallel(tok)
        return true
    if add:
      case act
      of 1: runSlice(1, true)
      of 2: runSlice(2, true)
      else: runSlice(0, true)
    else:
      case act
      of 1: runSlice(1, false)
      of 2: runSlice(2, false)
      else: runSlice(0, false)

proc conv1x1Kernel[T](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                      N, IC, OC, HW: int, act: int, add: bool, lo, hi: T) =
  var handled = false
  when defined(macosx) and not defined(tractNoAmx):
    when T is float32:
      # Narrow-IC 1x1 convs run faster on the fused 4x16 NEON kernel than on
      # AMX cblas_sgemm plus its separate epilogue pass.
      if not (IC <= 32 and HW >= 256):
        amx1x1Dispatch(xp, wp, bp, outp, sp, N, IC, OC, HW, act, add, lo, hi)
        handled = true
  else:
    when not defined(tractNoConvBlas) and not defined(tractNoBlas):
      when T is float32:
        handled = sysConv1x1Dispatch(xp, wp, bp, outp, sp, N, IC, OC, HW, act, add, lo, hi)
  if not handled:
    if HW == 1:
      # For N > 1 batches with HW == 1, channels of batch n are contiguous in xp
      # (stride IC per batch row) and weights repeat; handle general N via the
      # GEMV path per batch (fast path for the common N == 1).
      if N == 1:
        gemv1x1Kernel[T](xp, wp, bp, outp, sp, IC, OC, act, add, lo, hi)
        return
    if add:
      case act
      of 1: conv1x1Launch[T, 1, true](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      of 2: conv1x1Launch[T, 2, true](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      else: conv1x1Launch[T, 0, true](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
    else:
      case act
      of 1: conv1x1Launch[T, 1, false](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      of 2: conv1x1Launch[T, 2, false](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      else: conv1x1Launch[T, 0, false](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)

proc conv3x3Range[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                     N, IC, IH, IW, OC, OH, OW: int,
                     sh, sw, pbH, pbW, ocStart, ocEnd: int, lo, hi: T) =
  ## Output-stationary 3x3 convolution (group 1, dilation 1). Interior
  ## columns are computed branch-free straight into a register accumulator
  ## (contiguous for stride 1, so the loop vectorizes); border pixels use a
  ## bounds-checked scalar path.
  let inPlane = IH * IW
  let outPlane = OH * OW
  var owLo = 0
  if pbW > 0: owLo = (pbW + sw - 1) div sw
  var owHi = OW
  let maxOw = (IW - 3 + pbW) div sw
  if maxOw + 1 < owHi: owHi = maxOw + 1
  for n in 0..<N:
    for oc in ocStart..<ocEnd:
      let wOCBase = oc * IC * 9
      let oPlaneBase = (n * OC + oc) * outPlane
      let b = if bp != nil: bp[oc] else: T(0)
      for oh in 0..<OH:
        let outRow = oPlaneBase + oh * OW
        let ih0 = oh * sh - pbH
        template scalarPixel(owExpr: int): T =
          block:
            var acc = b
            let iw0 = owExpr * sw - pbW
            for kh in 0..<3:
              let ih = ih0 + kh
              if ih >= 0 and ih < IH:
                for ic in 0..<IC:
                  let xr = (n * IC + ic) * inPlane + ih * IW
                  let wr = wOCBase + ic * 9 + kh * 3
                  for kw in 0..<3:
                    let iw = iw0 + kw
                    if iw >= 0 and iw < IW:
                      acc += wp[wr + kw] * xp[xr + iw]
            epiVal(acc, outRow + owExpr, ACT, ADD, lo, hi, sp)
        if ih0 >= 0 and ih0 + 2 < IH and owLo < owHi:
          for ow in 0..<owLo:
            outp[outRow + ow] = scalarPixel(ow)
          for ow in owLo..<owHi:
            var acc = b
            let iw0 = ow * sw - pbW
            for ic in 0..<IC:
              let xBase = (n * IC + ic) * inPlane
              let wr0 = wOCBase + ic * 9
              for kh in 0..<3:
                let xrow = xBase + (ih0 + kh) * IW + iw0
                let wr = wr0 + kh * 3
                acc += wp[wr] * xp[xrow] + wp[wr + 1] * xp[xrow + 1] +
                       wp[wr + 2] * xp[xrow + 2]
            outp[outRow + ow] = epiVal(acc, outRow + ow, ACT, ADD, lo, hi, sp)
          for ow in owHi..<OW:
            outp[outRow + ow] = scalarPixel(ow)
        else:
          for ow in 0..<OW:
            outp[outRow + ow] = scalarPixel(ow)

type
  Conv3x3Task[T] = object
    xp, wp, bp, outp, sp: ptr UncheckedArray[T]
    N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW: int
    lo, hi: T

proc conv3x3Chunk[T; ACT: static int; ADD: static bool](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let t = cast[ptr Conv3x3Task[T]](arg)
  let o0 = (chunk * t.OC) div nChunks
  let o1 = ((chunk + 1) * t.OC) div nChunks
  if o1 <= o0: return
  conv3x3Range[T, ACT, ADD](t.xp, t.wp, t.bp, t.outp, t.sp, t.N, t.IC, t.IH, t.IW, t.OC,
                  t.OH, t.OW, t.sh, t.sw, t.pbH, t.pbW, o0, o1, t.lo, t.hi)

proc conv3x3Launch[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                      N, IC, IH, IW, OC, OH, OW: int,
                      sh, sw, pbH, pbW: int, lo, hi: T) =
  let nt = threadCount()
  let work = int64(N) * int64(OC) * int64(IC) * int64(OH) * int64(OW) * 9
  if nt > 1 and work >= 1_000_000 and OC >= 2:
    let nChunks = min(OC, nt * ChunkMult)
    var task = Conv3x3Task[T](xp: xp, wp: wp, bp: bp, outp: outp, sp: sp,
                              N: N, IC: IC, IH: IH, IW: IW, OC: OC, OH: OH,
                              OW: OW, sh: sh, sw: sw, pbH: pbH, pbW: pbW,
                              lo: lo, hi: hi)
    parallelFor(nChunks, conv3x3Chunk[T, ACT, ADD], addr task)
  else:
    conv3x3Range[T, ACT, ADD](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW,
                    sh, sw, pbH, pbW, 0, OC, lo, hi)

proc conv3x3Kernel[T](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                      N, IC, IH, IW, OC, OH, OW: int,
                      sh, sw, pbH, pbW: int, act: int, add: bool, lo, hi: T) =
  if add:
    case act
    of 1: conv3x3Launch[T, 1, true](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW, lo, hi)
    of 2: conv3x3Launch[T, 2, true](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW, lo, hi)
    else: conv3x3Launch[T, 0, true](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW, lo, hi)
  else:
    case act
    of 1: conv3x3Launch[T, 1, false](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW, lo, hi)
    of 2: conv3x3Launch[T, 2, false](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW, lo, hi)
    else: conv3x3Launch[T, 0, false](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW, lo, hi)

template conv3x3DepthwiseRangeBody[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                              N, C, IH, IW, OH, OW: int,
                              sh, sw, pbH, pbW, pStart, pEnd: int, lo, hi: T) {.dirty.} =
  ## Output-stationary depthwise 3x3 convolution (group == in == out
  ## channels, dilation 1).
  if sh == 1 and sw == 1 and pbH == 1 and pbW == 1 and OH == IH and OW == IW and
     IH >= 2 and IW >= 2:
    # Common case (stride 1, zero-padding 1 on every side): fully branch-free
    # kernel. Interior columns run a vectorizable 9-tap loop with three
    # independent row accumulators; border rows/columns have explicit formula
    # forms so no per-pixel bounds checks are needed.
    let plane = IH * IW
    for p in pStart..<pEnd:
      let c = p mod C
      let wBase = c * 9
      let w00 = wp[wBase]; let w01 = wp[wBase + 1]; let w02 = wp[wBase + 2]
      let w10 = wp[wBase + 3]; let w11 = wp[wBase + 4]; let w12 = wp[wBase + 5]
      let w20 = wp[wBase + 6]; let w21 = wp[wBase + 7]; let w22 = wp[wBase + 8]
      let xPlane = p * plane
      let oPlane = p * plane
      let b = if bp != nil: bp[c] else: T(0)
      # top row: kh=0 is padding, rows 0 and 1 contribute with kh=1, kh=2
      let t0 = xPlane
      let t1 = xPlane + IW
      let topRow = oPlane
      outp[topRow] = epiVal(b + w11*xp[t0] + w12*xp[t0 + 1] +
                            w21*xp[t1] + w22*xp[t1 + 1], topRow, ACT, ADD, lo, hi, sp)
      for ow in 1..<IW - 1:
        let s0 = w10*xp[t0 + ow - 1] + w11*xp[t0 + ow] + w12*xp[t0 + ow + 1]
        let s1 = w20*xp[t1 + ow - 1] + w21*xp[t1 + ow] + w22*xp[t1 + ow + 1]
        outp[topRow + ow] = epiVal((b + s0) + s1, topRow + ow, ACT, ADD, lo, hi, sp)
      outp[topRow + IW - 1] = epiVal(b + w10*xp[t0 + IW - 2] + w11*xp[t0 + IW - 1] +
                                     w20*xp[t1 + IW - 2] + w21*xp[t1 + IW - 1],
                                     topRow + IW - 1, ACT, ADD, lo, hi, sp)
      # interior rows
      for oh in 1..<IH - 1:
        let outRow = oPlane + oh * IW
        let ra = xPlane + (oh - 1) * IW
        let rb = ra + IW
        let rc = rb + IW
        outp[outRow] = epiVal(b + w01*xp[ra] + w02*xp[ra + 1] +
                              w11*xp[rb] + w12*xp[rb + 1] +
                              w21*xp[rc] + w22*xp[rc + 1],
                              outRow, ACT, ADD, lo, hi, sp)
        for ow in 1..<IW - 1:
          let s0 = w00*xp[ra + ow - 1] + w01*xp[ra + ow] + w02*xp[ra + ow + 1]
          let s1 = w10*xp[rb + ow - 1] + w11*xp[rb + ow] + w12*xp[rb + ow + 1]
          let s2 = w20*xp[rc + ow - 1] + w21*xp[rc + ow] + w22*xp[rc + ow + 1]
          outp[outRow + ow] = epiVal((b + s0) + (s1 + s2), outRow + ow, ACT, ADD, lo, hi, sp)
        outp[outRow + IW - 1] = epiVal(b + w00*xp[ra + IW - 2] + w01*xp[ra + IW - 1] +
                                       w10*xp[rb + IW - 2] + w11*xp[rb + IW - 1] +
                                       w20*xp[rc + IW - 2] + w21*xp[rc + IW - 1],
                                       outRow + IW - 1, ACT, ADD, lo, hi, sp)
      # bottom row: kh=2 is padding, rows IH-2 and IH-1 contribute
      let b0 = xPlane + (IH - 2) * IW
      let b1 = b0 + IW
      let botRow = oPlane + (IH - 1) * IW
      outp[botRow] = epiVal(b + w01*xp[b0] + w02*xp[b0 + 1] +
                            w11*xp[b1] + w12*xp[b1 + 1], botRow, ACT, ADD, lo, hi, sp)
      for ow in 1..<IW - 1:
        let s0 = w00*xp[b0 + ow - 1] + w01*xp[b0 + ow] + w02*xp[b0 + ow + 1]
        let s1 = w10*xp[b1 + ow - 1] + w11*xp[b1 + ow] + w12*xp[b1 + ow + 1]
        outp[botRow + ow] = epiVal((b + s0) + s1, botRow + ow, ACT, ADD, lo, hi, sp)
      outp[botRow + IW - 1] = epiVal(b + w00*xp[b0 + IW - 2] + w01*xp[b0 + IW - 1] +
                                     w10*xp[b1 + IW - 2] + w11*xp[b1 + IW - 1],
                                     botRow + IW - 1, ACT, ADD, lo, hi, sp)
    return
  if sh == 2 and sw == 2 and pbH == 1 and pbW == 1 and IH >= 3 and IW >= 3:
    # Stride-2, pad-1 specialization: keeping the stride (2) and padding (1)
    # as compile-time constants lets LLVM vectorize the interior loop with
    # interleaved `ld2` loads instead of scalar strided loads. Only the top
    # row (and possibly the bottom row) and the outermost columns use the
    # bounds-checked scalar helper.
    let plane = IH * IW
    let outPlaneSize = OH * OW
    let ohLoV = 1
    var ohHiV = IH div 2
    if ohHiV > OH: ohHiV = OH
    let owLo = 1
    var owHi = IW div 2
    if owHi > OW: owHi = OW
    for p in pStart..<pEnd:
      let c = p mod C
      let wBase = c * 9
      let w00 = wp[wBase]; let w01 = wp[wBase + 1]; let w02 = wp[wBase + 2]
      let w10 = wp[wBase + 3]; let w11 = wp[wBase + 4]; let w12 = wp[wBase + 5]
      let w20 = wp[wBase + 6]; let w21 = wp[wBase + 7]; let w22 = wp[wBase + 8]
      let xPlane = p * plane
      let oBase = p * outPlaneSize
      let b = if bp != nil: bp[c] else: T(0)
      template s2Border(ohExpr, owExpr: int): T =
        block:
          var acc = b
          let ihBase = ohExpr * 2 - 1
          let iwBase = owExpr * 2 - 1
          for kh in 0..<3:
            let ih = ihBase + kh
            if ih >= 0 and ih < IH:
              let xr = xPlane + ih * IW
              for kw in 0..<3:
                let iw = iwBase + kw
                if iw >= 0 and iw < IW:
                  acc += wp[wBase + kh * 3 + kw] * xp[xr + iw]
          epiVal(acc, oBase + ohExpr * OW + owExpr, ACT, ADD, lo, hi, sp)
      for oh in 0..<OH:
        let outRow = oBase + oh * OW
        if oh >= ohLoV and oh < ohHiV:
          for ow in 0..<owLo:
            outp[outRow + ow] = s2Border(oh, ow)
          let r0 = xPlane + (oh * 2 - 1) * IW
          let r1 = r0 + IW
          let r2 = r1 + IW
          for ow in owLo..<owHi:
            let iw0 = ow * 2 - 1
            let s0 = w00 * xp[r0 + iw0] + w01 * xp[r0 + iw0 + 1] + w02 * xp[r0 + iw0 + 2]
            let s1 = w10 * xp[r1 + iw0] + w11 * xp[r1 + iw0 + 1] + w12 * xp[r1 + iw0 + 2]
            let s2 = w20 * xp[r2 + iw0] + w21 * xp[r2 + iw0 + 1] + w22 * xp[r2 + iw0 + 2]
            outp[outRow + ow] = epiVal((b + s0) + (s1 + s2), outRow + ow, ACT, ADD, lo, hi, sp)
          for ow in owHi..<OW:
            outp[outRow + ow] = s2Border(oh, ow)
        else:
          for ow in 0..<OW:
            outp[outRow + ow] = s2Border(oh, ow)
    return
  let inPlane = IH * IW
  let outPlane = OH * OW
  var owLo = 0
  if pbW > 0: owLo = (pbW + sw - 1) div sw
  var owHi = OW
  let maxOw = (IW - 3 + pbW) div sw
  if maxOw + 1 < owHi: owHi = maxOw + 1
  for p in pStart..<pEnd:
    let n = p div C
    let c = p - n * C
    let wBase = c * 9
    let w00 = wp[wBase]; let w01 = wp[wBase + 1]; let w02 = wp[wBase + 2]
    let w10 = wp[wBase + 3]; let w11 = wp[wBase + 4]; let w12 = wp[wBase + 5]
    let w20 = wp[wBase + 6]; let w21 = wp[wBase + 7]; let w22 = wp[wBase + 8]
    let xPlane = (n * C + c) * inPlane
    let oPlane = (n * C + c) * outPlane
    let b = if bp != nil: bp[c] else: T(0)
    for oh in 0..<OH:
      let outRow = oPlane + oh * OW
      let ih0 = oh * sh - pbH
      template scalarPixel(owExpr: int): T =
        block:
          var acc = b
          let iw0 = owExpr * sw - pbW
          for kh in 0..<3:
            let ih = ih0 + kh
            if ih >= 0 and ih < IH:
              let xr = xPlane + ih * IW
              for kw in 0..<3:
                let iw = iw0 + kw
                if iw >= 0 and iw < IW:
                  acc += wp[wBase + kh * 3 + kw] * xp[xr + iw]
          epiVal(acc, outRow + owExpr, ACT, ADD, lo, hi, sp)
      if ih0 >= 0 and ih0 + 2 < IH and owLo < owHi:
        for ow in 0..<owLo:
          outp[outRow + ow] = scalarPixel(ow)
        let r0 = xPlane + ih0 * IW
        let r1 = r0 + IW
        let r2 = r1 + IW
        for ow in owLo..<owHi:
          let iw0 = ow * sw - pbW
          let s0 = w00 * xp[r0 + iw0] + w01 * xp[r0 + iw0 + 1] + w02 * xp[r0 + iw0 + 2]
          let s1 = w10 * xp[r1 + iw0] + w11 * xp[r1 + iw0 + 1] + w12 * xp[r1 + iw0 + 2]
          let s2 = w20 * xp[r2 + iw0] + w21 * xp[r2 + iw0 + 1] + w22 * xp[r2 + iw0 + 2]
          outp[outRow + ow] = epiVal((b + s0) + (s1 + s2), outRow + ow, ACT, ADD, lo, hi, sp)
        for ow in owHi..<OW:
          outp[outRow + ow] = scalarPixel(ow)
      else:
        for ow in 0..<OW:
          outp[outRow + ow] = scalarPixel(ow)

proc conv3x3DepthwiseRangeBase[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                              N, C, IH, IW, OH, OW: int,
                              sh, sw, pbH, pbW, pStart, pEnd: int, lo, hi: T) =
  conv3x3DepthwiseRangeBody[T, ACT, ADD](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW,
                                        sh, sw, pbH, pbW, pStart, pEnd, lo, hi)

when x86TargetSupported:
  proc conv3x3DepthwiseRangeAvx2[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                              N, C, IH, IW, OH, OW: int,
                              sh, sw, pbH, pbW, pStart, pEnd: int, lo, hi: T) {.
      codegenDecl: "__attribute__((target(\"avx2,fma\"))) $# $#$#",
      noinline, gcsafe.} =
    conv3x3DepthwiseRangeBody[T, ACT, ADD](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW,
                                          sh, sw, pbH, pbW, pStart, pEnd, lo, hi)

proc conv3x3DepthwiseRange[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                              N, C, IH, IW, OH, OW: int,
                              sh, sw, pbH, pbW, pStart, pEnd: int, lo, hi: T) =
  when x86TargetSupported and T is float32:
    if x86SimdLevel() >= 2:
      conv3x3DepthwiseRangeAvx2[T, ACT, ADD](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW,
                                            sh, sw, pbH, pbW, pStart, pEnd, lo, hi)
      return
  conv3x3DepthwiseRangeBase[T, ACT, ADD](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW,
                                        sh, sw, pbH, pbW, pStart, pEnd, lo, hi)

type
  ConvDx3Task[T] = object
    xp, wp, bp, outp, sp: ptr UncheckedArray[T]
    N, C, IH, IW, OH, OW, sh, sw, pbH, pbW: int
    lo, hi: T

proc conv3x3DepthwiseChunk[T; ACT: static int; ADD: static bool](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let t = cast[ptr ConvDx3Task[T]](arg)
  let total = t.N * t.C
  let p0 = (chunk * total) div nChunks
  let p1 = ((chunk + 1) * total) div nChunks
  if p1 <= p0: return
  conv3x3DepthwiseRange[T, ACT, ADD](t.xp, t.wp, t.bp, t.outp, t.sp, t.N, t.C, t.IH, t.IW,
                           t.OH, t.OW, t.sh, t.sw, t.pbH, t.pbW, p0, p1, t.lo, t.hi)

proc conv3x3DepthwiseLaunch[T; ACT: static int; ADD: static bool](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                               N, C, IH, IW, OH, OW: int,
                               sh, sw, pbH, pbW: int, lo, hi: T) =
  let nt = threadCount()
  let outputs = int64(N) * int64(C) * int64(OH) * int64(OW)
  let total = N * C
  if nt > 1 and outputs >= 24_000 and total >= 2:
    let nChunks = min(total, nt * ChunkMult)
    var task = ConvDx3Task[T](xp: xp, wp: wp, bp: bp, outp: outp, sp: sp,
                              N: N, C: C, IH: IH, IW: IW, OH: OH, OW: OW,
                              sh: sh, sw: sw, pbH: pbH, pbW: pbW,
                              lo: lo, hi: hi)
    parallelFor(nChunks, conv3x3DepthwiseChunk[T, ACT, ADD], addr task)
  else:
    conv3x3DepthwiseRange[T, ACT, ADD](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW,
                             sh, sw, pbH, pbW, 0, total, lo, hi)

proc conv3x3DepthwiseKernel[T](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                               N, C, IH, IW, OH, OW: int,
                               sh, sw, pbH, pbW: int, act: int, add: bool, lo, hi: T) =
  if add:
    case act
    of 1: conv3x3DepthwiseLaunch[T, 1, true](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW, sh, sw, pbH, pbW, lo, hi)
    of 2: conv3x3DepthwiseLaunch[T, 2, true](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW, sh, sw, pbH, pbW, lo, hi)
    else: conv3x3DepthwiseLaunch[T, 0, true](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW, sh, sw, pbH, pbW, lo, hi)
  else:
    case act
    of 1: conv3x3DepthwiseLaunch[T, 1, false](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW, sh, sw, pbH, pbW, lo, hi)
    of 2: conv3x3DepthwiseLaunch[T, 2, false](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW, sh, sw, pbH, pbW, lo, hi)
    else: conv3x3DepthwiseLaunch[T, 0, false](xp, wp, bp, outp, sp, N, C, IH, IW, OH, OW, sh, sw, pbH, pbW, lo, hi)

# ---------------------------------------------------------------------------
# im2col + 1x1 GEMM for group-1 convolutions with non-trivial kernels/strides
# ---------------------------------------------------------------------------
# The direct scalar kernel is hard to vectorize for strided or marked
# non-1x1/3x3 layouts. Materialising the input patches into a [N, K, OH*OW]
# matrix (K = IC*KH*KW) and multiplying by the flattened [OC, K] weights with
# the 1x1 GEMM kernel reaches vector-FMA throughput and shares all epilogue
# fusion. A size cap keeps the temporary patch matrix bounded.

type
  Im2colTask[T] = object
    xp, cp: ptr UncheckedArray[T]
    N, IC, IH, IW, OH, OW, KH, KW, sh, sw, dh, dw, pbH, pbW: int

proc im2colRange[T](xp, cp: ptr UncheckedArray[T],
                    N, IC, IH, IW, OH, OW, KH, KW, sh, sw, dh, dw, pbH, pbW: int,
                    uStart, uEnd: int) =
  ## Fill one row of the [N, IC*KH*KW, OH*OW] patch matrix per
  ## (n, ic, kh, kw) unit. Every element of every row is written (valid taps
  ## copied from the input, out-of-bounds taps zeroed), so the buffer needs no
  ## prior zeroing and is touched exactly once.
  let outHW = OH * OW
  let kHW = KH * KW
  let K = IC * kHW
  let inHW = IH * IW
  for u in uStart..<uEnd:
    let kw = u mod KW
    let t = u div KW
    let kh = t mod KH
    let t2 = t div KH
    let ic = t2 mod IC
    let n = t2 div IC
    let ihOff = kh * dh - pbH
    let iwOff = kw * dw - pbW
    var ohStart = 0
    if ihOff < 0: ohStart = (-ihOff + sh - 1) div sh
    let maxOh = (IH - 1 - ihOff) div sh
    var ohEnd = OH
    if maxOh + 1 < ohEnd: ohEnd = maxOh + 1
    var owStart = 0
    if iwOff < 0: owStart = (-iwOff + sw - 1) div sw
    let maxOw = (IW - 1 - iwOff) div sw
    var owEnd = OW
    if maxOw + 1 < owEnd: owEnd = maxOw + 1
    if owStart > owEnd: owStart = owEnd
    let xPlane = (n * IC + ic) * inHW
    let kBase = (n * K + ic * kHW + kh * KW + kw) * outHW
    if ohStart >= ohEnd:
      for i in 0..<outHW: cp[kBase + i] = T(0)
      continue
    var oh = 0
    while oh < ohStart:
      let oRow = kBase + oh * OW
      for ow in 0..<OW: cp[oRow + ow] = T(0)
      inc oh
    if owStart >= owEnd:
      while oh < ohEnd:
        let oRow = kBase + oh * OW
        for ow in 0..<OW: cp[oRow + ow] = T(0)
        inc oh
    else:
      while oh < ohEnd:
        let xRow = xPlane + (oh * sh + ihOff) * IW + iwOff
        let oRow = kBase + oh * OW
        for ow in 0..<owStart: cp[oRow + ow] = T(0)
        if sw == 1:
          for ow in owStart..<owEnd:
            cp[oRow + ow] = xp[xRow + ow]
        else:
          for ow in owStart..<owEnd:
            cp[oRow + ow] = xp[xRow + ow * sw]
        for ow in owEnd..<OW: cp[oRow + ow] = T(0)
        inc oh
    while oh < OH:
      let oRow = kBase + oh * OW
      for ow in 0..<OW: cp[oRow + ow] = T(0)
      inc oh

proc im2colChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let t = cast[ptr Im2colTask[T]](arg)
  let units = t.N * t.IC * t.KH * t.KW
  let u0 = (chunk * units) div nChunks
  let u1 = ((chunk + 1) * units) div nChunks
  if u1 <= u0: return
  im2colRange[T](t.xp, t.cp, t.N, t.IC, t.IH, t.IW, t.OH, t.OW,
                 t.KH, t.KW, t.sh, t.sw, t.dh, t.dw, t.pbH, t.pbW, u0, u1)

var tlsIm2colRaw {.threadvar.}: pointer
var tlsIm2colRawCap {.threadvar.}: int

proc runIm2colGemm[T](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                      N, IC, IH, IW, OC, OH, OW: int,
                      KH, KW, sh, sw, dh, dw, pbH, pbW: int,
                      act: int, add: bool, lo, hi: T) =
  let kHW = KH * KW
  let K = IC * kHW
  let outHW = OH * OW
  let total = N * K * outHW
  # Reuse a bounded thread-local scratch buffer (up to ~32 MB) across conv calls
  # instead of allocating and dropping a fresh multi-MB seq per layer. Larger
  # one-off im2col matrices use a regular GC-managed seq freed at scope exit.
  const colReuseMaxBytes = 32 * 1024 * 1024
  let colBytes = total * sizeof(T)
  var bigColRaw: pointer = nil
  defer:
    if bigColRaw != nil: dealloc(bigColRaw)
  var cp: ptr UncheckedArray[T]
  if colBytes <= colReuseMaxBytes:
    if tlsIm2colRaw == nil or tlsIm2colRawCap < colBytes:
      if tlsIm2colRaw != nil: dealloc(tlsIm2colRaw)
      tlsIm2colRawCap = max(colBytes, 4096)
      tlsIm2colRaw = alloc(tlsIm2colRawCap)
    cp = cast[ptr UncheckedArray[T]](tlsIm2colRaw)
  else:
    bigColRaw = alloc(max(colBytes, 1))
    cp = cast[ptr UncheckedArray[T]](bigColRaw)
  let units = N * IC * kHW
  let nt = threadCount()
  if nt > 1 and total >= 150_000 and units >= 2:
    let nChunks = min(units, nt * ChunkMult)
    var task = Im2colTask[T](xp: xp, cp: cp, N: N, IC: IC, IH: IH, IW: IW,
                             OH: OH, OW: OW, KH: KH, KW: KW,
                             sh: sh, sw: sw, dh: dh, dw: dw, pbH: pbH, pbW: pbW)
    parallelFor(nChunks, im2colChunk[T], addr task)
  else:
    im2colRange[T](xp, cp, N, IC, IH, IW, OH, OW, KH, KW, sh, sw, dh, dw,
                   pbH, pbW, 0, units)
  conv1x1Kernel[T](cp, wp, bp, outp, sp, N, K, OC, outHW, act, add, lo, hi)

proc conv2dKernel[T](xp, wp, bp, outp, sp: ptr UncheckedArray[T],
                     xShape, wShape, outShape: seq[int], group: int,
                     padB, strides, dilations: seq[int],
                     act: int, add: bool, lo, hi: T) =
  let N = xShape[0]
  let IC = xShape[1]
  let IH = xShape[2]
  let IW = xShape[3]
  let OC = wShape[0]
  let KH = wShape[2]
  let KW = wShape[3]
  let OH = outShape[2]
  let OW = outShape[3]
  let sh = strides[0]
  let sw = strides[1]
  let dh = dilations[0]
  let dw = dilations[1]
  let pbH = padB[0]
  let pbW = padB[1]
  if group == 1 and KH == 1 and KW == 1 and sh == 1 and sw == 1 and
     dh == 1 and dw == 1 and pbH == 0 and pbW == 0:
    conv1x1Kernel[T](xp, wp, bp, outp, sp, N, IC, OC, OH * OW, act, add, lo, hi)
    return
  if group == 1:
    # im2col + 1x1 GEMM wins whenever the convolution is large enough to
    # amortize the patch matrix (typically 5-10x over the direct kernel) and
    # the temporary matrix stays bounded (<= 16M elements).
    let kElems = int64(IC) * int64(KH) * int64(KW)
    let colElems = int64(N) * kElems * int64(OH) * int64(OW)
    let macs = colElems * int64(OC)
    let is3x3Dil1 = KH == 3 and KW == 3 and dh == 1 and dw == 1
    # Height-1 2D convs come from 1D audio convolutions where OW (time) is large;
    # allow a bigger im2col budget so long sequences still use BLAS GEMM.
    let im2colCap = if KH == 1: 64_000_000 else: 16_000_000
    if colElems <= im2colCap and (macs >= 20_000 or (is3x3Dil1 and (sh > 1 or sw > 1))):
      runIm2colGemm[T](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW,
                       KH, KW, sh, sw, dh, dw, pbH, pbW, act, add, lo, hi)
      return
  if KH == 3 and KW == 3 and dh == 1 and dw == 1:
    if group == 1:
      conv3x3Kernel[T](xp, wp, bp, outp, sp, N, IC, IH, IW, OC, OH, OW, sh, sw, pbH, pbW, act, add, lo, hi)
      return
    elif group == IC and group == OC:
      conv3x3DepthwiseKernel[T](xp, wp, bp, outp, sp, N, IC, IH, IW, OH, OW, sh, sw, pbH, pbW, act, add, lo, hi)
      return
  let icPerGroup = IC div group
  let ocPerGroup = OC div group
  let outPlane = OH * OW
  let inPlane = IH * IW
  # initialise with bias (or zero)
  for n in 0..<N:
    for oc in 0..<OC:
      let b = if bp != nil: bp[oc] else: T(0)
      let base = (n * OC + oc) * outPlane
      for i in 0..<outPlane: outp[base + i] = b
  for n in 0..<N:
    for g in 0..<group:
      for oc0 in 0..<ocPerGroup:
        let oc = g * ocPerGroup + oc0
        let outBase = (n * OC + oc) * outPlane
        let wOCBase = oc * icPerGroup * KH * KW
        for ic0 in 0..<icPerGroup:
          let ic = g * icPerGroup + ic0
          let xCBase = (n * IC + ic) * inPlane
          let wICBase = wOCBase + ic0 * KH * KW
          for kh in 0..<KH:
            let khOff = kh * dh - pbH
            var ohStart = 0
            if khOff < 0: ohStart = (-khOff + sh - 1) div sh
            let maxOh = (IH - 1 - khOff) div sh
            var ohEnd = OH
            if maxOh + 1 < ohEnd: ohEnd = maxOh + 1
            if ohStart >= ohEnd: continue
            for kw in 0..<KW:
              let w = wp[wICBase + kh * KW + kw]
              let base = kw * dw - pbW
              var owStart = 0
              if base < 0: owStart = (-base + sw - 1) div sw
              let maxOw = (IW - 1 - base) div sw
              var owEnd = OW
              if maxOw + 1 < owEnd: owEnd = maxOw + 1
              if owStart >= owEnd: continue
              let xColBase = xCBase + owStart * sw + base
              let oColBase = outBase + owStart
              for oh in ohStart..<ohEnd:
                let ih = oh * sh + khOff
                var xOff = xColBase + ih * IW
                var oOff = oColBase + oh * OW
                var cnt = owEnd - owStart
                while cnt > 0:
                  outp[oOff] = outp[oOff] + w * xp[xOff]
                  xOff += sw
                  inc oOff
                  dec cnt
  if act != 0 or add:
    applyEpilogueBuf[T](outp, sp, N * OC * outPlane, act, add, lo, hi)

proc decodeIndex(flat: int, shape: seq[int], coords: var seq[int]) =
  var rem = flat
  for i in countdown(shape.len - 1, 0):
    coords[i] = rem mod shape[i]
    rem = rem div shape[i]

proc convNdKernel[T](xp, wp, bp, outp: ptr UncheckedArray[T],
                     xShape, wShape, outShape: seq[int], group: int,
                     padB, strides, dilations: seq[int]) =
  let spatial = xShape.len - 2
  let N = xShape[0]
  let IC = xShape[1]
  let OC = outShape[1]
  let kSp = wShape[2 ..< wShape.len]
  let outSp = outShape[2 ..< outShape.len]
  let inSp = xShape[2 ..< xShape.len]
  let kNum = prodInts(kSp)
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(outSp)
  let inSpStr = stridesFor(inSp)
  let icPerGroup = IC div group
  let ocPerGroup = OC div group
  for n in 0..<N:
    for oc in 0..<OC:
      let b = if bp != nil: bp[oc] else: T(0)
      let base = (n * OC + oc) * outSpNum
      for i in 0..<outSpNum: outp[base + i] = b
  var kpos = newSeq[int](spatial)
  var opos = newSeq[int](spatial)
  var ipos = newSeq[int](spatial)
  for n in 0..<N:
    for oc in 0..<OC:
      let g = oc div ocPerGroup
      let outBase = (n * OC + oc) * outSpNum
      for ic0 in 0..<icPerGroup:
        let ic = g * icPerGroup + ic0
        let xBase = (n * IC + ic) * inSpNum
        for kFlat in 0..<kNum:
          decodeIndex(kFlat, kSp, kpos)
          let w = wp[(oc * icPerGroup + ic0) * kNum + kFlat]
          for oFlat in 0..<outSpNum:
            decodeIndex(oFlat, outSp, opos)
            var valid = true
            var inOff = 0
            for d in 0..<spatial:
              let p = opos[d] * strides[d] - padB[d] + kpos[d] * dilations[d]
              if p < 0 or p >= inSp[d]:
                valid = false
                break
              inOff += p * inSpStr[d]
            if valid:
              outp[outBase + oFlat] += w * xp[xBase + inOff]

proc evalConv*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
  let x0 = inputs[0]
  let w0 = inputs[1]
  let hasBias = inputs.len > 2 and not inputs[2].isNil
  var dt = promoteDTypes(x0.dtype, w0.dtype)
  if hasBias: dt = promoteDTypes(dt, inputs[2].dtype)
  let outDt = dt
  var x = if x0.dtype == dt: x0 else: x0.convertTo(dt)
  var w = if w0.dtype == dt: w0 else: w0.convertTo(dt)
  var bias: Tensor = nil
  if hasBias: bias = if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt)
  let hasSkip = op.fusedAdd and inputs.len > 3 and not inputs[3].isNil
  var skip: Tensor = nil
  if hasSkip:
    skip = if inputs[3].dtype == dt: inputs[3] else: inputs[3].convertTo(dt)
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    w = w.convertTo(dtF32)
    if hasBias: bias = bias.convertTo(dtF32)
    if hasSkip: skip = skip.convertTo(dtF32)
    dt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "Conv: input rank must be >= 3")
  let group = if op.group > 0: op.group else: 1
  let IC = x.shape[1]
  let OC = w.shape[0]
  check(IC mod group == 0 and OC mod group == 0,
        "Conv: channels (" & $IC & ", " & $OC & ") not divisible by group " & $group)
  var kernel = op.kernelShape
  if kernel.len == 0:
    kernel = w.shape[2 ..< w.shape.len]
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = if op.dilations.len > 0: op.dilations else: newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  let spec = resolveSpec(op, inSp, kernel, strides, dilations, pads, autoPad)
  checkSpec(op, spec, spatial)
  check(w.shape.len == x.shape.len, "Conv: weight rank mismatch")
  check(w.shape[1] == IC div group, "Conv: weight input channels " & $w.shape[1] &
        " != " & $(IC div group))
  if hasBias:
    check(bias.numel == OC, "Conv: bias length " & $bias.numel & " != output channels " & $OC)
  var outShape = @[x.shape[0], OC] & spec.outSp
  for d in outShape: check(d >= 0, "Conv: negative output dimension")
  var outp = prepareOutputTensor(if outDt == dt: dst else: nil, dt, outShape)
  if outp.numel == 0:
    return (if outDt != dt: outp.convertTo(outDt) else: outp)
  if hasSkip:
    check(skip.shape == outShape, "Conv: fused residual add shape mismatch")
  let act = int(op.fusedAct)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let wp = cast[ptr UncheckedArray[Elem]](addr w.data[0])
    let bp = if hasBias: cast[ptr UncheckedArray[Elem]](addr bias.data[0]) else: nil
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let sp = if hasSkip: cast[ptr UncheckedArray[Elem]](addr skip.data[0]) else: nil
    let lo = Elem(op.fusedActMin)
    let hi = Elem(op.fusedActMax)
    if spatial == 1:
      when defined(macosx) and not defined(tractNoAmx):
        when Elem is float32:
          if group == 1:
            amxConv1dDispatch(xp, wp, bp, op64, sp, x.shape[0], IC, OC,
                              x.shape[2], outShape[2], kernel[0],
                              spec.strides[0], spec.dilations[0], spec.padB[0],
                              act, hasSkip, lo, hi)
            if outDt != dt: return outp.convertTo(outDt)
            return outp
      # 1D convolution as a height-1 2D convolution: identical contiguous layout,
      # reuses the fast 1x1 and im2col+GEMM kernels instead of generic N-D loops.
      let x2 = @[x.shape[0], IC, 1, x.shape[2]]
      let w2 = @[OC, w.shape[1], 1, kernel[0]]
      let o2 = @[outShape[0], OC, 1, outShape[2]]
      conv2dKernel[Elem](xp, wp, bp, op64, sp, x2, w2, o2, group,
                         @[0, spec.padB[0]], @[1, spec.strides[0]],
                         @[1, spec.dilations[0]], act, hasSkip, lo, hi)
    elif spatial == 2:
      conv2dKernel[Elem](xp, wp, bp, op64, sp, x.shape, w.shape, outShape, group,
                         spec.padB, spec.strides, spec.dilations, act, hasSkip, lo, hi)
    else:
      convNdKernel[Elem](xp, wp, bp, op64, x.shape, w.shape, outShape, group,
                         spec.padB, spec.strides, spec.dilations)
      if act != 0 or hasSkip:
        applyEpilogueBuf[Elem](op64, sp, outp.numel, act, hasSkip, lo, hi)
  if outDt != dt:
    outp = outp.convertTo(outDt)
  outp

# ---------------------------------------------------------------------------
# Transposed convolution
# ---------------------------------------------------------------------------

type
  ConvTrans1dJob[T] = object
    xp, wp, bp, outp: ptr UncheckedArray[T]
    offsets: ptr UncheckedArray[int]
    N, OC, OCg, ICg, group, LIn, LOut, KW, dil, stride, pbW: int

proc convTrans1dChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr ConvTrans1dJob[T]](arg)
  let totalPlanes = j.N * j.OC
  let pStart = (chunk * totalPlanes) div nChunks
  let pEnd = ((chunk + 1) * totalPlanes) div nChunks
  let LOut = j.LOut
  let LIn = j.LIn
  let KW = j.KW
  let OCg = j.OCg
  let ICg = j.ICg
  for pIdx in pStart ..< pEnd:
    let n = pIdx div j.OC
    let oc = pIdx mod j.OC
    let g = oc div OCg
    let ocInG = oc mod OCg
    let outBase = (n * j.OC + oc) * LOut
    let b = if j.bp != nil: j.bp[oc] else: T(0)
    for i in 0 ..< LOut: j.outp[outBase + i] = b
    let icStart = g * ICg
    let icEnd = icStart + ICg
    let dil = j.dil
    let stride = j.stride
    let pbW = j.pbW
    for ic in icStart ..< icEnd:
      let xBase = (n * (j.group * ICg) + ic) * LIn
      let wBase = (ic * OCg + ocInG) * KW
      if dil == 1:
        for i in 0 ..< LIn:
          let xv = j.xp[xBase + i]
          if xv == T(0): continue
          let outStart = i * stride - pbW
          var kLo = 0
          if outStart < 0: kLo = -outStart
          var kHi = KW
          if outStart + KW > LOut: kHi = max(0, LOut - outStart)
          if kHi > kLo:
            for k in kLo ..< kHi:
              j.outp[outBase + outStart + k] = j.outp[outBase + outStart + k] + xv * j.wp[wBase + k]
      else:
        for i in 0 ..< LIn:
          let xv = j.xp[xBase + i]
          if xv == T(0): continue
          let offRow = i * KW
          for k in 0 ..< KW:
            let off = j.offsets[offRow + k]
            if off >= 0:
              j.outp[outBase + off] = j.outp[outBase + off] + xv * j.wp[wBase + k]

proc evalConvTranspose*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  let w0 = inputs[1]
  let hasBias = inputs.len > 2 and not inputs[2].isNil
  var dt = promoteDTypes(x0.dtype, w0.dtype)
  if hasBias: dt = promoteDTypes(dt, inputs[2].dtype)
  let outDt = dt
  var x = if x0.dtype == dt: x0 else: x0.convertTo(dt)
  var w = if w0.dtype == dt: w0 else: w0.convertTo(dt)
  var bias: Tensor = nil
  if hasBias: bias = if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt)
  let hasSkip = op.fusedAdd and inputs.len > 3 and not inputs[3].isNil
  var skip: Tensor = nil
  if hasSkip:
    skip = if inputs[3].dtype == dt: inputs[3] else: inputs[3].convertTo(dt)
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    w = w.convertTo(dtF32)
    if hasBias: bias = bias.convertTo(dtF32)
    if hasSkip: skip = skip.convertTo(dtF32)
    dt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "ConvTranspose: input rank must be >= 3")
  let group = if op.group > 0: op.group else: 1
  let N = x.shape[0]
  let IC = x.shape[1]
  let OCg = w.shape[1]
  let OC = OCg * group
  check(w.shape[0] == IC, "ConvTranspose: weight input channels mismatch")
  check(IC mod group == 0, "ConvTranspose: input channels not divisible by group")
  let ICg = IC div group
  var kernel = op.kernelShape
  if kernel.len == 0: kernel = w.shape[2 ..< w.shape.len]
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = if op.dilations.len > 0: op.dilations else: newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  var padB = newSeq[int](spatial)
  var padE = newSeq[int](spatial)
  var outSp = newSeq[int](spatial)
  for i in 0..<spatial:
    let effK = dilations[i] * (kernel[i] - 1) + 1
    var pb = if pads.len == 2 * spatial: pads[i] else: 0
    var pe = if pads.len == 2 * spatial: pads[spatial + i] else: 0
    if op.outputShape.len == spatial:
      outSp[i] = op.outputShape[i]
    elif autoPad in ["SAME_UPPER", "SAME_LOWER"]:
      let outD = inSp[i] * strides[i]
      let total = max((inSp[i] - 1) * strides[i] + effK - outD, 0)
      if autoPad == "SAME_UPPER":
        pb = total div 2; pe = total - pb
      else:
        pe = total div 2; pb = total - pe
      outSp[i] = outD
    elif autoPad == "VALID":
      outSp[i] = (inSp[i] - 1) * strides[i] + effK
    else:
      let outPad = if i < op.outputPadding.len: op.outputPadding[i] else: 0
      outSp[i] = (inSp[i] - 1) * strides[i] + effK - pb - pe + outPad
    padB[i] = pb
    padE[i] = pe
  if hasBias:
    check(bias.numel == OC, "ConvTranspose: bias length mismatch")
  var outShape = @[N, OC] & outSp
  var outp = newTensorUninit(dt, outShape)
  if outp.numel == 0:
    return (if outDt != dt: outp.convertTo(outDt) else: outp)
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(outSp)
  let kSp = w.shape[2 ..^ 1]
  let kNum = prodInts(kSp)
  let outStr = stridesFor(outSp)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let wp = cast[ptr UncheckedArray[Elem]](addr w.data[0])
    let bp = if hasBias: cast[ptr UncheckedArray[Elem]](addr bias.data[0]) else: nil
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    if spatial == 1:
      var offsets = newSeq[int](inSpNum * kNum)
      for i in 0 ..< inSpNum:
        for k in 0 ..< kNum:
          let p = i * strides[0] - padB[0] + k * dilations[0]
          offsets[i * kNum + k] = if p >= 0 and p < outSpNum: p else: -1
      var job = ConvTrans1dJob[Elem](
        xp: xp, wp: wp, bp: bp, outp: op64,
        offsets: cast[ptr UncheckedArray[int]](addr offsets[0]),
        N: N, OC: OC, OCg: OCg, ICg: ICg, group: group,
        LIn: inSpNum, LOut: outSpNum, KW: kNum, dil: dilations[0], stride: strides[0], pbW: padB[0])
      let nt = max(1, threadCount())
      let nChunks = min(N * OC, nt * 4)
      if nChunks > 1:
        parallelFor(nChunks, convTrans1dChunk[Elem], addr job)
      else:
        convTrans1dChunk[Elem](addr job, 0, 1)
      if outDt != dt:
        return outp.convertTo(outDt)
      return outp
    for n in 0..<N:
      for oc in 0..<OC:
        let b = if hasBias: bp[oc] else: Elem(0)
        let base = (n * OC + oc) * outSpNum
        for i in 0..<outSpNum: op64[base + i] = b
    var ipos = newSeq[int](spatial)
    var kpos = newSeq[int](spatial)
    var opos = newSeq[int](spatial)
    for n in 0..<N:
      for g in 0..<group:
        for ic0 in 0..<ICg:
          let ic = g * ICg + ic0
          let xBase = (n * IC + ic) * inSpNum
          for iFlat in 0..<inSpNum:
            decodeIndex(iFlat, inSp, ipos)
            let xv = xp[xBase + iFlat]
            if xv == Elem(0): continue
            for kFlat in 0..<kNum:
              decodeIndex(kFlat, kSp, kpos)
              var valid = true
              var outOff = 0
              for d in 0..<spatial:
                let p = ipos[d] * strides[d] - padB[d] + kpos[d] * dilations[d]
                if p < 0 or p >= outSp[d]:
                  valid = false
                  break
                outOff += p * outStr[d]
              if not valid: continue
              for oc0 in 0..<OCg:
                let oc = g * OCg + oc0
                let wv = wp[(ic * OCg + oc0) * kNum + kFlat]
                op64[(n * OC + oc) * outSpNum + outOff] += xv * wv
  if outDt != dt:
    outp = outp.convertTo(outDt)
  outp

# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------

proc evalMaxPool*(op: Op, inputs: openArray[Tensor], nOutputs: int): seq[Tensor] =
  let x0 = inputs[0]
  let outDt = x0.dtype
  var dt = x0.dtype
  var x = x0
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "MaxPool: input rank must be >= 3")
  var kernel = op.kernelShape
  check(kernel.len == spatial, "MaxPool: kernel_shape must have " & $spatial & " entries")
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = if op.dilations.len > 0: op.dilations else: newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  let spec = resolveSpec(op, inSp, kernel, strides, dilations, pads, autoPad, op.ceilMode)
  checkSpec(op, spec, spatial)
  let N = x.shape[0]
  let C = x.shape[1]
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(spec.outSp)
  let inSpStr = stridesFor(inSp)
  var outShape = @[N, C] & spec.outSp
  var outp = newTensorRaw(dt, outShape)
  let wantIdx = nOutputs >= 2
  var idxp: Tensor = nil
  if wantIdx: idxp = newTensorRaw(dtI64, outShape)
  let kNum = prodInts(kernel)
  if spatial == 2 and not wantIdx:
    let outH = spec.outSp[0]
    let outW = spec.outSp[1]
    let inH = inSp[0]
    let inW = inSp[1]
    let kh = kernel[0]
    let kw = kernel[1]
    let sh = strides[0]
    let sw = strides[1]
    let dh = dilations[0]
    let dw = dilations[1]
    var rowK0 = newSeq[int](outH)
    var rowK1 = newSeq[int](outH)
    var rowYBase = newSeq[int](outH)
    var colK0 = newSeq[int](outW)
    var colK1 = newSeq[int](outW)
    var colXBase = newSeq[int](outW)
    for oy in 0 ..< outH:
      let startY = oy * sh - spec.padB[0]
      rowYBase[oy] = startY
      var k0 = 0
      if startY < 0: k0 = min(kh, (-startY + dh - 1) div dh)
      var k1 = kh
      if startY + (kh - 1) * dh >= inH:
        k1 = (if startY >= inH: 0 else: (inH - 1 - startY) div dh + 1)
      rowK0[oy] = max(0, k0)
      rowK1[oy] = min(kh, max(0, k1))
    for ox in 0 ..< outW:
      let startX = ox * sw - spec.padB[1]
      colXBase[ox] = startX
      var k0 = 0
      if startX < 0: k0 = min(kw, (-startX + dw - 1) div dw)
      var k1 = kw
      if startX + (kw - 1) * dw >= inW:
        k1 = (if startX >= inW: 0 else: (inW - 1 - startX) div dw + 1)
      colK0[ox] = max(0, k0)
      colK1[ox] = min(kw, max(0, k1))
    withNumericType(dt):
      let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
      let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
      let planeCount = N * C
      for p in 0 ..< planeCount:
        let planeInBase = p * inSpNum
        let planeOutBase = p * outSpNum
        for oy in 0 ..< outH:
          let ky0 = rowK0[oy]
          let ky1 = rowK1[oy]
          let yBase = planeInBase + rowYBase[oy] * inW
          let outRow = planeOutBase + oy * outW
          for ox in 0 ..< outW:
            var best: Elem
            when Elem is SomeFloat: best = Elem(-Inf) else: best = low(Elem)
            let kx0 = colK0[ox]
            let kx1 = colK1[ox]
            let xBase = colXBase[ox]
            if dw == 1:
              for ky in ky0 ..< ky1:
                let rowOff = yBase + ky * dh * inW + xBase
                for kx in kx0 ..< kx1:
                  let v = xp[rowOff + kx]
                  if v > best: best = v
            else:
              for ky in ky0 ..< ky1:
                let rowOff = yBase + ky * dh * inW + xBase
                for kx in kx0 ..< kx1:
                  let v = xp[rowOff + kx * dw]
                  if v > best: best = v
            op64[outRow + ox] = best
    return (if outDt != dt: @[outp.convertTo(outDt)] else: @[outp])
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let ip64 = cast[ptr UncheckedArray[int64]](if wantIdx: addr idxp.data[0] else: nil)
    var oFlat = 0
    var opos = newSeq[int](spatial)
    var kpos = newSeq[int](spatial)
    for n in 0..<N:
      for c in 0..<C:
        let planeBase = (n * C + c) * inSpNum
        for outIdx in 0..<outSpNum:
          decodeIndex(outIdx, spec.outSp, opos)
          var best: Elem
          var bestIdx: int64 = 0
          var found = false
          for kFlat in 0..<kNum:
            decodeIndex(kFlat, kernel, kpos)
            var valid = true
            var inOff = 0
            for d in 0..<spatial:
              let p = opos[d] * strides[d] - spec.padB[d] + kpos[d] * dilations[d]
              if p < 0 or p >= inSp[d]:
                valid = false
                break
              inOff += p * inSpStr[d]
            if not valid: continue
            let v = xp[planeBase + inOff]
            if (not found) or (v > best):
              found = true
              best = v
              if wantIdx: bestIdx = int64(planeBase + inOff)
          if not found:
            when Elem is SomeFloat: best = Elem(-Inf)
            else: best = low(Elem)
          let outPos = (n * C + c) * outSpNum + outIdx
          op64[outPos] = best
          if wantIdx: ip64[outPos] = bestIdx
  var res: seq[Tensor]
  if outDt != dt:
    res = @[outp.convertTo(outDt)]
  else:
    res = @[outp]
  if wantIdx: res.add idxp
  if nOutputs > 2: tractError("MaxPool: unsupported extra outputs")
  res

proc evalAveragePool*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
  let x0 = inputs[0]
  let dt = x0.dtype
  check(dt.isFloat, "AveragePool: only floating point dtypes are supported")
  var x = x0
  var cdt = dt
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    cdt = dtF32
  let spatial = x.shape.len - 2
  check(spatial >= 1, "AveragePool: input rank must be >= 3")
  var kernel = op.kernelShape
  check(kernel.len == spatial, "AveragePool: kernel_shape must have " & $spatial & " entries")
  let strides = if op.strides.len > 0: op.strides else: newSeqWith(spatial, 1)
  let dilations = newSeqWith(spatial, 1)
  let pads = if op.pads.len > 0: op.pads else: newSeqWith(2 * spatial, 0)
  let autoPad = if op.autoPad.len > 0: op.autoPad else: "NOTSET"
  let inSp = x.shape[2 ..< x.shape.len]
  let spec = resolveSpec(op, inSp, kernel, strides, dilations, pads, autoPad, op.ceilMode)
  checkSpec(op, spec, spatial)
  let N = x.shape[0]
  let C = x.shape[1]
  let inSpNum = prodInts(inSp)
  let outSpNum = prodInts(spec.outSp)
  let inSpStr = stridesFor(inSp)
  var outShape = @[N, C] & spec.outSp
  var outp = prepareOutputTensor(if dt == cdt: dst else: nil, cdt, outShape)
  let kNum = prodInts(kernel)
  withNumericType(cdt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    var opos = newSeq[int](spatial)
    var kpos = newSeq[int](spatial)
    for n in 0..<N:
      for c in 0..<C:
        let planeBase = (n * C + c) * inSpNum
        for outIdx in 0..<outSpNum:
          decodeIndex(outIdx, spec.outSp, opos)
          var acc = 0.0
          var validCount = 0
          var paddedCount = 0
          for kFlat in 0..<kNum:
            decodeIndex(kFlat, kernel, kpos)
            var valid = true
            var inPad = true
            var inOff = 0
            for d in 0..<spatial:
              let tapsPos = opos[d] * strides[d] + kpos[d]
              if tapsPos < 0 or tapsPos >= inSp[d] + spec.padB[d] + spec.padE[d]:
                inPad = false
              let p = tapsPos - spec.padB[d]
              if p < 0 or p >= inSp[d]:
                valid = false
              else:
                inOff += p * inSpStr[d]
            if inPad: inc paddedCount
            if valid:
              inc validCount
              acc += float64(xp[planeBase + inOff])
          let divisor = if op.countIncludePad: paddedCount else: validCount
          let v = if divisor > 0: acc / float64(divisor) else: 0.0
          op64[(n * C + c) * outSpNum + outIdx] = Elem(v)
  if dt != cdt:
    return outp.convertTo(dt)
  outp

proc evalGlobalPool*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
  let x0 = inputs[0]
  let dt = x0.dtype
  var x = x0
  var cdt = dt
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    cdt = dtF32
  let N = x.shape[0]
  let C = x.shape[1]
  let spNum = prodInts(x.shape[2 ..< x.shape.len])
  var outShape = @[N, C]
  for i in 2..<x.shape.len: outShape.add 1
  var outp = prepareOutputTensor(if dt == cdt: dst else: nil, cdt, outShape)
  let isMax = op.kind == okGlobalMaxPool
  withNumericType(cdt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    for nc in 0..<N * C:
      let base = nc * spNum
      if isMax:
        var best = xp[base]
        for i in 1..<spNum:
          if xp[base + i] > best: best = xp[base + i]
        op64[nc] = best
      else:
        if spNum >= 16:
          # Four independent 4-lane accumulators break the serial fadd chain
          # without changing per-lane summation order (no fast-math needed);
          # partial sums are then combined in float64 for accuracy.
          var v0 = [Elem(0), Elem(0), Elem(0), Elem(0)]
          var v1 = [Elem(0), Elem(0), Elem(0), Elem(0)]
          var v2 = [Elem(0), Elem(0), Elem(0), Elem(0)]
          var v3 = [Elem(0), Elem(0), Elem(0), Elem(0)]
          var i = 0
          while i + 16 <= spNum:
            for j in 0..<4:
              v0[j] += xp[base + i + j]
              v1[j] += xp[base + i + 4 + j]
              v2[j] += xp[base + i + 8 + j]
              v3[j] += xp[base + i + 12 + j]
            i += 16
          var acc = 0.0
          for j in 0..<4:
            acc += float64(v0[j]) + float64(v1[j]) + float64(v2[j]) + float64(v3[j])
          while i < spNum:
            acc += float64(xp[base + i])
            inc i
          op64[nc] = Elem(acc / float64(spNum))
        else:
          var acc = 0.0
          for i in 0..<spNum: acc += float64(xp[base + i])
          op64[nc] = Elem(acc / float64(spNum))
  if dt != cdt:
    return outp.convertTo(dt)
  outp

# ---------------------------------------------------------------------------
# BatchNormalization / LayerNormalization
# ---------------------------------------------------------------------------

proc evalBatchNorm*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
  let x0 = inputs[0]
  var dt = x0.dtype
  var x = x0
  let eps = float64(op.epsilon)
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  var params: array[4, Tensor]
  for i in 0..<4:
    let t = inputs[1 + i]
    params[i] = if t.dtype == dt: t else: t.convertTo(dt)
  let rank = x.shape.len
  check(rank >= 2, "BatchNormalization: input rank must be >= 2")
  let N = x.shape[0]
  let C = x.shape[1]
  let spNum = prodInts(x.shape[2 ..< rank])
  check(params[0].numel == C, "BatchNormalization: scale size mismatch")
  var outp = prepareOutputTensor(if x0.dtype == dt: dst else: nil, dt, x.shape)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let gp = cast[ptr UncheckedArray[Elem]](addr params[0].data[0])
    let bp = cast[ptr UncheckedArray[Elem]](addr params[1].data[0])
    let mp = cast[ptr UncheckedArray[Elem]](addr params[2].data[0])
    let vp = cast[ptr UncheckedArray[Elem]](addr params[3].data[0])
    for n in 0..<N:
      for c in 0..<C:
        let inv = 1.0 / sqrt(float64(vp[c]) + eps)
        let scale = float64(gp[c])
        let shift = float64(bp[c])
        let mean = float64(mp[c])
        let base = (n * C + c) * spNum
        for i in 0..<spNum:
          let xv = float64(xp[base + i])
          op64[base + i] = Elem((xv - mean) * inv * scale + shift)
  if x0.dtype != dt:
    return outp.convertTo(x0.dtype)
  outp

type LayerNormJob[T] = object
  xp, xp2, dp, sp, bp: ptr UncheckedArray[T]
  rowOffA, rowOffB, innerOffA, innerOffB: ptr UncheckedArray[int]
  outer, D: int
  eps: float64
  hasBias, hasSkip, hasBcast: bool

proc layerNormRowsCore[T](j: ptr LayerNormJob[T], r0, r1: int,
                          HAS_SKIP, HAS_BIAS, HAS_BCAST: static bool) =
  let D = j.D
  let eps = j.eps
  let sp = j.sp
  let bp = j.bp
  for o in r0 ..< r1:
    let base = o * D
    let xp = j.xp
    let dp = j.dp
    let xp2 = j.xp2
    # Two-pass mean and variance in float64 (4 independent accumulators so
    # SIMD lanes can be used without reassociating a single serial chain).
    var m0 = 0.0
    var m1 = 0.0
    var m2 = 0.0
    var m3 = 0.0
    var i = 0
    if HAS_BCAST:
      let aRow = j.rowOffA[o]
      let bRow = j.rowOffB[o]
      var k = 0
      while k + 2 <= D:
        m0 += (float64(xp[aRow + j.innerOffA[k]]) + float64(xp2[bRow + j.innerOffB[k]]))
        m1 += (float64(xp[aRow + j.innerOffA[k + 1]]) + float64(xp2[bRow + j.innerOffB[k + 1]]))
        k += 2
      while k < D:
        m0 += (float64(xp[aRow + j.innerOffA[k]]) + float64(xp2[bRow + j.innerOffB[k]]))
        inc k
    else:
      while i + 4 <= D:
        when HAS_SKIP:
          m0 += float64(xp[base + i]) + float64(xp2[base + i])
          m1 += float64(xp[base + i + 1]) + float64(xp2[base + i + 1])
          m2 += float64(xp[base + i + 2]) + float64(xp2[base + i + 2])
          m3 += float64(xp[base + i + 3]) + float64(xp2[base + i + 3])
        else:
          m0 += float64(xp[base + i])
          m1 += float64(xp[base + i + 1])
          m2 += float64(xp[base + i + 2])
          m3 += float64(xp[base + i + 3])
        i += 4
      while i < D:
        when HAS_SKIP:
          m0 += float64(xp[base + i]) + float64(xp2[base + i])
        else:
          m0 += float64(xp[base + i])
        inc i
    let mean = ((m0 + m1) + (m2 + m3)) / float64(D)
    var v0 = 0.0
    var v1 = 0.0
    var v2 = 0.0
    var v3 = 0.0
    i = 0
    if HAS_BCAST:
      let aRow = j.rowOffA[o]
      let bRow = j.rowOffB[o]
      for k in 0 ..< D:
        let d = (float64(xp[aRow + j.innerOffA[k]]) + float64(xp2[bRow + j.innerOffB[k]])) - mean
        v0 += d * d
    else:
      while i + 4 <= D:
        when HAS_SKIP:
          let d0 = (float64(xp[base + i]) + float64(xp2[base + i])) - mean
          let d1 = (float64(xp[base + i + 1]) + float64(xp2[base + i + 1])) - mean
          let d2 = (float64(xp[base + i + 2]) + float64(xp2[base + i + 2])) - mean
          let d3 = (float64(xp[base + i + 3]) + float64(xp2[base + i + 3])) - mean
        else:
          let d0 = float64(xp[base + i]) - mean
          let d1 = float64(xp[base + i + 1]) - mean
          let d2 = float64(xp[base + i + 2]) - mean
          let d3 = float64(xp[base + i + 3]) - mean
        v0 += d0 * d0
        v1 += d1 * d1
        v2 += d2 * d2
        v3 += d3 * d3
        i += 4
      while i < D:
        when HAS_SKIP:
          let d = (float64(xp[base + i]) + float64(xp2[base + i])) - mean
        else:
          let d = float64(xp[base + i]) - mean
        v0 += d * d
        inc i
    let variance = ((v0 + v1) + (v2 + v3)) / float64(D)
    let inv = 1.0 / sqrt(variance + eps)
    if HAS_BCAST:
      let aRow = j.rowOffA[o]
      let bRow = j.rowOffB[o]
      for k in 0 ..< D:
        let val = (float64(xp[aRow + j.innerOffA[k]]) + float64(xp2[bRow + j.innerOffB[k]])) - mean
        when HAS_BIAS:
          dp[base + k] = T(val * inv * float64(sp[k]) + float64(bp[k]))
        else:
          dp[base + k] = T(val * inv * float64(sp[k]))
    else:
      for k in 0 ..< D:
        when HAS_SKIP:
          let val = (float64(xp[base + k]) + float64(xp2[base + k])) - mean
        else:
          let val = float64(xp[base + k]) - mean
        when HAS_BIAS:
          dp[base + k] = T(val * inv * float64(sp[k]) + float64(bp[k]))
        else:
          dp[base + k] = T(val * inv * float64(sp[k]))

proc layerNormRows[T](j: ptr LayerNormJob[T], r0, r1: int) =
  if j.hasSkip:
    if j.hasBcast:
      if j.hasBias: layerNormRowsCore(j, r0, r1, true, true, true)
      else: layerNormRowsCore(j, r0, r1, true, false, true)
    else:
      if j.hasBias: layerNormRowsCore(j, r0, r1, true, true, false)
      else: layerNormRowsCore(j, r0, r1, true, false, false)
  else:
    if j.hasBias: layerNormRowsCore(j, r0, r1, false, true, false)
    else: layerNormRowsCore(j, r0, r1, false, false, false)

proc layerNormChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr LayerNormJob[T]](arg)
  let r0 = (chunk * j.outer) div nChunks
  let r1 = ((chunk + 1) * j.outer) div nChunks
  layerNormRows[T](j, r0, r1)

proc evalLayerNorm*(op: Op, inputs: openArray[Tensor], dst: Tensor = nil): Tensor =
  let x0 = inputs[0]
  let hasSkip = op.fusedAdd
  check(not hasSkip or (inputs.len >= 4 and not inputs[3].isNil),
        "LayerNormalization: fusedAdd requires a 4th residual input")
  var dt = x0.dtype
  var x = x0
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  var skip: Tensor = nil
  if hasSkip:
    skip = if inputs[3].dtype == dt: inputs[3] else: inputs[3].convertTo(dt)
  let shape = if hasSkip: broadcastShapes(x.shape, skip.shape) else: x.shape
  let axis = normalizeAxis(if op.hasAxis: op.axis else: -1, shape.len)
  let outer = prodInts(shape[0 ..< axis])
  let normDims = shape[axis ..< shape.len]
  let D = prodInts(normDims)
  let eps = float64(op.epsilon)
  let scale = if inputs[1].dtype == dt: inputs[1] else: inputs[1].convertTo(dt)
  let hasBias = inputs.len > 2 and not inputs[2].isNil
  let bias = if hasBias: (if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt))
             else: nil
  let sStr = broadcastStrides(scale.shape, normDims)
  var bStr: seq[int]
  if hasBias: bStr = broadcastStrides(bias.shape, normDims)
  var outp = prepareOutputTensor(if x0.dtype == dt: dst else: nil, dt, shape)
  if D == 0 or outer == 0:
    if x0.dtype != dt: return outp.convertTo(x0.dtype)
    return outp
  let bcast = hasSkip and x.shape != skip.shape
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let xp2 = if hasSkip: cast[ptr UncheckedArray[Elem]](addr skip.data[0]) else: nil
    let op64 = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let spOrig = cast[ptr UncheckedArray[Elem]](addr scale.data[0])
    let bpOrig = if hasBias: cast[ptr UncheckedArray[Elem]](addr bias.data[0]) else: nil
    # Expand gamma/beta once per call to contiguous D-element vectors so the
    # hot row loop never decodes normalized coordinates.
    var scaleBuf = newSeq[Elem](D)
    var biasBuf = newSeq[Elem](D)
    var idx = newSeq[int](normDims.len)
    for f in 0 ..< D:
      decodeIndex(f, normDims, idx)
      var sOff = 0
      for d in 0 ..< idx.len: sOff += idx[d] * sStr[d]
      scaleBuf[f] = spOrig[sOff]
      if hasBias:
        var bOff = 0
        for d in 0 ..< idx.len: bOff += idx[d] * bStr[d]
        biasBuf[f] = bpOrig[bOff]
    var job = LayerNormJob[Elem](
      xp: xp, xp2: xp2, dp: op64,
      sp: cast[ptr UncheckedArray[Elem]](addr scaleBuf[0]),
      bp: (if hasBias: cast[ptr UncheckedArray[Elem]](addr biasBuf[0]) else: nil),
      outer: outer, D: D, eps: eps, hasBias: hasBias, hasSkip: hasSkip, hasBcast: bcast)
    var aRowOff, bRowOff, aInOff, bInOff: seq[int]
    if bcast:
      # Rare broadcast residual path: precompute outer row offsets and inner
      # element offsets for each operand once per call.
      let outerDims = shape[0 ..< axis]
      let sA = broadcastStrides(x.shape, shape)
      let sB = broadcastStrides(skip.shape, shape)
      aRowOff = newSeq[int](outer)
      bRowOff = newSeq[int](outer)
      aInOff = newSeq[int](D)
      bInOff = newSeq[int](D)
      var oIdx = newSeq[int](outerDims.len)
      for o in 0 ..< outer:
        decodeIndex(o, outerDims, oIdx)
        var ao = 0
        var bo = 0
        for d in 0 ..< oIdx.len:
          ao += oIdx[d] * sA[d]
          bo += oIdx[d] * sB[d]
        aRowOff[o] = ao
        bRowOff[o] = bo
      var iIdx = newSeq[int](normDims.len)
      for k in 0 ..< D:
        decodeIndex(k, normDims, iIdx)
        var ao = 0
        var bo = 0
        for d in 0 ..< iIdx.len:
          ao += iIdx[d] * sA[axis + d]
          bo += iIdx[d] * sB[axis + d]
        aInOff[k] = ao
        bInOff[k] = bo
      job.rowOffA = cast[ptr UncheckedArray[int]](addr aRowOff[0])
      job.rowOffB = cast[ptr UncheckedArray[int]](addr bRowOff[0])
      job.innerOffA = cast[ptr UncheckedArray[int]](addr aInOff[0])
      job.innerOffB = cast[ptr UncheckedArray[int]](addr bInOff[0])
    if outer >= 8 and outer * D >= 131_072 and threadCount() > 1:
      let nChunks = min(outer, threadCount() * 2)
      if nChunks > 1:
        parallelFor(nChunks, layerNormChunk[Elem], addr job)
      else:
        layerNormRows[Elem](addr job, 0, outer)
    else:
      layerNormRows[Elem](addr job, 0, outer)
  if x0.dtype != dt:
    return outp.convertTo(x0.dtype)
  outp

type
  InstanceNormJob[T] = object
    xp, dp, sp, bp: ptr UncheckedArray[T]
    C, spNum, totalPlanes: int
    eps: float64

proc instanceNormChunk[T](arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
  let j = cast[ptr InstanceNormJob[T]](arg)
  let t0 = (chunk * j.totalPlanes) div nChunks
  let t1 = ((chunk + 1) * j.totalPlanes) div nChunks
  let C = j.C
  let spNum = j.spNum
  for nc in t0 ..< t1:
    let c = nc mod C
    let base = nc * spNum
    var mean = 0.0
    for i in 0 ..< spNum: mean += float64(j.xp[base + i])
    mean /= float64(spNum)
    var variance = 0.0
    for i in 0 ..< spNum:
      let d = float64(j.xp[base + i]) - mean
      variance += d * d
    variance /= float64(spNum)
    let inv = 1.0 / sqrt(variance + j.eps)
    let sc = float64(j.sp[c])
    let sh = float64(j.bp[c])
    for i in 0 ..< spNum:
      j.dp[base + i] = T((float64(j.xp[base + i]) - mean) * inv * sc + sh)

proc evalInstanceNorm*(op: Op, inputs: openArray[Tensor]): Tensor =
  let x0 = inputs[0]
  var dt = x0.dtype
  var x = x0
  if dt in {dtF16, dtBF16}:
    x = x.convertTo(dtF32)
    dt = dtF32
  let shape = x.shape
  check(shape.len >= 2, "InstanceNormalization: input rank must be >= 2")
  let N = shape[0]
  let C = shape[1]
  let spNum = prodInts(shape[2 ..< shape.len])
  let scale = if inputs[1].dtype == dt: inputs[1] else: inputs[1].convertTo(dt)
  let bias = if inputs[2].dtype == dt: inputs[2] else: inputs[2].convertTo(dt)
  check(scale.numel == C and bias.numel == C,
        "InstanceNormalization: scale/bias size must match channel count " & $C)
  let eps = float64(op.epsilon)
  var outp = newTensorUninit(dt, shape)
  withNumericType(dt):
    let xp = cast[ptr UncheckedArray[Elem]](addr x.data[0])
    let dp = cast[ptr UncheckedArray[Elem]](addr outp.data[0])
    let sp = cast[ptr UncheckedArray[Elem]](addr scale.data[0])
    let bp = cast[ptr UncheckedArray[Elem]](addr bias.data[0])
    if N * C * spNum >= 262_144 and threadCount() > 1:
      var job = InstanceNormJob[Elem](xp: xp, dp: dp, sp: sp, bp: bp, C: C,
                                     spNum: spNum, totalPlanes: N * C, eps: eps)
      let nChunks = min(N * C, threadCount() * 4)
      if nChunks > 1:
        parallelFor(nChunks, instanceNormChunk[Elem], addr job)
      else:
        instanceNormChunk[Elem](addr job, 0, 1)
    else:
      for n in 0 ..< N:
        for c in 0 ..< C:
          let base = (n * C + c) * spNum
          var mean = 0.0
          for i in 0 ..< spNum: mean += float64(xp[base + i])
          mean /= float64(spNum)
          var variance = 0.0
          for i in 0 ..< spNum:
            let d = float64(xp[base + i]) - mean
            variance += d * d
          variance /= float64(spNum)
          let inv = 1.0 / sqrt(variance + eps)
          let sc = float64(sp[c])
          let sh = float64(bp[c])
          for i in 0 ..< spNum:
            dp[base + i] = Elem((float64(xp[base + i]) - mean) * inv * sc + sh)
  if x0.dtype != dt:
    return outp.convertTo(x0.dtype)
  outp


{.pop.}