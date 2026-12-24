## Apple Accelerate AMX path for group-1 GEMM shapes via `cblas_sgemm`.
## Used for 1x1 convolutions and im2col patch matrices on macOS; other
## platforms and dtypes use the portable kernels in `eval_conv.nim`.
##
## Parallelization uses our own lock-free worker pool (`parallelFor`) with
## thread-local single-threaded BLAS (`BLASSetThreading`, macOS 15+) on each
## worker, avoiding nested thread pools. Large spatial maps split along spatial
## columns (`HW`) so each worker reads a contiguous slice of the input and keeps
## full output-channel rows; small spatial maps split along output rows (`OC`).
## Epilogue (bias, fused activation, fused residual Add) runs on each worker on
## its own output band right after GEMM. On macOS versions without
## `BLASSetThreading`, falls back to main-thread `cblas_sgemm` (Accelerate's
## default threading) so nested pools never happen.
when defined(macosx):
  {.passC: "-DACCELERATE_NEW_LAPACK".}
  {.passL: "-framework Accelerate".}
  {.push boundChecks: off, overflowChecks: off, rangeChecks: off.}
  {.push passC: "-ffp-contract=fast".}

  import parallel

  const
    CblasRowMajor = 101
    CblasNoTrans = 111
    CblasTrans = 112
    AmxColSplitHw = 256
    AmxMinWork = 262_144  # MACs per launch threshold for outer parallel GEMM

  proc cblasSgemm(order: cint, transa, transb: cint, m, n, k: cint,
                  alpha: cfloat, a: pointer, lda: cint, b: pointer, ldb: cint,
                  beta: cfloat, c: pointer, ldc: cint)
      {.importc: "cblas_sgemm", header: "<Accelerate/Accelerate.h>".}

  proc dlopen(filename: cstring, flags: cint): pointer {.importc, header: "<dlfcn.h>".}
  proc dlsym(handle: pointer, symbol: cstring): pointer {.importc, header: "<dlfcn.h>".}

  type BlasSetThreadingProc = proc(mode: cuint): cint {.cdecl, gcsafe.}
  type BlasGetThreadingProc = proc(): cuint {.cdecl, gcsafe.}

  proc resolveBlasSym(symName: cstring): pointer =
    ## Resolve Accelerate threading symbols dynamically so binaries also run
    ## on older macOS versions where they may be absent.
    let h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", 2)
    if h != nil:
      result = dlsym(h, symName)

  # Resolved once on the main thread during program startup; read-only after.
  var gBlasSetThreading: pointer = resolveBlasSym("BLASSetThreading")
  var gBlasGetThreading: pointer = resolveBlasSym("BLASGetThreading")

  proc setThreadLocalBlas(p: pointer, mode: cuint) {.inline, gcsafe.} =
    if p != nil:
      discard cast[BlasSetThreadingProc](p)(mode)

  proc amxSaveBlasThreading*(): int {.inline, gcsafe.} =
    if gBlasGetThreading != nil:
      result = int(cast[BlasGetThreadingProc](gBlasGetThreading)())
    else:
      result = 0

  proc amxRestoreBlasThreading*(mode: int) {.inline, gcsafe.} =
    if gBlasSetThreading != nil and mode >= 0:
      setThreadLocalBlas(gBlasSetThreading, cuint(mode))

  template epiValA(v, idx: untyped, ACT: static int, ADD: static bool, lo, hi, sp: untyped): untyped =
    block:
      var r: float32 = v
      when ADD:
        r = r + sp[idx]
      when ACT == 1:
        if r < 0.0'f32: r = 0.0'f32
      elif ACT == 2:
        if r < lo: r = lo
        elif r > hi: r = hi
      r

  proc epilogueBlock[ACT: static int; ADD: static bool](
      outp, bp, sp: ptr UncheckedArray[float32],
      OC, HW, r0, r1, c0, c1: int, lo, hi: float32) =
    ## Bias + optional residual add / activation over output rows `[r0, r1)`
    ## (of flattened `[N*OC, HW]` rows) and spatial columns `[c0, c1)`.
    if ACT == 0 and not ADD and bp == nil:
      return
    for row in r0..<r1:
      let oc = row mod OC
      let base = row * HW
      let b = if bp != nil: bp[oc] else: 0.0'f32
      if ACT == 0 and not ADD:
        for i in c0..<c1:
          outp[base + i] = outp[base + i] + b
      else:
        for i in c0..<c1:
          let v = outp[base + i] + b
          outp[base + i] = epiValA(v, base + i, ACT, ADD, lo, hi, sp)

  type
    AmxGemmJob = object
      wp, xp, bp, outp, sp: ptr UncheckedArray[float32]
      N, IC, OC, HW: int
      lo, hi: float32
      splitCols: bool

  proc amxSliceChunk[ACT: static int; ADD: static bool](
      arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr AmxGemmJob](arg)
    let prevMode = amxSaveBlasThreading()
    setThreadLocalBlas(gBlasSetThreading, 1)
    defer: amxRestoreBlasThreading(prevMode)
    if j.splitCols:
      let colBlocks = (j.HW + 15) div 16
      let c0 = ((chunk * colBlocks) div nChunks) * 16
      let c1 = min(j.HW, ((chunk + 1) * colBlocks) div nChunks * 16)
      if c1 <= c0: return
      for n in 0..<j.N:
        let xb = cast[ptr UncheckedArray[float32]](
          cast[uint](j.xp) + uint((n * j.IC * j.HW + c0) * 4))
        let ob = cast[ptr UncheckedArray[float32]](
          cast[uint](j.outp) + uint((n * j.OC * j.HW + c0) * 4))
        cblasSgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                   cint(j.OC), cint(c1 - c0), cint(j.IC), 1.0,
                   j.wp, cint(j.IC), xb, cint(j.HW), 0.0, ob, cint(j.HW))
      epilogueBlock[ACT, ADD](j.outp, j.bp, j.sp,
        j.OC, j.HW, 0, j.N * j.OC, c0, c1, j.lo, j.hi)
    else:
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
        let xpBatch = cast[ptr UncheckedArray[float32]](
          cast[uint](j.xp) + uint(n * j.IC * j.HW * 4))
        let wpRows = cast[ptr UncheckedArray[float32]](
          cast[uint](j.wp) + uint(oc0 * j.IC * 4))
        let outRows = cast[ptr UncheckedArray[float32]](
          cast[uint](j.outp) + uint(r * j.HW * 4))
        cblasSgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                   cint(m), cint(j.HW), cint(j.IC), 1.0,
                   wpRows, cint(j.IC), xpBatch, cint(j.HW),
                   0.0, outRows, cint(j.HW))
        r = nEnd
      epilogueBlock[ACT, ADD](j.outp, j.bp, j.sp,
        j.OC, j.HW, r0, r1, 0, j.HW, j.lo, j.hi)

  proc amxEpilogueChunk[ACT: static int; ADD: static bool](
      arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr AmxGemmJob](arg)
    let totalRows = j.N * j.OC
    let r0 = (chunk * totalRows) div nChunks
    let r1 = ((chunk + 1) * totalRows) div nChunks
    if r1 > r0:
      epilogueBlock[ACT, ADD](j.outp, j.bp, j.sp,
        j.OC, j.HW, r0, r1, 0, j.HW, j.lo, j.hi)

  proc amxConv1x1Gemm[ACT: static int; ADD: static bool](
      xp, wp, bp, outp, sp: ptr UncheckedArray[float32], N, IC, OC, HW: int,
      lo, hi: float32) =
    let nt = threadCount()
    let totalRows = N * OC
    let work = int64(IC) * int64(OC) * int64(HW) * int64(N)
    let canSplitCols = HW >= AmxColSplitHw and (HW + 15) div 16 >= nt
    let canParallel = nt > 1 and gBlasSetThreading != nil and work >= AmxMinWork and
                      (if canSplitCols: (HW + 15) div 16 >= nt
                       else: (totalRows + 15) div 16 >= nt)

    if canParallel:
      var j = AmxGemmJob(wp: wp, xp: xp, bp: bp, outp: outp, sp: sp,
                         N: N, IC: IC, OC: OC, HW: HW, lo: lo, hi: hi,
                         splitCols: canSplitCols)
      parallelFor(nt, amxSliceChunk[ACT, ADD], addr j)
      return

    # Main-thread cblas: thread-local single-threaded BLAS when honouring
    # single-thread execution (or when supported); otherwise Accelerate's
    # default threading on main thread only (no outer parallelFor).
    let prevMode = amxSaveBlasThreading()
    defer: amxRestoreBlasThreading(prevMode)
    if gBlasSetThreading != nil:
      setThreadLocalBlas(gBlasSetThreading, 1)
    for n in 0..<N:
      let xb = cast[ptr UncheckedArray[float32]](
        cast[uint](xp) + uint(n * IC * HW * 4))
      let ob = cast[ptr UncheckedArray[float32]](
        cast[uint](outp) + uint(n * OC * HW * 4))
      cblasSgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                 cint(OC), cint(HW), cint(IC), 1.0,
                 wp, cint(IC), xb, cint(HW), 0.0, ob, cint(HW))

    epilogueBlock[ACT, ADD](outp, bp, sp, OC, HW, 0, totalRows, 0, HW, lo, hi)

  proc amx1x1Dispatch*(xp, wp, bp, outp, sp: ptr UncheckedArray[float32],
                       N, IC, OC, HW: int, act: int, add: bool,
                       lo, hi: float32) =
    if add:
      case act
      of 1: amxConv1x1Gemm[1, true](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      of 2: amxConv1x1Gemm[2, true](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      else: amxConv1x1Gemm[0, true](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
    else:
      case act
      of 1: amxConv1x1Gemm[1, false](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      of 2: amxConv1x1Gemm[2, false](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)
      else: amxConv1x1Gemm[0, false](xp, wp, bp, outp, sp, N, IC, OC, HW, lo, hi)

  type
    AmxConv1dJob = object
      xp, wp, bp, outp, sp: ptr UncheckedArray[float32]
      N, IC, OC, KW, K, LIn, LOut: int
      sw, dw, pbW, chunkOW, nColChunks: int
      act: int
      add: bool
      lo, hi: float32

  var tlsIm2colBuf {.threadvar.}: pointer
  var tlsIm2colCap {.threadvar.}: int
  var tlsConvOutBuf {.threadvar.}: pointer
  var tlsConvOutCap {.threadvar.}: int

  proc amxConv1dChunk[ACT: static int; ADD: static bool](
      arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let j = cast[ptr AmxConv1dJob](arg)
    let n = chunk div j.nColChunks
    let c = chunk mod j.nColChunks
    let ow0 = c * j.chunkOW
    let ow1 = min(j.LOut, ow0 + j.chunkOW)
    let curOW = ow1 - ow0
    if curOW <= 0: return

    let prevMode = amxSaveBlasThreading()
    setThreadLocalBlas(gBlasSetThreading, 1)
    defer: amxRestoreBlasThreading(prevMode)

    let needColFloats = j.K * curOW
    let needOutFloats = j.OC * curOW
    if tlsIm2colCap < needColFloats:
      if tlsIm2colBuf != nil: dealloc(tlsIm2colBuf)
      tlsIm2colBuf = alloc(needColFloats * sizeof(float32))
      tlsIm2colCap = needColFloats
    if tlsConvOutCap < needOutFloats:
      if tlsConvOutBuf != nil: dealloc(tlsConvOutBuf)
      tlsConvOutBuf = alloc(needOutFloats * sizeof(float32))
      tlsConvOutCap = needOutFloats

    let colP = cast[ptr UncheckedArray[float32]](tlsIm2colBuf)
    let tmpP = cast[ptr UncheckedArray[float32]](tlsConvOutBuf)
    let K = j.K
    let sw = j.sw
    let dw = j.dw
    let LIn = j.LIn
    let LOut = j.LOut

    for ic in 0 ..< j.IC:
      let xChanBase = (n * j.IC + ic) * LIn
      for kw in 0 ..< j.KW:
        let kIdx = ic * j.KW + kw
        let dstRow = kIdx * curOW
        let pBase = ow0 * sw + kw * dw - j.pbW
        var jLo = 0
        if pBase < 0:
          jLo = (-pBase + sw - 1) div sw
          if jLo > curOW: jLo = curOW
        var jHi = curOW
        let lastP = pBase + (curOW - 1) * sw
        if lastP >= LIn:
          let rem = LIn - 1 - pBase
          if rem < 0:
            jHi = jLo
          else:
            jHi = min(curOW, int(rem div sw) + 1)
            if jHi < jLo: jHi = jLo
        if jLo > 0:
          zeroMem(addr colP[dstRow], jLo * sizeof(float32))
        if jHi < curOW:
          zeroMem(addr colP[dstRow + jHi], (curOW - jHi) * sizeof(float32))
        if jHi > jLo:
          let srcIdx = xChanBase + pBase + jLo * sw
          if sw == 1:
            copyMem(addr colP[dstRow + jLo], unsafeAddr j.xp[srcIdx],
                    (jHi - jLo) * sizeof(float32))
          else:
            var xi = srcIdx
            for jj in jLo ..< jHi:
              colP[dstRow + jj] = j.xp[xi]
              xi += sw

    cblasSgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
               cint(j.OC), cint(curOW), cint(K), 1.0,
               j.wp, cint(K), colP, cint(curOW), 0.0,
               tmpP, cint(curOW))

    let lo = j.lo
    let hi = j.hi
    for oc in 0 ..< j.OC:
      let rowOut = (n * j.OC + oc) * LOut + ow0
      let srcRow = oc * curOW
      let b = if j.bp != nil: j.bp[oc] else: 0.0'f32
      when ACT == 0 and not ADD:
        if j.bp == nil:
          copyMem(addr j.outp[rowOut], unsafeAddr tmpP[srcRow], curOW * sizeof(float32))
          continue
        for jj in 0 ..< curOW:
          j.outp[rowOut + jj] = tmpP[srcRow + jj] + b
      else:
        for jj in 0 ..< curOW:
          var v = tmpP[srcRow + jj] + b
          when ADD:
            v = v + j.sp[rowOut + jj]
          when ACT == 1:
            if v < 0.0'f32: v = 0.0'f32
          elif ACT == 2:
            if v < lo: v = lo
            elif v > hi: v = hi
          j.outp[rowOut + jj] = v

  proc amxConv1dDispatch*(xp, wp, bp, outp, sp: ptr UncheckedArray[float32],
                          N, IC, OC, LIn, LOut, KW, sw, dw, pbW: int,
                          act: int, add: bool, lo, hi: float32) =
    ## Group-1 1D convolution [N, IC, LIn] -> [N, OC, LOut] via chunked parallel
    ## im2col ([K, chunkOW] patches) + thread-local single-threaded cblas_sgemm.
    ## Only slices along output time are parallelized so long time axes stay
    ## inside cache-friendly im2col buffers instead of materialising 100M+ floats.
    let K = IC * KW
    let nt = max(1, threadCount())
    # ~2M float32 im2col elements per chunk (about 8MB per worker)
    var chunkOW = max(64, 2_000_000 div max(1, K))
    chunkOW = (chunkOW div 32) * 32
    if chunkOW < 32: chunkOW = 32
    if chunkOW > LOut: chunkOW = LOut
    var nColChunks = max(1, (LOut + chunkOW - 1) div chunkOW)
    let minChunks = min(N * nt * 2, N * LOut)
    if nColChunks < minChunks:
      let targetOW = max(32, LOut div max(1, minChunks div N))
      chunkOW = min(chunkOW, targetOW)
      nColChunks = max(1, (LOut + chunkOW - 1) div chunkOW)

    var job = AmxConv1dJob(
      xp: xp, wp: wp, bp: bp, outp: outp, sp: sp,
      N: N, IC: IC, OC: OC, KW: KW, K: K, LIn: LIn, LOut: LOut,
      sw: sw, dw: dw, pbW: pbW, chunkOW: chunkOW, nColChunks: nColChunks,
      act: act, add: add, lo: lo, hi: hi)
    let tasks = N * nColChunks
    if tasks > 1:
      if add:
        case act
        of 1: parallelFor(tasks, amxConv1dChunk[1, true], addr job)
        of 2: parallelFor(tasks, amxConv1dChunk[2, true], addr job)
        else: parallelFor(tasks, amxConv1dChunk[0, true], addr job)
      else:
        case act
        of 1: parallelFor(tasks, amxConv1dChunk[1, false], addr job)
        of 2: parallelFor(tasks, amxConv1dChunk[2, false], addr job)
        else: parallelFor(tasks, amxConv1dChunk[0, false], addr job)
    else:
      if add:
        case act
        of 1: amxConv1dChunk[1, true](addr job, 0, 1)
        of 2: amxConv1dChunk[2, true](addr job, 0, 1)
        else: amxConv1dChunk[0, true](addr job, 0, 1)
      else:
        case act
        of 1: amxConv1dChunk[1, false](addr job, 0, 1)
        of 2: amxConv1dChunk[2, false](addr job, 0, 1)
        else: amxConv1dChunk[0, false](addr job, 0, 1)

  proc cblasSgemv(order: cint, trans: cint, m, n: cint,
                  alpha: cfloat, a: pointer, lda: cint, x: pointer, incx: cint,
                  beta: cfloat, y: pointer, incy: cint)
      {.importc: "cblas_sgemv", header: "<Accelerate/Accelerate.h>".}

  proc amxSetBlasSingleThread*() {.inline, gcsafe.} =
    ## Restrict subsequent thread-local BLAS calls to one thread (for use inside
    ## outer parallelFor workers to avoid nested BLAS thread pools).
    setThreadLocalBlas(gBlasSetThreading, 1)

  proc amxRestoreBlasDefault*() {.inline, gcsafe.} =
    ## Restore Accelerate's default threading for this thread.
    setThreadLocalBlas(gBlasSetThreading, 0)

  proc amxSgemmRowMajor*(m, n, k: int, a, b, c: pointer,
                         transA = false, transB = false,
                         alpha = 1.0'f32, beta = 0.0'f32) {.inline, gcsafe.} =
    let ta = if transA: CblasTrans else: CblasNoTrans
    let tb = if transB: CblasTrans else: CblasNoTrans
    let lda = if transA: m else: k
    let ldb = if transB: k else: n
    cblasSgemm(CblasRowMajor, cint(ta), cint(tb), cint(m), cint(n), cint(k),
               cfloat(alpha), a, cint(lda), b, cint(ldb),
               cfloat(beta), c, cint(n))

  proc amxSgemvRowMajor*(m, n: int, a, x, y: pointer, trans = false) {.inline, gcsafe.} =
    ## Stored A is m x n row-major. `trans = false`: y(len m) = A * x(len n);
    ## `trans = true`: y(len n) = A^T * x(len m). Overwrites y.
    let ta = if trans: CblasTrans else: CblasNoTrans
    cblasSgemv(CblasRowMajor, cint(ta), cint(m), cint(n),
               1.0'f32, a, cint(n), x, 1.cint, 0.0'f32, y, 1.cint)

  proc amxAvailable*(): bool = gBlasSetThreading != nil