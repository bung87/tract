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
    AmxColSplitHw = 256
    AmxMinWork = 262_144  # MACs per launch threshold for outer parallel GEMM

  proc cblasSgemm(order: cint, transa, transb: cint, m, n, k: cint,
                  alpha: cfloat, a: pointer, lda: cint, b: pointer, ldb: cint,
                  beta: cfloat, c: pointer, ldc: cint)
      {.importc: "cblas_sgemm", header: "<Accelerate/Accelerate.h>".}

  proc dlopen(filename: cstring, flags: cint): pointer {.importc, header: "<dlfcn.h>".}
  proc dlsym(handle: pointer, symbol: cstring): pointer {.importc, header: "<dlfcn.h>".}

  type BlasSetThreadingProc = proc(mode: cuint): cint {.cdecl, gcsafe.}

  proc resolveSetThreading(): pointer =
    ## Resolve `BLASSetThreading` (macOS 15+) dynamically so binaries also run
    ## on older macOS versions where the symbol may be absent.
    let h = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", 2)
    if h != nil:
      let sym = dlsym(h, "BLASSetThreading")
      if sym != nil:
        return sym
    nil

  # Resolved once on the main thread during program startup; read-only after.
  var gBlasSetThreading: pointer = resolveSetThreading()

  proc setThreadLocalBlas(p: pointer, mode: cuint) {.inline, gcsafe.} =
    if p != nil:
      discard cast[BlasSetThreadingProc](p)(mode)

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
    setThreadLocalBlas(gBlasSetThreading, 1)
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

  proc amxAvailable*(): bool = gBlasSetThreading != nil