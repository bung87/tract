## Runtime auto-detected system BLAS (`cblas_sgemm`, `cblas_sgemv`) for row-major
## float32 GEMM/GEMV. Resolves symbols once at module startup via POSIX
## `dlopen`/`dlsym` or Windows `LoadLibrary` (`std/dynlib`) so tract keeps zero
## compile-time external dependencies. On Windows OpenBLAS (`libopenblas.dll` or
## `openblas.dll`) is loaded when present on the DLL search path. Disable with
## `-d:tractNoBlas`. Generic `libblas.so*` is only accepted when backed by
## OpenBLAS so reference Netlib BLAS is never selected. For outer parallelFor
## regions use `sysBlasBeginParallel` / `sysBlasWorkerSingleThread` /
## `sysBlasEndParallel` to run single-threaded BLAS per worker and restore the
## previous threading policy on the calling thread afterwards.

when defined(posix) and not defined(tractNoBlas):
  import std/strutils

type
  CblasSgemmProc = proc(order: cint, transa, transb: cint, m, n, k: cint,
                        alpha: cfloat, a: pointer, lda: cint,
                        b: pointer, ldb: cint,
                        beta: cfloat, c: pointer, ldc: cint) {.cdecl, gcsafe.}
  CblasSgemvProc = proc(order, trans: cint, m, n: cint, alpha: cfloat,
                        a: pointer, lda: cint, x: pointer, incx: cint,
                        beta: cfloat, y: pointer, incy: cint) {.cdecl, gcsafe.}
  BlasSetThreadingProc = proc(mode: cuint): cint {.cdecl, gcsafe.}
  BlasGetThreadingProc = proc(): cuint {.cdecl, gcsafe.}
  ObSetThreadsProc = proc(n: cint) {.cdecl, gcsafe.}
  ObGetThreadsProc = proc(): cint {.cdecl, gcsafe.}

when defined(posix):
  proc dlopen(filename: cstring, flags: cint): pointer {.importc, header: "<dlfcn.h>".}
  proc dlsym(handle: pointer, symbol: cstring): pointer {.importc, header: "<dlfcn.h>".}
  {.passL: "-ldl".}

const
  sbNone = 0
  sbOpenBlas = 1
  sbAccelerate = 2

var
  gSystemBlasPtr: pointer = nil
  gSystemSgemvPtr: pointer = nil
  gSysBlasKind = sbNone
  gBlasSetThreading: BlasSetThreadingProc = nil
  gBlasGetThreading: BlasGetThreadingProc = nil
  gObSetThreads: ObSetThreadsProc = nil
  gObGetThreads: ObGetThreadsProc = nil

when not defined(tractNoBlas):
  when defined(windows):
    import std/dynlib
    proc tryOpenBlas(name: string): pointer =
      result = loadLib(name)
  else:
    proc tryOpenBlas(name: string): pointer =
      result = dlopen(name.cstring, 2.cint)

  block initSysBlas:
    # On macOS prefer Accelerate (hardware AMX kernels + thread-local BLASSetThreading)
    # ahead of any Homebrew OpenBLAS, whose global pthread pool oversubscribes our pool.
    when defined(macosx):
      const candidates = [
        "/System/Library/Frameworks/Accelerate.framework/Accelerate",
        "libopenblas.0.dylib", "libopenblas.dylib",
        "/opt/homebrew/opt/openblas/lib/libopenblas.0.dylib",
        "/usr/local/opt/openblas/lib/libopenblas.0.dylib",
        "libopenblas.so.0", "libopenblas.so"
      ]
    elif defined(windows):
      const candidates = ["libopenblas.dll", "openblas.dll"]
    else:
      const candidates = [
        "libopenblas.so.0", "libopenblas.so",
        "libblas.so.3", "libblas.so"
      ]
    when defined(windows):
      template symAt(h: pointer, s: cstring): pointer =
        symAddr(cast[LibHandle](h), s)
    else:
      template symAt(h: pointer, s: cstring): pointer =
        dlsym(h, s)
    var handle: pointer = nil
    var kind = sbNone
    for name in candidates:
      let h = tryOpenBlas(name)
      if h == nil: continue
      if symAt(h, "cblas_sgemm") == nil: continue
      var obSet = cast[pointer](symAt(h, "openblas_set_num_threads"))
      var obGet = cast[pointer](symAt(h, "openblas_get_num_threads"))
      if obSet != nil and obGet != nil:
        handle = h
        kind = sbOpenBlas
        gObSetThreads = cast[ObSetThreadsProc](obSet)
        gObGetThreads = cast[ObGetThreadsProc](obGet)
        break
      when not defined(windows):
        if "libblas.so" in name:
          # Generic libblas soname without OpenBLAS symbols is reference BLAS.
          continue
      let setT = cast[BlasSetThreadingProc](symAt(h, "BLASSetThreading"))
      let getT = cast[BlasGetThreadingProc](symAt(h, "BLASGetThreading"))
      if setT != nil and getT != nil:
        kind = sbAccelerate
        gBlasSetThreading = setT
        gBlasGetThreading = getT
      else:
        kind = sbNone
      handle = h
      break
    if handle != nil:
      when defined(windows):
        gSystemBlasPtr = symAddr(cast[LibHandle](handle), "cblas_sgemm")
        gSystemSgemvPtr = symAddr(cast[LibHandle](handle), "cblas_sgemv")
      else:
        gSystemBlasPtr = dlsym(handle, "cblas_sgemm")
        gSystemSgemvPtr = dlsym(handle, "cblas_sgemv")
      gSysBlasKind = kind

proc systemBlasAvailable*(): bool {.inline, gcsafe.} =
  gSystemBlasPtr != nil

proc systemSgemvAvailable*(): bool {.inline, gcsafe.} =
  gSystemSgemvPtr != nil

proc sysBlasHasThreadControl*(): bool {.inline, gcsafe.} =
  ## True when outer parallelFor loops can force single-threaded BLAS calls.
  gSysBlasKind in {sbOpenBlas, sbAccelerate}

proc sysSgemmRowMajorLd*(m, n, k: int, a, b, c: pointer,
                         lda, ldb, ldc: int,
                         transA = false, transB = false,
                         alpha = 1.0'f32, beta = 0.0'f32) {.inline, gcsafe.} =
  let ta = (if transA: 112.cint else: 111.cint)
  let tb = (if transB: 112.cint else: 111.cint)
  cast[CblasSgemmProc](gSystemBlasPtr)(101.cint, ta, tb, m.cint, n.cint, k.cint,
                                     cfloat(alpha), a, lda.cint, b, ldb.cint,
                                     cfloat(beta), c, ldc.cint)

proc sysSgemmRowMajor*(m, n, k: int, a, b, c: pointer,
                       transA = false, transB = false,
                       alpha = 1.0'f32, beta = 0.0'f32) {.inline, gcsafe.} =
  let lda = (if transA: m else: k)
  let ldb = (if transB: k else: n)
  sysSgemmRowMajorLd(m, n, k, a, b, c, lda, ldb, n, transA, transB, alpha, beta)

proc sysSgemvRowMajor*(matrixRows, matrixCols: int, a, x, y: pointer,
                       trans = false, alpha = 1.0'f32, beta = 0.0'f32) {.inline, gcsafe.} =
  ## Stored matrix A is matrixRows x matrixCols row-major. With `trans = false`,
  ## `y(matrixRows) = alpha * A * x(matrixCols) + beta * y`; with `trans = true`,
  ## `y(matrixCols) = alpha * A^T * x(matrixRows) + beta * y`.
  let ta = (if trans: 112.cint else: 111.cint)
  cast[CblasSgemvProc](gSystemSgemvPtr)(101.cint, ta, matrixRows.cint, matrixCols.cint,
                                      cfloat(alpha), a, matrixCols.cint, x, 1.cint,
                                      cfloat(beta), y, 1.cint)

proc sysBlasBeginParallel*(): int {.gcsafe.} =
  ## Called on the main thread before dispatching outer parallelFor work.
  ## Returns an opaque token for `sysBlasEndParallel` (-1 if unsupported).
  case gSysBlasKind
  of sbOpenBlas:
    let prev = gObGetThreads()
    if prev != 1: gObSetThreads(1.cint)
    result = prev
  of sbAccelerate:
    let prev = gBlasGetThreading()
    discard gBlasSetThreading(1.cuint)
    result = int(prev)
  else:
    result = -1

proc sysBlasWorkerSingleThread*() {.inline, gcsafe.} =
  ## Called at the start of each worker chunk callback (also runs on main).
  if gSysBlasKind == sbAccelerate:
    discard gBlasSetThreading(1.cuint)

proc sysBlasEndParallel*(token: int) {.gcsafe.} =
  ## Restores the threading mode saved by `sysBlasBeginParallel` on main thread.
  case gSysBlasKind
  of sbOpenBlas:
    if token > 0 and token != 1: gObSetThreads(token.cint)
  of sbAccelerate:
    if token >= 0: discard gBlasSetThreading(token.cuint)
  else:
    discard
