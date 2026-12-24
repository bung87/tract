## Runtime auto-detected system BLAS (`cblas_sgemm`) for row-major float32 GEMM.
##
## Resolves `cblas_sgemm` via POSIX `dlopen`/`dlsym` once at module startup so
## tract keeps zero compile-time external dependencies and automatic per-platform
## behavior: a shared BLAS (OpenBLAS / Accelerate) found at runtime is used;
## otherwise callers fall back to pure-Nim kernels. Disable explicitly with
## `-d:tractNoBlas`. BLAS thread count follows `OPENBLAS_NUM_THREADS` (or BLAS
## default); calls run sequentially on the calling thread.

type CblasSgemmProc = proc(order: cint, transa, transb: cint, m, n, k: cint,
                          alpha: cfloat, a: pointer, lda: cint,
                          b: pointer, ldb: cint,
                          beta: cfloat, c: pointer, ldc: cint) {.cdecl, gcsafe.}

when defined(posix):
  proc dlopen(filename: cstring, flags: cint): pointer {.importc, header: "<dlfcn.h>".}
  proc dlsym(handle: pointer, symbol: cstring): pointer {.importc, header: "<dlfcn.h>".}
  {.passL: "-ldl".}

proc resolveSystemBlas(): pointer =
  when defined(tractNoBlas):
    result = nil
  elif defined(posix):
    const candidates = [
      "libopenblas.so.0", "libopenblas.so",
      "libopenblas64_.so.0",
      "libblas.so.3", "libblas.so",
      "/System/Library/Frameworks/Accelerate.framework/Accelerate"
    ]
    for name in candidates:
      let h = dlopen(name.cstring, 2.cint)  # RTLD_NOW
      if h != nil:
        let sym = dlsym(h, "cblas_sgemm")
        if sym != nil:
          return sym
    result = nil
  else:
    result = nil

var gSystemBlasPtr: pointer = resolveSystemBlas()

proc systemBlasAvailable*(): bool {.inline, gcsafe.} =
  gSystemBlasPtr != nil

proc sysSgemmRowMajor*(m, n, k: int, a, b, c: pointer,
                       transA = false, transB = false,
                       alpha = 1.0'f32, beta = 0.0'f32) {.inline, gcsafe.} =
  let ta = (if transA: 112.cint else: 111.cint)
  let tb = (if transB: 112.cint else: 111.cint)
  let lda = (if transA: m else: k).cint
  let ldb = (if transB: k else: n).cint
  cast[CblasSgemmProc](gSystemBlasPtr)(101.cint, ta, tb, m.cint, n.cint, k.cint,
                                     cfloat(alpha), a, lda, b, ldb,
                                     cfloat(beta), c, n.cint)
