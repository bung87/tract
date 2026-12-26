## Runtime CPU feature dispatch for x86 SIMD kernels built with GCC/clang
## per-function target attributes. Binaries stay portable across x86 CPUs:
## functions marked with `target("avx2,fma")` or `target("avx512f,fma")` are
## only called when the CPU reports support for those features. Compile with
## `-d:tractNoAvx2` to disable (also covers AVX-512) for testing baseline paths.

when (defined(amd64) or defined(i386)) and (defined(gcc) or defined(clang)) and
     not defined(tractNoAvx2):
  const x86TargetSupported* = true
  {.emit: """
  static int tractX86SimdLevel(void) {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma"))
      return 3;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
      return 2;
    return 0;
  }
  """.}
  proc tractX86SimdLevelC(): cint {.importc: "tractX86SimdLevel", nodecl, gcsafe.}
  let gX86SimdLevel {.global.} = int(tractX86SimdLevelC())
else:
  const x86TargetSupported* = false

proc x86SimdLevel*(): int {.inline.} =
  ## 3 = AVX-512F + FMA, 2 = AVX2 + FMA, 0 = baseline (or disabled/compiler unsupported).
  when x86TargetSupported:
    result = gX86SimdLevel
  else:
    result = 0
