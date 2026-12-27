## Minimal persistent worker pool for data-parallel CPU kernels.
##
## `parallelFor` distributes `nChunks` independent work items across a pool of
## OS threads that is created lazily on first use and lives until process exit.
## Work item callbacks and their arguments are plain pointers: workers never
## allocate GC memory nor touch ref objects, so callers hand over raw element
## pointers into tensors that stay alive for the duration of the call.
##
## The hot dispatch/join path is lock-free. A single 64-bit atomic `gate` packs
## the job generation (top 48 bits), a closed flag and a main-sleeping flag
## (bits 11 and 10), and the number of workers currently inside the job
## (low 10 bits). Workers claim chunks with an atomic ticket counter and signal job
## completion by dropping their count from `gate` (no per-chunk atomics needed
## beyond claiming). Both sides spin briefly before falling back to condition
## variables, so back-to-back layer dispatches complete in ~1 us without
## syscalls, while long jobs and idle pools still block cleanly. Multiple host
## threads may call `parallelFor` concurrently; external dispatches are
## serialized on `gDispatchLock` so the shared pool runs one job at a time.
## `parallelFor` callbacks themselves must not call `parallelFor` recursively.
import std/[locks, typedthreads, cpuinfo, os, strutils, exitprocs, atomics]

type
  ChunkProc* = proc (arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.}

when compileOption("threads"):
  const
    SpinLimit = 300_000      # worker idle spins before sleeping on startCond
    MainSpinLimit = 400_000  # main spins on job completion before waiting on doneCond
    CountMask: uint64 = 0x3FF'u64
    MainWaitingBit: uint64 = 1'u64 shl 10
    ClosedBit: uint64 = 1'u64 shl 11
    GenShift = 16

  type
    WorkerArg = object
      id: int

    PoolState = object
      mutex: Lock              # slow sleep/wake path only
      startCond: Cond          # idle workers wait here
      doneCond: Cond           # main waits here if a job runs long
      jobFn: ChunkProc         # valid while a job generation is open
      jobArg: pointer
      jobChunks: int
      nextChunk: Atomic[int]
      gate: Atomic[uint64]     # gen << 48 | flags | worker count
      nSleepers: Atomic[int]   # workers in (or entering) startCond wait
      shutdown: Atomic[int]

  var
    gPool {.global.}: PoolState
    gWorkers: seq[Thread[WorkerArg]]   # main-thread only, never touched by workers
    gInit {.global.}: bool
    gSpinLimit {.global.}: int = SpinLimit
    gRequested {.global.}: int = 0   # 0 means auto-detect
    gCachedThreads {.global.}: int = 0
    gDispatchLock {.global.}: Lock

  initLock(gDispatchLock)

  proc readEnvThreads(): int =
    let env = getEnv("TRACT_THREADS")
    if env.len == 0: return 0
    try:
      let v = parseInt(env.strip())
      if v > 0: return min(v, 64)
    except ValueError:
      discard
    0

  when defined(macosx):
    proc sysctlbyname(name: cstring, oldp: pointer, oldlenp: pointer,
                      newp: pointer, newlen: csize_t): cint
        {.importc, header: "<sys/sysctl.h>".}

    proc performanceCoreCount(): int =
      ## Number of performance cores on Apple Silicon (0 if unavailable, e.g.
      ## on Intel Macs). Using only the performance cluster avoids spreading
      ## latency-sensitive work over the slower efficiency cores.
      var v: int32 = 0
      var sz = csize_t(sizeof(v))
      if sysctlbyname("hw.perflevel0.logicalcpu", addr v, addr sz, nil, 0) == 0 and v > 0:
        result = int(v)
      else:
        result = 0
  elif defined(linux):
    proc performanceCoreCount(): int = 0
    {.emit: """
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int tractLinuxAffinityCpus(void) {
  cpu_set_t set;
  memset(&set, 0, sizeof(set));
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    const unsigned char *p = (const unsigned char *)&set;
    int n = 0;
    for (size_t i = 0; i < sizeof(set); i++) {
      unsigned char b = p[i];
      while (b) { b = (unsigned char)(b & (unsigned char)(b - 1)); n++; }
    }
    if (n > 0) return n;
  }
  return 0;
}
static int tractLinuxCgroupCpuQuota(void) {
  FILE *f = fopen("/sys/fs/cgroup/cpu.max", "r");
  if (f != NULL) {
    char qbuf[32];
    long period = 0;
    if (fscanf(f, "%31s %ld", qbuf, &period) == 2 && period > 0 && strcmp(qbuf, "max") != 0) {
      long quota = atol(qbuf);
      fclose(f);
      if (quota > 0) {
        long c = (quota + period - 1) / period;
        return (int)(c < 1 ? 1 : c);
      }
    } else {
      fclose(f);
    }
  }
  f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
  if (f != NULL) {
    long quota = 0, period = 100000;
    if (fscanf(f, "%ld", &quota) == 1 && quota > 0) {
      fclose(f);
      f = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
      if (f != NULL) {
        long p = 0;
        if (fscanf(f, "%ld", &p) == 1 && p > 0) period = p;
        fclose(f);
      }
      long c = (quota + period - 1) / period;
      return (int)(c < 1 ? 1 : c);
    }
    fclose(f);
  }
  return 0;
}
""".}
    proc linuxAffinityCpus(): cint {.importc: "tractLinuxAffinityCpus", nodecl.}
    proc linuxCgroupCpuQuota(): cint {.importc: "tractLinuxCgroupCpuQuota", nodecl.}
  else:
    proc performanceCoreCount(): int = 0

  proc resolvedThreads(): int =
    if gCachedThreads > 0: return gCachedThreads
    if gRequested > 0: result = gRequested
    else:
      result = readEnvThreads()
      if result == 0:
        result = performanceCoreCount()
      when defined(linux):
        # Respect container cpusets and CPU bandwidth quotas rather than
        # spawning host-wide hyperthread counts inside constrained cgroups.
        let aff = int(linuxAffinityCpus())
        let quota = int(linuxCgroupCpuQuota())
        if aff > 0: result = if result > 0: min(result, aff) else: aff
        if quota > 0: result = if result > 0: min(result, quota) else: quota
      if result == 0:
        result = countProcessors()
    result = max(1, result)
    gCachedThreads = result

  proc setThreadCount*(n: int) =
    ## Request the number of threads used by `parallelFor` (1 disables
    ## parallelism). Has no effect once the worker pool has been started.
    acquire(gDispatchLock)
    defer: release(gDispatchLock)
    gRequested = max(1, n)
    gCachedThreads = gRequested

  proc threadCount*(): int =
    ## Effective number of threads (main thread included).
    resolvedThreads()

  proc workerMain(arg: WorkerArg) {.thread.} =
    var seenGen: uint64 = 0
    while true:
      if gPool.shutdown.load(moRelaxed) != 0: return
      # Fast spin path: wait for the generation in `gate` to advance.
      var spins = 0
      while (gPool.gate.load(moAcquire) shr GenShift) == seenGen:
        if gPool.shutdown.load(moRelaxed) != 0: return
        if spins < gSpinLimit:
          cpuRelax()
          inc spins
        else:
          # Slow path: block on startCond. `sleeping` is incremented and the
          # predicate re-checked with seq_cst ops under the mutex so a job
          # published concurrently with falling asleep is never missed.
          acquire(gPool.mutex)
          discard gPool.nSleepers.fetchAdd(1, moSequentiallyConsistent)
          while (gPool.gate.load(moSequentiallyConsistent) shr GenShift) == seenGen and
                gPool.shutdown.load(moRelaxed) == 0:
            wait(gPool.startCond, gPool.mutex)
          discard gPool.nSleepers.fetchSub(1, moSequentiallyConsistent)
          release(gPool.mutex)
          spins = 0
          if gPool.shutdown.load(moRelaxed) != 0: return
          if (gPool.gate.load(moAcquire) shr GenShift) != seenGen: break
          spins = 0

      # Try to join the open job generation. A job closed by main (closed bit
      # set) or an already-processed generation is skipped without touching
      # any job fields.
      var g = gPool.gate.load(moAcquire)
      var joined = false
      while true:
        let gen = g shr GenShift
        if gen == seenGen or (g and ClosedBit) != 0: break
        if gPool.gate.compareExchange(g, g + 1'u64, moAcquire, moRelaxed):
          joined = true
          seenGen = gen
          break
        # compareExchange wrote the current gate into `g`; loop re-checks it.

      if not joined:
        # Job was already closed (or generation already handled). Record the
        # skipped generation so the outer loop waits on a NEW generation and
        # re-checks `shutdown` (and can sleep on startCond) instead of spinning.
        seenGen = g shr GenShift
        continue

      let fn = gPool.jobFn
      let jarg = gPool.jobArg
      let total = gPool.jobChunks
      while true:
        let idx = gPool.nextChunk.fetchAdd(1, moRelaxed)
        if idx >= total: break
        fn(jarg, idx, total)
      let prev = gPool.gate.fetchSub(1'u64, moRelease)
      if (prev and CountMask) == 1'u64 and (prev and MainWaitingBit) != 0'u64:
        # We dropped the count to zero and main is (or is about to be) asleep
        # on doneCond; signal it under the mutex to avoid a lost wakeup.
        acquire(gPool.mutex)
        signal(gPool.doneCond)
        release(gPool.mutex)

  proc shutdownPool() =
    if not gInit: return
    acquire(gPool.mutex)
    gPool.shutdown.store(1, moRelease)
    broadcast(gPool.startCond)
    release(gPool.mutex)
    for i in 0..<gWorkers.len:
      joinThread(gWorkers[i])
    gWorkers.setLen(0)
    gInit = false

  proc ensurePool() =
    if gInit: return
    initLock(gPool.mutex)
    initCond(gPool.startCond)
    initCond(gPool.doneCond)
    gPool.gate.store(0, moRelaxed)
    gPool.nSleepers.store(0, moRelaxed)
    gPool.nextChunk.store(0, moRelaxed)
    gPool.shutdown.store(0, moRelaxed)
    let nt = resolvedThreads()
    if nt >= 32: gSpinLimit = 30_000
    gWorkers = newSeq[Thread[WorkerArg]](nt - 1)
    for i in 0..<nt - 1:
      createThread(gWorkers[i], workerMain, WorkerArg(id: i))
    gInit = true
    addExitProc(shutdownPool)

  proc parallelFor*(nChunks: int, fn: ChunkProc, arg: pointer) {.gcsafe.} =
    ## Run `fn(arg, chunk, nChunks)` for every `chunk` in `0 ..< nChunks`,
    ## distributing chunks dynamically between the calling thread and the
    ## worker pool. Safe for concurrent calls from multiple host threads
    ## (dispatches are serialized). Falls back to a plain loop when only one
    ## thread is configured or there is a single chunk.
    {.cast(gcsafe).}:
      acquire(gDispatchLock)
      defer: release(gDispatchLock)
      if nChunks <= 0: return
      if nChunks == 1 or resolvedThreads() <= 1:
        for c in 0..<nChunks:
          fn(arg, c, nChunks)
        return
      ensurePool()
      # Publish job fields before opening a fresh generation in `gate`.
      gPool.jobFn = fn
      gPool.jobArg = arg
      gPool.jobChunks = nChunks
      gPool.nextChunk.store(0, moRelaxed)
      let prevGen = gPool.gate.load(moRelaxed) shr GenShift
      gPool.gate.store((prevGen + 1) shl GenShift, moSequentiallyConsistent)
      if gPool.nSleepers.load(moSequentiallyConsistent) > 0:
        acquire(gPool.mutex)
        broadcast(gPool.startCond)
        release(gPool.mutex)

      # Main thread participates in claiming and executing chunks.
      while true:
        let idx = gPool.nextChunk.fetchAdd(1, moRelaxed)
        if idx >= nChunks: break
        fn(arg, idx, nChunks)

      # Close the generation to late-joining workers, then wait for the workers
      # that joined it to leave. Hot path spins without touching the mutex.
      discard gPool.gate.fetchOr(ClosedBit, moAcquireRelease)
      var spins = 0
      while (gPool.gate.load(moAcquire) and CountMask) != 0'u64:
        if spins < MainSpinLimit:
          cpuRelax()
          inc spins
        else:
          acquire(gPool.mutex)
          discard gPool.gate.fetchOr(MainWaitingBit, moRelaxed)
          while (gPool.gate.load(moAcquire) and CountMask) != 0'u64:
            wait(gPool.doneCond, gPool.mutex)
          release(gPool.mutex)
          break

else:
  proc setThreadCount*(n: int) = discard
  proc threadCount*(): int = 1
  proc parallelFor*(nChunks: int, fn: ChunkProc, arg: pointer) =
    if nChunks <= 0: return
    for c in 0..<nChunks:
      fn(arg, c, nChunks)
