## Persistent worker pool for data-parallel CPU kernels.
##
## `parallelFor` distributes `nChunks` independent work items dynamically across
## the calling thread and a pool of OS threads that is created lazily on first
## use and lives until process exit. `parallelRange` is a convenience wrapper
## that splits `n` items into contiguous blocks sized for dynamic load balancing.
##
## Work item callbacks and their arguments are plain pointers: workers should
## not touch GC-managed shared state and callers hand over raw element pointers
## into tensors that stay alive for the duration of the call. Callbacks must not
## call `parallelFor` recursively. If a callback raises an exception, chunk
## execution is stopped and `parallelFor` raises `ValueError` on the calling
## thread after every worker has left the job.
##
## Multiple host threads may run `parallelFor` concurrently without serializing
## on a global dispatch lock: each call publishes an independent job descriptor
## into a compact active-job table. Workers acquire a reference-counted handle
## to a job under a short spinlock only while picking a job (never per chunk),
## claim chunks through the job's atomic ticket counter, and release their
## reference after leaving. A caller returns and recycles its job descriptor
## only once the job is unpublished and no worker holds a reference to it.
## Workers spin briefly on a shared generation counter before sleeping on a
## condition variable so back-to-back layer dispatches avoid syscalls while idle
## pools block cleanly.
import std/[locks, typedthreads, cpuinfo, os, strutils, exitprocs, atomics]

const tractDefaultThreads {.intdefine.}: int = 0

type
  ChunkProc* = proc (arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.}
  RangeProc* = proc (arg: pointer, lo, hi: int) {.nimcall, gcsafe.}

when compileOption("threads"):
  const
    SpinLimit = 300_000
    MainSpinLimit = 400_000
    MaxConcurrentJobs = 64
    MaxPoolThreads = 64

  type
    WorkerArg = object
      id: int

    JobDesc = object
      fn: ChunkProc
      arg: pointer
      nChunks: int
      maxWorkers: int
      cacheNext: ptr JobDesc   # owner-only thread-local free list link
      nextChunk: Atomic[int]
      refs: Atomic[int]        # 1 owner reference plus 1 per active worker
      failed: Atomic[int]

    PoolState = object
      mutex: Lock              # sleep/wake slow path only
      startCond: Cond          # idle workers wait here
      doneCond: Cond           # job owners wait here when their job runs long
      nextGen: Atomic[uint64]  # bumped on every published job
      nSleepers: Atomic[int]
      shutdown: Atomic[int]

    RangeJob = object
      fn: RangeProc
      arg: pointer
      n, step: int

  var
    gPool {.global.}: PoolState
    gWorkers: seq[Thread[WorkerArg]]  # main/init path only under gInitLock
    gPoolReady {.global.}: Atomic[bool]
    gLocksInited {.global.}: bool
    gSpinLimit {.global.}: int = SpinLimit
    gRequested {.global.}: int = 0    # 0 means auto-detect
    gCachedThreads {.global.}: int = 0
    gPoolThreads {.global.}: int = 1  # physical pool size incl. main caller slot
    gInitLock {.global.}: Lock        # init/shutdown/setThreadCount only
    gActiveLock {.global.}: Atomic[int]  # spinlock protecting gActiveJobs
    gActiveJobs {.global.}: array[MaxConcurrentJobs, ptr JobDesc]
    gActiveCount {.global.}: int
    tlJobCache {.threadvar.}: ptr JobDesc   # owner-only list of unused JobDescs
    tlJobCacheDepth {.threadvar.}: int

  initLock(gInitLock)

  proc lockActive() {.inline.} =
    while true:
      var expected = 0
      if gActiveLock.compareExchange(expected, 1, moAcquire, moRelaxed):
        return
      cpuRelax()

  proc unlockActive() {.inline.} =
    gActiveLock.store(0, moRelease)

  proc readEnvThreads(): int =
    let env = getEnv("TRACT_THREADS")
    if env.len == 0: return 0
    try:
      let v = parseInt(env.strip())
      if v > 0: return min(v, MaxPoolThreads)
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
      if result == 0 and tractDefaultThreads > 0:
        result = tractDefaultThreads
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
    result = min(max(1, result), MaxPoolThreads)
    gCachedThreads = result

  proc setThreadCount*(n: int) =
    ## Request the number of threads used by `parallelFor` / `parallelRange`
    ## (main thread included; 1 disables parallelism). Before pool startup this
    ## also selects how many worker threads are created. After pool startup the
    ## physical worker threads are fixed, but subsequent jobs still cap their
    ## per-job concurrency to the requested thread count. Values are clamped to
    ## `1 .. 64`.
    acquire(gInitLock)
    let clamped = min(max(1, n), MaxPoolThreads)
    gRequested = clamped
    gCachedThreads = clamped
    release(gInitLock)

  proc threadCount*(): int =
    ## Effective thread count requested for a parallel region (main included).
    resolvedThreads()

  proc tryAcquireJob(workerId: int): ptr JobDesc {.nimcall, gcsafe.} =
    result = nil
    lockActive()
    let n = gActiveCount
    if n > 0:
      let start = workerId mod n
      for k in 0 ..< n:
        let j = gActiveJobs[(start + k) mod n]
        if j.nextChunk.load(moRelaxed) < j.nChunks and
           j.refs.load(moRelaxed) - 1 < j.maxWorkers:
          discard j.refs.fetchAdd(1, moRelaxed)
          unlockActive()
          return j
    unlockActive()

  proc workerMain(arg: WorkerArg) {.thread.} =
    let workerId = arg.id
    while true:
      if gPool.shutdown.load(moRelaxed) != 0: return
      let idleGen = gPool.nextGen.load(moAcquire)
      let job = tryAcquireJob(workerId)
      if job != nil:
        let fn = job.fn
        let jarg = job.arg
        let total = job.nChunks
        while job.failed.load(moRelaxed) == 0:
          let idx = job.nextChunk.fetchAdd(1, moRelaxed)
          if idx >= total: break
          try:
            fn(jarg, idx, total)
          except Exception:
            discard job.failed.fetchOr(1, moRelaxed)
            break
        let prev = job.refs.fetchSub(1, moAcquireRelease)
        if prev == 2:
          # Last worker left while owner still holds its reference: wake any
          # owner sleeping on doneCond (spurious wakeups re-check predicates).
          acquire(gPool.mutex)
          broadcast(gPool.doneCond)
          release(gPool.mutex)
        continue

      # No job acquired. Spin briefly on generation changes without touching
      # gActiveLock, then block on startCond with a seq-cst store/load handshake.
      var spins = 0
      var sawNewGen = false
      while spins < gSpinLimit:
        if gPool.shutdown.load(moRelaxed) != 0: return
        if gPool.nextGen.load(moAcquire) != idleGen:
          sawNewGen = true
          break
        cpuRelax()
        inc spins
      if sawNewGen: continue

      acquire(gPool.mutex)
      discard gPool.nSleepers.fetchAdd(1, moSequentiallyConsistent)
      while gPool.nextGen.load(moSequentiallyConsistent) == idleGen and
            gPool.shutdown.load(moRelaxed) == 0:
        wait(gPool.startCond, gPool.mutex)
      discard gPool.nSleepers.fetchSub(1, moSequentiallyConsistent)
      release(gPool.mutex)

  proc shutdownPool() =
    acquire(gInitLock)
    if not gPoolReady.load(moRelaxed):
      release(gInitLock)
      return
    gPool.shutdown.store(1, moRelease)
    acquire(gPool.mutex)
    broadcast(gPool.startCond)
    release(gPool.mutex)
    for i in 0..<gWorkers.len:
      joinThread(gWorkers[i])
    gWorkers.setLen(0)
    gPoolReady.store(false, moRelease)
    release(gInitLock)

  proc ensurePool() {.gcsafe.} =
    if gPoolReady.load(moAcquire): return
    acquire(gInitLock)
    defer: release(gInitLock)
    if gPoolReady.load(moRelaxed): return
    {.cast(gcsafe).}:
      if not gLocksInited:
        initLock(gPool.mutex)
        initCond(gPool.startCond)
        initCond(gPool.doneCond)
        gLocksInited = true
      gPool.nextGen.store(0, moRelaxed)
      gPool.nSleepers.store(0, moRelaxed)
      gPool.shutdown.store(0, moRelaxed)
      let nt = resolvedThreads()
      if nt >= 32: gSpinLimit = 30_000
      gWorkers = newSeq[Thread[WorkerArg]](nt - 1)
      for i in 0..<nt - 1:
        createThread(gWorkers[i], workerMain, WorkerArg(id: i))
      gPoolThreads = nt
      gPoolReady.store(true, moRelease)
      addExitProc(shutdownPool)

  proc unpublishJob(job: ptr JobDesc) =
    lockActive()
    for i in 0 ..< gActiveCount:
      if gActiveJobs[i] == job:
        dec gActiveCount
        gActiveJobs[i] = gActiveJobs[gActiveCount]
        gActiveJobs[gActiveCount] = nil
        break
    unlockActive()

  proc waitWorkersDone(job: ptr JobDesc) =
    var spins = 0
    while job.refs.load(moAcquire) != 1 and spins < MainSpinLimit:
      cpuRelax()
      inc spins
    if job.refs.load(moAcquire) != 1:
      acquire(gPool.mutex)
      while job.refs.load(moAcquire) != 1:
        wait(gPool.doneCond, gPool.mutex)
      release(gPool.mutex)

  proc parallelFor*(nChunks: int, fn: ChunkProc, arg: pointer) {.gcsafe.} =
    ## Run `fn(arg, chunk, nChunks)` once for every `chunk` in `0 ..< nChunks`,
    ## dynamically claimed by the calling thread and the shared worker pool.
    ## Concurrent host threads may call this simultaneously; jobs then share
    ## the pool's worker threads rather than waiting on a global dispatch lock.
    if nChunks <= 0: return
    let nt = resolvedThreads()
    if nChunks == 1 or nt <= 1:
      for c in 0..<nChunks:
        fn(arg, c, nChunks)
      return
    ensurePool()
    let physWorkers = gPoolThreads - 1
    let maxWorkers = min(physWorkers, nt - 1)
    if maxWorkers <= 0:
      for c in 0..<nChunks:
        fn(arg, c, nChunks)
      return

    {.cast(gcsafe).}:
      var job: ptr JobDesc
      if tlJobCache != nil:
        job = tlJobCache
        tlJobCache = job.cacheNext
        dec tlJobCacheDepth
      else:
        job = create(JobDesc)
      job.fn = fn
      job.arg = arg
      job.nChunks = nChunks
      job.maxWorkers = maxWorkers
      job.cacheNext = nil
      job.nextChunk.store(0, moRelaxed)
      job.refs.store(1, moRelaxed)
      job.failed.store(0, moRelaxed)

      var published = false
      lockActive()
      if gActiveCount < MaxConcurrentJobs:
        gActiveJobs[gActiveCount] = job
        inc gActiveCount
        published = true
      unlockActive()

      if published:
        discard gPool.nextGen.fetchAdd(1, moSequentiallyConsistent)
        if gPool.nSleepers.load(moSequentiallyConsistent) > 0:
          acquire(gPool.mutex)
          broadcast(gPool.startCond)
          release(gPool.mutex)

      try:
        while job.failed.load(moRelaxed) == 0:
          let idx = job.nextChunk.fetchAdd(1, moRelaxed)
          if idx >= nChunks: break
          try:
            fn(arg, idx, nChunks)
          except Exception:
            discard job.failed.fetchOr(1, moRelaxed)
            break
      finally:
        if published:
          unpublishJob(job)
          waitWorkersDone(job)
            # Worker references are all gone (or job was never published), so
        # no worker can touch `job` once we recycle or free it here.
        let failed = job.failed.load(moRelaxed)
        if tlJobCacheDepth < 8:
          job.cacheNext = tlJobCache
          tlJobCache = job
          inc tlJobCacheDepth
        else:
          dealloc(job)
        if failed != 0:
          raise newException(ValueError, "parallelFor chunk callback raised an exception")

  proc rangeChunkProc(arg: pointer, chunk, nChunks: int) {.nimcall, gcsafe.} =
    let rj = cast[ptr RangeJob](arg)
    let lo = chunk * rj.step
    let hi = min(rj.n, lo + rj.step)
    if lo < hi:
      rj.fn(rj.arg, lo, hi)

  proc parallelRange*(n: int, minGrain: int, fn: RangeProc, arg: pointer) {.gcsafe.} =
    ## Run `fn(arg, lo, hi)` over contiguous sub-ranges covering `0 ..< n`
    ## exactly once, distributing blocks dynamically between the calling
    ## thread and the pool. Blocks are at least `minGrain` items (and at most
    ## `max(minGrain, ceil(n / (16 * threadCount())))` items when larger blocks
    ## allow ~16 tasks per thread) to keep ticket overhead small while still
    ## balancing uneven per-block costs. `n <= 0` does nothing.
    if n <= 0: return
    let nt = max(1, resolvedThreads())
    let targetBlocks = nt * 16
    let step = max(max(1, minGrain), (n + targetBlocks - 1) div targetBlocks)
    let nChunks = (n + step - 1) div step
    if nChunks <= 1 or nt <= 1:
      fn(arg, 0, n)
      return
    var rj = RangeJob(fn: fn, arg: arg, n: n, step: step)
    parallelFor(nChunks, rangeChunkProc, addr rj)

else:
  proc setThreadCount*(n: int) = discard
  proc threadCount*(): int = 1
  proc parallelFor*(nChunks: int, fn: ChunkProc, arg: pointer) =
    if nChunks <= 0: return
    for c in 0..<nChunks:
      fn(arg, c, nChunks)
  proc parallelRange*(n: int, minGrain: int, fn: RangeProc, arg: pointer) =
    if n <= 0: return
    fn(arg, 0, n)
