## CPU runtime: turns an optimized `Model` into a runnable plan and executes it.
import errors, tensor, model, optim, execplan
export execplan

type
  Runnable* = ref object
    model*: Model

  State* = ref object
    runnable*: Runnable
    planCache*: PlanCache

  Runtime* = ref object
    name*: string

proc intoRunnable*(model: Model): Runnable =
  ## Optimize the model and wrap it into a runnable plan.
  Runnable(model: optimizeModel(model))

proc runtimeForName*(name: string): Runtime =
  ## Select an execution runtime by name. Only the portable CPU runtime exists.
  if name.len == 0 or name in ["default", "cpu", "portable"]:
    result = Runtime(name: "default")
  else:
    tractError("unknown runtime '" & name & "'; available runtimes: default")

proc prepare*(rt: Runtime, model: Model): Runnable =
  intoRunnable(model)

proc run*(r: Runnable, inputs: openArray[Tensor]): seq[Tensor] =
  check(r != nil and r.model != nil, "runnable is not initialized")
  runModel(r.model, inputs)

proc spawnState*(r: Runnable): State =
  State(runnable: r, planCache: newPlanCache())

proc run*(st: State, inputs: openArray[Tensor]): seq[Tensor] =
  ## Run using the state-local execution plan and intermediate buffer pool.
  ## Opt-in in-place unary/binary execution: `st.planCache.inPlace = true`.
  ## Each `State` must stay on one thread; use one `State` per concurrent session.
  check(st != nil and st.runnable != nil, "state is not initialized")
  if st.planCache == nil: st.planCache = newPlanCache()
  runCached(st.planCache, st.runnable.model, inputs)

proc lastPlanStats*(st: State, inputs: openArray[Tensor]): PlanStats =
  ## Buffer-pool and in-place statistics for the plan matching `inputs`.
  if st == nil: return PlanStats()
  lastPlanStats(st.planCache, inputs)

proc runnableModel*(r: Runnable): Model = r.model
