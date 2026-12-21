## CPU runtime: turns an optimized `Model` into a runnable plan and executes it.
import errors, tensor, model, optim

type
  Runnable* = ref object
    model*: Model

  State* = ref object
    runnable*: Runnable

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
  State(runnable: r)

proc run*(st: State, inputs: openArray[Tensor]): seq[Tensor] =
  check(st != nil and st.runnable != nil, "state is not initialized")
  run(st.runnable, inputs)

proc runnableModel*(r: Runnable): Model = r.model
