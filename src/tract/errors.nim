## Error type used across the library. All failures raise `TractError`.
type
  TractError* = object of CatchableError

proc tractError*(msg: string) {.noreturn.} =
  raise newException(TractError, msg)

template check*(cond: untyped, msg: untyped) =
  if not (cond):
    tractError(msg)

proc check*(cond: bool, msg: string) =
  if not cond:
    tractError(msg)
