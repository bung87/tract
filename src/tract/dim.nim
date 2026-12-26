## Symbolic dimensions. A `Dim` is a constant, a named symbol, an anonymous
## unknown, or an arithmetic expression over other dims. It mirrors tract's
## `TDim` and is used both in shape inference and in facts.
import std/[tables, strutils, math]
import errors

type
  DimKind* = enum
    dkConst, dkSym, dkUnknown, dkAdd, dkMul, dkDiv, dkSub, dkMax, dkMin
  Dim* = ref object
    case kind*: DimKind
    of dkConst:
      value*: int64
    of dkSym:
      name*: string
    of dkUnknown:
      uid*: int
    of dkAdd, dkMul, dkDiv, dkSub, dkMax, dkMin:
      a*, b*: Dim

  SymbolValues* = Table[string, int64]

proc `$`*(d: Dim): string
proc `==`*(a, b: Dim): bool

var unknownCounter {.threadvar.}: int

proc dimConst*(v: int64): Dim =
  Dim(kind: dkConst, value: v)

proc dimSym*(name: string): Dim =
  check(name.len > 0, "empty symbol name")
  Dim(kind: dkSym, name: name)

proc dimUnknown*(): Dim =
  inc unknownCounter
  Dim(kind: dkUnknown, uid: unknownCounter)

proc unknownKey(uid: int): string = "\x01?" & $uid

proc isConst*(d: Dim): bool = d.kind == dkConst

proc collectSymbolsImpl(d: Dim, acc: var seq[string], seen: var Table[uint, bool]) =
  if d.isNil: return
  let key = cast[uint](cast[pointer](d))
  if key in seen: return
  seen[key] = true
  case d.kind
  of dkConst: discard
  of dkSym:
    if d.name notin acc: acc.add d.name
  of dkUnknown: discard
  of dkAdd, dkMul, dkDiv, dkSub, dkMax, dkMin:
    collectSymbolsImpl(d.a, acc, seen)
    collectSymbolsImpl(d.b, acc, seen)

proc collectSymbols*(d: Dim, acc: var seq[string]) =
  var seen = initTable[uint, bool]()
  collectSymbolsImpl(d, acc, seen)

proc symbols*(d: Dim): seq[string] =
  collectSymbols(d, result)

proc dimEqImpl(a, b: Dim, memo: var Table[(uint, uint), bool]): bool =
  if a.isNil or b.isNil:
    return a.isNil and b.isNil
  let key = (cast[uint](cast[pointer](a)), cast[uint](cast[pointer](b)))
  if key in memo: return memo[key]
  if key[0] == key[1]:
    memo[key] = true
    return true
  if a.kind != b.kind:
    memo[key] = false
    return false
  case a.kind
  of dkConst: result = a.value == b.value
  of dkSym: result = a.name == b.name
  of dkUnknown: result = a.uid == b.uid
  of dkAdd, dkMul, dkDiv, dkSub, dkMax, dkMin:
    result = dimEqImpl(a.a, b.a, memo) and dimEqImpl(a.b, b.b, memo)
  memo[key] = result

proc `==`*(a, b: Dim): bool =
  var memo = initTable[(uint, uint), bool]()
  result = dimEqImpl(a, b, memo)

proc sameDim(a, b: Dim): bool =
  ## Structural equality without nil handling (internal helper).
  var memo = initTable[(uint, uint), bool]()
  result = dimEqImpl(a, b, memo)

template isConstZero(d: Dim): bool = d.kind == dkConst and d.value == 0

proc `+`*(a, b: Dim): Dim =
  if a.kind == dkConst and b.kind == dkConst:
    return dimConst(a.value + b.value)
  if a.isConstZero: return b
  if b.isConstZero: return a
  Dim(kind: dkAdd, a: a, b: b)

proc `-`*(a, b: Dim): Dim =
  if a.kind == dkConst and b.kind == dkConst:
    return dimConst(a.value - b.value)
  if b.isConstZero: return a
  if sameDim(a, b): return dimConst(0)
  Dim(kind: dkSub, a: a, b: b)

proc `*`*(a, b: Dim): Dim =
  if a.kind == dkConst and b.kind == dkConst:
    return dimConst(a.value * b.value)
  if a.isConstZero or b.isConstZero: return dimConst(0)
  if a.kind == dkConst and a.value == 1: return b
  if b.kind == dkConst and b.value == 1: return a
  if a.kind == dkConst and b.kind == dkMul and b.a.kind == dkConst:
    return (a * b.a) * b.b
  Dim(kind: dkMul, a: a, b: b)

proc `div`*(a, b: Dim): Dim =
  if b.isConstZero:
    tractError("division by zero in dimension expression")
  if a.kind == dkConst and b.kind == dkConst:
    return dimConst(floorDiv(a.value, b.value))
  if b.kind == dkConst and b.value == 1: return a
  if sameDim(a, b): return dimConst(1)
  if a.kind == dkMul:
    if sameDim(a.b, b): return a.a
    if sameDim(a.a, b): return a.b
    if b.kind == dkConst and a.a.kind == dkConst and a.a.value mod b.value == 0:
      return dimConst(a.a.value div b.value) * a.b
    if b.kind == dkConst and a.b.kind == dkConst and a.b.value mod b.value == 0:
      return a.a * dimConst(a.b.value div b.value)
  if a.kind == dkConst and b.kind == dkConst:
    return dimConst(a.value div b.value)
  Dim(kind: dkDiv, a: a, b: b)

proc `max`*(a, b: Dim): Dim =
  if a.kind == dkConst and b.kind == dkConst:
    return dimConst(max(a.value, b.value))
  if a == b: return a
  Dim(kind: dkMax, a: a, b: b)

proc `min`*(a, b: Dim): Dim =
  if a.kind == dkConst and b.kind == dkConst:
    return dimConst(min(a.value, b.value))
  if a == b: return a
  Dim(kind: dkMin, a: a, b: b)

proc `+`*(a: Dim, b: int): Dim = a + dimConst(b.int64)
proc `+`*(a: int, b: Dim): Dim = dimConst(a.int64) + b
proc `-`*(a: Dim, b: int): Dim = a - dimConst(b.int64)
proc `-`*(a: int, b: Dim): Dim = dimConst(a.int64) - b
proc `*`*(a: Dim, b: int): Dim = a * dimConst(b.int64)
proc `*`*(a: int, b: Dim): Dim = dimConst(a.int64) * b
proc `div`*(a: Dim, b: int): Dim = a div dimConst(b.int64)
proc `div`*(a: int, b: Dim): Dim = dimConst(a.int64) div b

proc ceilDivConst*(a: Dim, b: int64): Dim =
  ## ceil(a / b) for non-negative dims.
  if b <= 0: tractError("invalid divisor in ceilDiv: " & $b)
  if a.kind == dkConst:
    return dimConst((a.value + b - 1) div b)
  (a + (b.int - 1)) div b.int

proc toInt64*(d: Dim, what = "dimension"): int64 =
  if d.kind != dkConst:
    tractError("cannot evaluate symbolic " & what & ": " & $d)
  d.value

proc toInt*(d: Dim, what = "dimension"): int =
  int(toInt64(d, what))

proc evalDimImpl(d: Dim, env: SymbolValues, memo: var Table[uint, int64]): int64 =
  if d.isNil:
    tractError("nil dimension in evalDim")
  let ptrKey = cast[uint](cast[pointer](d))
  if ptrKey in memo: return memo[ptrKey]
  case d.kind
  of dkConst: result = d.value
  of dkSym:
    if d.name in env: result = env[d.name]
    else: tractError("unbound symbol " & d.name & " in dimension " & $d)
  of dkUnknown:
    let key = unknownKey(d.uid)
    if key in env: result = env[key]
    else: tractError("unbound unknown dimension in " & $d)
  of dkAdd: result = evalDimImpl(d.a, env, memo) + evalDimImpl(d.b, env, memo)
  of dkSub: result = evalDimImpl(d.a, env, memo) - evalDimImpl(d.b, env, memo)
  of dkMul: result = evalDimImpl(d.a, env, memo) * evalDimImpl(d.b, env, memo)
  of dkDiv:
    let b = evalDimImpl(d.b, env, memo)
    if b == 0: tractError("division by zero while evaluating " & $d)
    result = floorDiv(evalDimImpl(d.a, env, memo), b)
  of dkMax: result = max(evalDimImpl(d.a, env, memo), evalDimImpl(d.b, env, memo))
  of dkMin: result = min(evalDimImpl(d.a, env, memo), evalDimImpl(d.b, env, memo))
  memo[ptrKey] = result

proc evalDim*(d: Dim, env: SymbolValues): int64 =
  var memo = initTable[uint, int64]()
  result = evalDimImpl(d, env, memo)

proc bindUnknown*(env: var SymbolValues, uid: int, value: int64) =
  env[unknownKey(uid)] = value

proc formatDim(d: Dim, budget: var int): string =
  ## Bounded traversal: shared Dim DAGs would otherwise expand exponentially
  ## into a string of size 2^depth on every stringification.
  if d.isNil: return "?"
  if budget <= 0: return ".."
  dec budget
  case d.kind
  of dkConst: $d.value
  of dkSym:
    if d.name.len > 80: d.name[0 ..< 80] & ".." else: d.name
  of dkUnknown: "?"
  of dkAdd: "(" & formatDim(d.a, budget) & "+" & formatDim(d.b, budget) & ")"
  of dkSub: "(" & formatDim(d.a, budget) & "-" & formatDim(d.b, budget) & ")"
  of dkMul: "(" & formatDim(d.a, budget) & "*" & formatDim(d.b, budget) & ")"
  of dkDiv: "(" & formatDim(d.a, budget) & "/" & formatDim(d.b, budget) & ")"
  of dkMax: "max(" & formatDim(d.a, budget) & "," & formatDim(d.b, budget) & ")"
  of dkMin: "min(" & formatDim(d.a, budget) & "," & formatDim(d.b, budget) & ")"

proc `$`*(d: Dim): string =
  var budget = 512
  result = formatDim(d, budget)

proc parseDimToken*(tok: string): Dim =
  ## Parses a single dimension token from a fact spec or shape spec.
  let t = tok.strip
  if t.len == 0: tractError("empty dimension in fact specification")
  if t == "?" or t == "_" or t == "unk":
    return dimUnknown()
  try:
    return dimConst(parseBiggestInt(t).int64)
  except ValueError:
    discard
  if t[0] in {'a'..'z', 'A'..'Z', '_'}:
    for c in t:
      if c notin {'a'..'z', 'A'..'Z', '0'..'9', '_', '.', '$'}:
        tractError("invalid symbol name in fact specification: " & tok)
    return dimSym(t)
  tractError("invalid dimension token: " & tok)
