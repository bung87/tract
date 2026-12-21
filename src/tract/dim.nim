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

proc collectSymbols*(d: Dim, acc: var seq[string]) =
  case d.kind
  of dkConst: discard
  of dkSym:
    if d.name notin acc: acc.add d.name
  of dkUnknown: discard
  of dkAdd, dkMul, dkDiv, dkSub, dkMax, dkMin:
    collectSymbols(d.a, acc)
    collectSymbols(d.b, acc)

proc symbols*(d: Dim): seq[string] =
  collectSymbols(d, result)

proc `==`*(a, b: Dim): bool =
  if a.isNil or b.isNil:
    return a.isNil and b.isNil
  if a.kind != b.kind: return false
  case a.kind
  of dkConst: a.value == b.value
  of dkSym: a.name == b.name
  of dkUnknown: a.uid == b.uid
  of dkAdd, dkMul, dkDiv, dkSub, dkMax, dkMin:
    a.a == b.a and a.b == b.b

proc sameDim(a, b: Dim): bool =
  ## Structural equality without nil handling (internal helper).
  if a.kind != b.kind: return false
  case a.kind
  of dkConst: a.value == b.value
  of dkSym: a.name == b.name
  of dkUnknown: a.uid == b.uid
  of dkAdd, dkMul, dkDiv, dkSub, dkMax, dkMin:
    sameDim(a.a, b.a) and sameDim(a.b, b.b)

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

proc evalDim*(d: Dim, env: SymbolValues): int64 =
  case d.kind
  of dkConst: d.value
  of dkSym:
    if d.name in env: env[d.name]
    else: tractError("unbound symbol " & d.name & " in dimension " & $d)
  of dkUnknown:
    let key = unknownKey(d.uid)
    if key in env: env[key]
    else: tractError("unbound unknown dimension in " & $d)
  of dkAdd: evalDim(d.a, env) + evalDim(d.b, env)
  of dkSub: evalDim(d.a, env) - evalDim(d.b, env)
  of dkMul: evalDim(d.a, env) * evalDim(d.b, env)
  of dkDiv:
    let b = evalDim(d.b, env)
    if b == 0: tractError("division by zero while evaluating " & $d)
    floorDiv(evalDim(d.a, env), b)
  of dkMax: max(evalDim(d.a, env), evalDim(d.b, env))
  of dkMin: min(evalDim(d.a, env), evalDim(d.b, env))

proc bindUnknown*(env: var SymbolValues, uid: int, value: int64) =
  env[unknownKey(uid)] = value

proc `$`*(d: Dim): string =
  if d.isNil: return "?"
  case d.kind
  of dkConst: $d.value
  of dkSym: d.name
  of dkUnknown: "?"
  of dkAdd: "(" & $d.a & "+" & $d.b & ")"
  of dkSub: "(" & $d.a & "-" & $d.b & ")"
  of dkMul: "(" & $d.a & "*" & $d.b & ")"
  of dkDiv: "(" & $d.a & "/" & $d.b & ")"
  of dkMax: "max(" & $d.a & "," & $d.b & ")"
  of dkMin: "min(" & $d.a & "," & $d.b & ")"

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
