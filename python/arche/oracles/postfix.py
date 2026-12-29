"""Evaluation of the postfix code of `relation.rs`, proving that every operation is defined.
Inputs: `list` of instructions, `dict[str, Term]` of known quantities; output: `Term`."""

from __future__ import annotations

from typing import Any

from sympy import (
    Abs,
    Expr,
    I,
    Max,
    Min,
    S,
    acos,
    asin,
    atan,
    atan2,
    ceiling,
    cos,
    cosh,
    exp,
    floor,
    log,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
)

from arche.oracles.signs import Undecided, nonzero, positive
from arche.oracles.terms import Term, majorant, number, quantity, settle

Env = dict[str, Term]

_FUNCTIONS = {
    "exp": exp, "ln": log, "log10": lambda x: log(x, 10), "log2": lambda x: log(x, 2),
    "sin": sin, "cos": cos, "tan": tan, "asin": asin, "acos": acos, "atan": atan,
    "sinh": sinh, "cosh": cosh, "tanh": tanh, "abs": Abs, "sqrt": sqrt,
    "floor": floor, "ceil": ceiling,
}
_BINARY_FUNCTIONS = {"atan2": atan2, "min": Min, "max": Max, "pow": lambda a, b: a**b}
_DERIVATIVES = {"ddt", "grad", "div", "curl", "laplacian"}
_SIGNS = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/", "Mod": "%", "Neg": "~"}


def is_opaque(name: str) -> bool:
    """Whether `name` stands for an applied differential operator, e.g. `grad(c)`."""
    return "(" in name


class Undefined(Undecided):
    """An operation is undefined for all values of the unknowns."""


def evaluate(code: list[Any], env: Env) -> Term:
    """Runs `code`; quantities missing from `env` stay symbols. Raises `Undecided` unless it is defined
    for all their values, which is established before SymPy can cancel the offending part."""
    # Each entry has the index at which its code starts.
    stack: list[tuple[int, Term]] = []
    for index, instruction in enumerate(code):
        kind, operand = _parts(instruction)
        if kind in ("Number", "Quantity"):
            result = number(operand) if kind == "Number" else _lookup(operand, env)
            stack.append((index, result))
            continue
        start, term = stack.pop()
        if kind == "Neg":
            result = Term(-term.value, term.magnitude)
        elif kind == "Pow":
            base = _reciprocal(term) if operand < 0 else term
            result = Term(base.value ** abs(operand), base.magnitude ** abs(operand))
        elif kind == "Call" and operand in _DERIVATIVES:
            # Opaque: one unknown per distinct argument code, whatever is known about the argument.
            result = _lookup(f"{operand}({_render(code[start:index])})", env)
        elif kind == "Call" and operand in _BINARY_FUNCTIONS:
            start, left = stack.pop()
            result = _apply_binary(operand, settle(left), settle(term))
        elif kind == "Call":
            result = _apply(operand, settle(term))
        else:
            start, left = stack.pop()
            result = _binary(kind, left, term)
        stack.append((start, result))
    [(_, result)] = stack
    return result


def _parts(instruction: Any) -> tuple[str, Any]:
    if isinstance(instruction, str):
        return instruction, None
    [(kind, operand)] = instruction.items()
    return kind, operand


def _lookup(name: str, env: Env) -> Term:
    return env.get(name) or quantity(name)


def _binary(kind: str, left: Term, right: Term) -> Term:
    if kind == "Div":
        kind, right = "Mul", _reciprocal(right)
    if kind == "Mul":
        return Term(left.value * right.value, left.magnitude * right.magnitude)
    magnitude = left.magnitude + right.magnitude
    if kind == "Add":
        return Term(left.value + right.value, magnitude)
    if kind == "Sub":
        return Term(left.value - right.value, magnitude)
    raise Undecided(f"unsupported instruction `{kind}`")


def _reciprocal(term: Term) -> Term:
    value = settle(term)
    _require(nonzero(value), value, "is nonzero")
    return Term(1 / value, majorant(1 / value))


def _apply(name: str, argument: Expr) -> Term:
    if name not in _FUNCTIONS:
        raise Undecided(f"unsupported function `{name}`")
    if name == "sqrt":
        proven = positive(argument, strict=False)
        if not proven and positive(-argument, strict=True):
            raise Undefined(f"undefined operation: `{_shorten(argument)}` is never non-negative")
        _require(proven, argument, "is non-negative")
    elif name in ("ln", "log10", "log2"):
        proven = positive(argument, strict=True)
        if not proven and positive(-argument, strict=False):
            raise Undefined(f"undefined operation: `{_shorten(argument)}` is never positive")
        _require(proven, argument, "is positive")
    elif name == "tan":
        _require(nonzero(cos(argument)), cos(argument), "is nonzero")
    elif name in ("asin", "acos"):
        lo, hi = positive(argument + 1, strict=False), positive(1 - argument, strict=False)
        if (not lo and positive(-argument - 1, strict=True)) or (not hi and positive(argument - 1, strict=True)):
            raise Undefined(f"undefined operation: `{_shorten(argument)}` is outside [-1, 1]")
        _require(lo, argument + 1, "is at least 0")
        _require(hi, 1 - argument, "is at least 0")
    value = _FUNCTIONS[name](argument)
    if value.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity, I):
        raise Undecided(f"`{name}` has no finite real value")
    return Term(value, majorant(value))


def _apply_binary(name: str, left: Expr, right: Expr) -> Term:
    if name == "pow":
        if right.is_integer is True:
            if positive(-right, strict=True):
                _require(nonzero(left), left, "is nonzero")
        else:
            if positive(-left, strict=True):
                raise Undefined(f"undefined operation: negative base `{_shorten(left)}` with non-integer exponent")
            if left.is_zero and positive(-right, strict=True):
                raise Undefined("undefined operation: 0 raised to a negative power")
            if not (left.is_zero and positive(right, strict=False)):
                _require(positive(left, strict=True), left, "is positive")
    value = _BINARY_FUNCTIONS[name](left, right)
    if value.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity, I):
        raise Undecided(f"`{name}` has no finite real value")
    return Term(value, majorant(value))


def _require(proven: bool | None, value: Expr, condition: str) -> None:
    if proven:
        return
    if not value.free_symbols:
        raise Undefined(f"undefined operation: it needs a value that {condition}")
    raise Undecided(f"cannot prove that `{_shorten(value)}` {condition}")


def _shorten(value: Expr, limit: int = 80) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "..."


def _render(code: list[Any]) -> str:
    """Distinct codes have distinct texts: names, numbers, and signs never look alike."""
    words = []
    for instruction in code:
        kind, operand = _parts(instruction)
        if kind == "Pow":
            words.append(f"^{operand}")
        elif kind == "Call":
            words.append(f"{operand}()")
        elif operand is None:
            words.append(_SIGNS[kind])
        else:
            words.append(repr(operand) if kind == "Number" else operand)
    return " ".join(words)
