"""Numeric evaluation with magnitude tracking and free-symbol scanning of postfix `Relation` code.
Inputs: postfix instruction sequences and `dict[str, float]` bindings; outputs: `(value, magnitude)` or symbol lists."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

_DERIVATIVES = frozenset({"ddt", "grad", "div", "curl", "laplacian"})
_BINARY_FNS = frozenset({"atan2", "min", "max", "pow"})
_SIGNS = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/", "Mod": "%", "Neg": "~"}


def instruction_parts(instruction: Any) -> tuple[str, Any]:
    if isinstance(instruction, str):
        return instruction, None
    [(kind, operand)] = instruction.items()
    return kind, operand


def render_code(code: Sequence[Any]) -> str:
    words: list[str] = []
    for instruction in code:
        kind, operand = instruction_parts(instruction)
        if kind == "Pow":
            words.append(f"^{operand}")
        elif kind == "Call":
            words.append(f"{operand}()")
        elif operand is None:
            words.append(_SIGNS[kind])
        else:
            words.append(repr(operand) if kind == "Number" else str(operand))
    return " ".join(words)


def scan_code(code: Sequence[Any], bindings: Mapping[str, float]) -> tuple[list[str], bool]:
    """Collects free scalar/opaque names in `code` and reports whether a differential operator occurs."""
    free: list[str] = []
    seen: set[str] = set()
    has_deriv = False
    starts: list[int] = []

    for index, instruction in enumerate(code):
        kind, operand = instruction_parts(instruction)
        if kind == "Number":
            starts.append(index)
        elif kind == "Quantity":
            starts.append(index)
            if operand not in bindings and operand not in seen:
                seen.add(operand)
                free.append(operand)
        elif kind in ("Neg", "Pow"):
            starts.append(starts.pop())
        elif kind == "Call":
            start = starts.pop()
            if operand in _BINARY_FNS:
                start = starts.pop()
            elif operand in _DERIVATIVES:
                has_deriv = True
                opaque = f"{operand}({render_code(code[start:index])})"
                if opaque not in bindings and opaque not in seen:
                    seen.add(opaque)
                    free.append(opaque)
            starts.append(start)
        else:
            starts.pop()
            starts.append(starts.pop())
    return free, has_deriv


def eval_numeric(code: Sequence[Any], env: Mapping[str, float]) -> tuple[float, float]:
    """Evaluates postfix `code` to `(value, magnitude)`; raises `ValueError` or `ZeroDivisionError` if undefined."""
    stack: list[tuple[int, float, float]] = []
    for index, instruction in enumerate(code):
        kind, operand = instruction_parts(instruction)
        if kind == "Number":
            val = float(operand)
            stack.append((index, val, abs(val)))
        elif kind == "Quantity":
            val = env[operand]
            stack.append((index, val, abs(val)))
        elif kind == "Neg":
            start, x, mag = stack.pop()
            stack.append((start, -x, mag))
        elif kind == "Pow":
            start, x, mag = stack.pop()
            if operand < 0 and x == 0.0:
                raise ZeroDivisionError("division by zero in power")
            val = x**operand
            stack.append((start, val, abs(val) if operand < 0 else max(abs(val), mag**operand)))
        elif kind == "Call":
            start, x, _ = stack.pop()
            if operand in _BINARY_FNS:
                start, left, _ = stack.pop()
                val = _apply_fn2(operand, left, x)
            elif operand in _DERIVATIVES:
                val = env[f"{operand}({render_code(code[start:index])})"]
            else:
                val = _apply_fn(operand, x)
            stack.append((start, val, abs(val)))
        else:
            _, rv, rmag = stack.pop()
            start, lv, lmag = stack.pop()
            val, mag = _apply_bin(kind, lv, lmag, rv, rmag)
            stack.append((start, val, mag))
    [(_, result, magnitude)] = stack
    if not (math.isfinite(result) and math.isfinite(magnitude)):
        raise ValueError("non-finite result")
    return result, magnitude


def _apply_bin(kind: str, lv: float, lmag: float, rv: float, rmag: float) -> tuple[float, float]:
    if kind == "Add":
        val = lv + rv
        return val, max(abs(val), lmag, rmag)
    if kind == "Sub":
        val = lv - rv
        return val, max(abs(val), lmag, rmag)
    if kind == "Mul":
        val = lv * rv
        return val, max(abs(val), lmag * rmag)
    if kind == "Div":
        if rv == 0.0:
            raise ZeroDivisionError("division by zero")
        val = lv / rv
        return val, max(abs(val), lmag / abs(rv))
    if kind == "Mod":
        if rv == 0.0:
            raise ZeroDivisionError("modulo by zero")
        val = math.fmod(lv, rv)
        return val, max(abs(val), lmag, rmag)
    raise ValueError(f"unsupported operator `{kind}`")


def _apply_fn2(name: str, a: float, b: float) -> float:
    if name == "atan2":
        return math.atan2(a, b)
    if name == "min":
        return min(a, b)
    if name == "max":
        return max(a, b)
    if name == "pow":
        if a == 0.0 and b < 0.0:
            raise ZeroDivisionError("division by zero in pow")
        return math.pow(a, b)
    raise ValueError(f"unsupported function `{name}`")


def _apply_fn(name: str, x: float) -> float:
    if name == "exp":
        return math.exp(x)
    if name == "ln":
        if x <= 0.0:
            raise ValueError("ln of non-positive value")
        return math.log(x)
    if name == "log10":
        if x <= 0.0:
            raise ValueError("log10 of non-positive value")
        return math.log10(x)
    if name == "log2":
        if x <= 0.0:
            raise ValueError("log2 of non-positive value")
        return math.log2(x)
    if name == "sqrt":
        if x < 0.0:
            raise ValueError("sqrt of negative value")
        return math.sqrt(x)
    if name == "abs":
        return abs(x)
    if name == "sin":
        return math.sin(x)
    if name == "cos":
        return math.cos(x)
    if name == "tan":
        if abs(math.cos(x)) < 1e-15:
            raise ZeroDivisionError("tan at pole")
        return math.tan(x)
    if name == "asin":
        return math.asin(x)
    if name == "acos":
        return math.acos(x)
    if name == "atan":
        return math.atan(x)
    if name == "sinh":
        return math.sinh(x)
    if name == "cosh":
        return math.cosh(x)
    if name == "tanh":
        return math.tanh(x)
    if name == "floor":
        return float(math.floor(x))
    if name == "ceil":
        return float(math.ceil(x))
    if name == "round":
        frac, whole = math.modf(x)
        return whole + (1.0 if x > 0.0 else -1.0) if abs(frac) >= 0.5 else whole
    raise ValueError(f"unsupported function `{name}`")
