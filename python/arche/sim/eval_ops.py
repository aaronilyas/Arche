"""Evaluation of postfix `Relation` code on NumPy or PyTorch values, and solution for a linearly occurring unknown.
Inputs: `Code` from `prepare`, `Mapping[str, value]` environment, `Ops`; outputs: `Value`, `Missing`, solved values."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from arche.oracles.numeric_eval import instruction_parts, render_code
from arche.sim.spatial import OPERATORS, SpatialClosure

# Two values within this relative difference count as equal, as in the static checker (`eval.rs`).
TOLERANCE = 1e-12
_NOISE = 4.0 * float(np.finfo(float).eps)


class Applied(NamedTuple):
    """An applied differential operator, e.g. `term` = "grad(c)" with `quantities` = {"c"}."""

    operator: str
    term: str
    quantities: frozenset[str]


Code = tuple[tuple[str, Any], ...]


class Value(NamedTuple):
    """`slope * unknown + value`; `size` bounds the terms that were summed (always 0 with PyTorch)."""

    value: Any
    size: Any
    slope: Any = None
    odd: bool = False


@dataclass(frozen=True)
class Missing:
    """The outermost quantities and operator terms without which the code has no value."""

    names: frozenset[str]


class Nonlinear(Exception):
    """The unknown being solved for does not occur linearly."""


@dataclass(frozen=True)
class Ops:
    """The array library: undefined operations give NaN or infinity and never raise."""

    constant: Callable[[float], Any]
    functions: Mapping[str, Callable[[Any], Any]]
    mul: Callable[[Any, Any], Any]
    divide: Callable[[Any, Any], Any]
    power: Callable[[Any, int], Any]
    # The largest magnitude among a result and the sizes of its operands.
    size: Callable[..., Any]


def _numpy_size(value: Any, *sizes: Any) -> Any:
    largest = np.abs(value)
    for size in sizes:
        largest = np.maximum(largest, size)
    return largest


def _numpy_power(base: Any, exp: int) -> Any:
    return np.divide(np.float64(1.0), base ** (-exp)) if exp < 0 else base**exp


NUMPY = Ops(
    constant=np.float64,
    functions={
        "exp": np.exp, "ln": np.log, "sin": np.sin, "cos": np.cos,
        "tan": np.tan, "tanh": np.tanh, "abs": np.abs, "sqrt": np.sqrt,
    },
    mul=operator.mul,
    divide=np.divide,
    power=_numpy_power,
    size=_numpy_size,
)


def torch_ops() -> Ops:
    """PyTorch operations; outside their finite domain they return NaN with exact zero gradient."""
    import torch

    def tensor(x: float) -> Any:
        return torch.tensor(x, dtype=torch.float64)

    def guarded(
        function: Callable[[Any], Any], domain: Callable[[Any], Any], fallback: float = 0.0
    ) -> Callable[[Any], Any]:
        def apply(x: Any) -> Any:
            with torch.no_grad():
                inside = domain(x)
            return torch.where(inside, function(torch.where(inside, x, fallback)), torch.nan)

        return apply

    def mul(left: Any, right: Any) -> Any:
        with torch.no_grad():
            ok = torch.isfinite(left) & torch.isfinite(right)
            ok = ok & torch.isfinite(torch.where(ok, left, 0.0) * torch.where(ok, right, 0.0))
        return torch.where(ok, torch.where(ok, left, 0.0) * torch.where(ok, right, 0.0), torch.nan)

    def divide(left: Any, right: Any) -> Any:
        with torch.no_grad():
            ok = torch.isfinite(left) & torch.isfinite(right) & (right != 0)
            sl, sr = torch.where(ok, left, 0.0), torch.where(ok, right, 1.0)
            q = sl / sr
            ok = ok & torch.isfinite(q) & torch.isfinite(1.0 / sr) & torch.isfinite(q / sr)
        return torch.where(ok, torch.where(ok, left, 0.0) / torch.where(ok, right, 1.0), torch.nan)

    def power(base: Any, exp: int) -> Any:
        if exp == 0:
            return torch.ones_like(base)
        if exp == 1:
            return base
        fallback = 1.0 if exp < 0 else 0.0
        with torch.no_grad():
            ok = torch.isfinite(base) if exp > 0 else (torch.isfinite(base) & (base != 0))
            sb = torch.where(ok, base, fallback)
            ok = ok & torch.isfinite(sb**exp) & torch.isfinite(exp * (sb ** (exp - 1)))
        return torch.where(ok, torch.where(ok, base, fallback) ** exp, torch.nan)

    def tan_domain(x: Any) -> Any:
        min_cos = math.sqrt(torch.finfo(x.dtype).tiny) * 2.0
        return torch.isfinite(x) & (torch.cos(torch.where(torch.isfinite(x), x, 0.0)).abs() > min_cos)

    return Ops(
        constant=tensor,
        functions={
            "exp": guarded(torch.exp, lambda x: torch.isfinite(x) & (x <= math.log(torch.finfo(x.dtype).max) - 1e-6)),
            "sin": guarded(torch.sin, torch.isfinite),
            "cos": guarded(torch.cos, torch.isfinite),
            "tan": guarded(torch.tan, tan_domain),
            "tanh": guarded(torch.tanh, torch.isfinite),
            "abs": guarded(torch.abs, torch.isfinite),
            "ln": guarded(torch.log, lambda x: torch.isfinite(x) & (x > torch.finfo(x.dtype).tiny), 1.0),
            # The gradient at zero is infinite, so it is cut off there while the value stays zero.
            "sqrt": lambda x: torch.where(x == 0, 0.0, guarded(torch.sqrt, lambda y: torch.isfinite(y) & (y > 0), 1.0)(x)),
        },
        mul=mul,
        divide=divide,
        power=power,
        size=lambda *_: 0.0,
    )


def prepare(code: Sequence[Any]) -> Code:
    """Names every differential operator term once, so that evaluation need not render it again."""
    prepared: list[tuple[str, Any]] = []
    starts: list[int] = []
    for index, instruction in enumerate(code):
        kind, operand = instruction_parts(instruction)
        if kind in ("Number", "Quantity"):
            starts.append(index)
        elif kind == "Call" and operand in OPERATORS:
            argument = code[starts[-1] : index]
            names = frozenset(q for k, q in map(instruction_parts, argument) if k == "Quantity")
            kind, operand = "Apply", Applied(operand, f"{operand}({render_code(argument)})", names)
        elif kind in ("Add", "Sub", "Mul", "Div"):
            starts.pop()
        prepared.append((kind, operand))
    return tuple(prepared)


def evaluate(code: Code, env: Mapping[str, Any], ops: Ops, closure: SpatialClosure) -> Value | Missing:
    """Runs `code`. A name mapped to a `Value` is the unknown whose slope is tracked."""
    stack: list[Value | Missing] = []
    for kind, operand in code:
        if kind == "Number":
            constant = ops.constant(operand)
            stack.append(Value(constant, ops.size(constant)))
        elif kind == "Quantity":
            stack.append(_lookup(operand, env, ops) or Missing(frozenset((operand,))))
        elif kind == "Apply":
            argument = stack.pop()
            found = _lookup(operand.term, env, ops)
            if found is None and isinstance(argument, Value) and closure.ready(operand.operator, env):
                if argument.slope is not None:
                    raise Nonlinear(operand.term)
                result = closure.apply(operand.operator, argument.value, env, odd=argument.odd)
                out_odd = (
                    (not argument.odd)
                    if operand.operator == "grad"
                    else (False if operand.operator in ("div", "curl") else argument.odd)
                )
                found = Value(result, ops.size(result), odd=out_odd)
            stack.append(found or Missing(frozenset((operand.term,))))
        elif kind in ("Neg", "Pow", "Call"):
            argument = stack.pop()
            stack.append(argument if isinstance(argument, Missing) else _unary(kind, operand, argument, ops))
        else:
            right, left = stack.pop(), stack.pop()
            missing = [side.names for side in (left, right) if isinstance(side, Missing)]
            stack.append(Missing(frozenset().union(*missing)) if missing else _binary(kind, left, right, ops))
    [result] = stack
    return result


def solve(difference: Code, unknown: str, env: Mapping[str, Any], ops: Ops, closure: SpatialClosure) -> Any:
    """The value of `unknown` at which `difference` vanishes; `None` if some other quantity is missing.
    Raises `Nonlinear` unless the unknown occurs linearly."""
    target = Value(ops.constant(0.0), 0.0, ops.constant(1.0))
    result = evaluate(difference, {**env, unknown: target}, ops, closure)
    if isinstance(result, Missing):
        return None
    if result.slope is None:
        raise Nonlinear(unknown)
    return ops.divide(-result.value, result.slope)


def signed_margin(op: str, left: Any, right: Any) -> Any:
    """How far `left op right` is from failing: positive inside, negative outside, never positive for `==`."""
    if op in ("Lt", "Le"):
        return right - left
    if op in ("Gt", "Ge"):
        return left - right
    return -abs(left - right) if op == "Eq" else abs(left - right)


def judge(op: str, left: Value, right: Value) -> tuple[Any, Any]:
    """The margin of a NumPy comparison and whether it holds, with the tolerance of the static checker:
    sides that are equal up to rounding have margin 0, and a strict comparison fails there."""
    margin = signed_margin(op, left.value, right.value)
    tolerance = TOLERANCE * np.maximum(np.abs(left.value), np.abs(right.value))
    equal = np.abs(left.value - right.value) <= np.maximum(tolerance, _NOISE * np.maximum(left.size, right.size))
    holds = equal if op == "Eq" else np.where(equal, op in ("Le", "Ge"), margin > 0)
    return np.where(equal, 0.0, margin), holds


def _lookup(name: str, env: Mapping[str, Any], ops: Ops) -> Value | None:
    found = env.get(name)
    return found if found is None or isinstance(found, Value) else Value(found, ops.size(found))


def _unary(kind: str, operand: Any, x: Value, ops: Ops) -> Value:
    if kind == "Neg":
        return Value(-x.value, x.size, None if x.slope is None else -x.slope, x.odd)
    if x.slope is not None and not (kind == "Pow" and operand == 1):
        raise Nonlinear(operand)
    if kind == "Pow":
        if operand == 1:
            return x
        power = ops.power(x.value, operand)
        size = ops.size(power) if operand < 0 else ops.size(power, x.size**operand)
        return Value(power, size, odd=x.odd and (abs(operand) % 2 == 1))
    if operand not in ops.functions:
        raise ValueError(f"unsupported function `{operand}`")
    result = ops.functions[operand](x.value)
    return Value(result, ops.size(result))


def _binary(kind: str, left: Value, right: Value, ops: Ops) -> Value:
    if kind in ("Add", "Sub"):
        negative = kind == "Sub"
        value = left.value - right.value if negative else left.value + right.value
        slope = left.slope
        if right.slope is not None:
            added = -right.slope if negative else right.slope
            slope = added if slope is None else slope + added
        return Value(value, ops.size(value, left.size, right.size), slope, left.odd or right.odd)
    if right.slope is not None and (kind == "Div" or left.slope is not None):
        raise Nonlinear(kind)
    odd = left.odd != right.odd
    if kind == "Div":
        value = ops.divide(left.value, right.value)
        slope = None if left.slope is None else ops.divide(left.slope, right.value)
        return Value(value, ops.size(value), slope, odd)
    if kind != "Mul":
        raise ValueError(f"unsupported instruction `{kind}`")
    value = ops.mul(left.value, right.value)
    slope = None
    if left.slope is not None:
        slope = ops.mul(left.slope, right.value)
    elif right.slope is not None:
        slope = ops.mul(left.value, right.slope)
    return Value(value, ops.size(value, left.size * right.size), slope, odd)
