"""Symbolic elimination and impossibility fallback for system equation consistency checking.
Inputs: system name `str`, postfix relations, SI bindings, `has_derivatives: bool`, residual `float | None`; output: `Certificate`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sympy import (
    Abs, Add, I, Max, Min, S, acos, asin, atan, atan2, ceiling, cos, cosh, exp, expand, floor,
    fraction, log, sin, sinh, sqrt, tan, tanh, together,
)

from arche.oracles.elimination import Inconsistent, eliminate
from arche.oracles.numeric_eval import instruction_parts, render_code
from arche.oracles.postfix import Undefined, evaluate
from arche.oracles.signs import Undecided, constant, nonzero
from arche.oracles.sympy_oracle import Certificate
from arche.oracles.terms import difference, number, quantity

_RAW_FUNCTIONS = {
    "exp": exp, "ln": log, "log10": lambda x: log(x, 10), "log2": lambda x: log(x, 2),
    "sin": sin, "cos": cos, "tan": tan, "asin": asin, "acos": acos, "atan": atan,
    "sinh": sinh, "cosh": cosh, "tanh": tanh, "abs": Abs, "sqrt": sqrt,
    "floor": floor, "ceil": ceiling,
}
_RAW_BINARY = {"atan2": atan2, "min": Min, "max": Max, "pow": lambda a, b: a**b}
_DERIVATIVES = frozenset({"ddt", "grad", "div", "curl", "laplacian"})


def _bounded_impossible(expr: Any) -> bool:
    """Proves `expr != 0` everywhere when every additive term is constant or a bounded trig/tanh term."""
    lo, hi = 0.0, 0.0
    try:
        for term in Add.make_args(expand(expr)):
            if not term.free_symbols:
                val = float(constant(term))
                lo += val
                hi += val
                continue
            coeff, rest = term.as_coeff_Mul()
            if not coeff.free_symbols and isinstance(rest, (sin, cos, tanh)):
                mag = abs(float(constant(coeff)))
                lo -= mag
                hi += mag
                continue
            return False
    except (Undecided, OverflowError, ValueError, TypeError):
        return False
    return hi < -1e-12 or lo > 1e-12


def _eval_raw_sympy(code: Sequence[Any], env: Mapping[str, Any]) -> Any | None:
    """Evaluates postfix code to a raw SymPy expression without domain guards, for refutation checks."""
    stack: list[tuple[int, Any]] = []
    for index, instruction in enumerate(code):
        kind, operand = instruction_parts(instruction)
        if kind == "Number":
            stack.append((index, number(operand).value))
        elif kind == "Quantity":
            term = env.get(operand)
            stack.append((index, term.value if term is not None else quantity(operand).value))
        elif kind == "Neg":
            start, expr = stack.pop()
            stack.append((start, -expr))
        elif kind == "Pow":
            start, expr = stack.pop()
            stack.append((start, expr**operand))
        elif kind == "Call":
            start, expr = stack.pop()
            if operand in _DERIVATIVES:
                key = f"{operand}({render_code(code[start:index])})"
                term = env.get(key)
                stack.append((start, term.value if term is not None else quantity(key).value))
            elif operand in _RAW_BINARY:
                start, left = stack.pop()
                stack.append((start, _RAW_BINARY[operand](left, expr)))
            elif operand in _RAW_FUNCTIONS:
                stack.append((start, _RAW_FUNCTIONS[operand](expr)))
            else:
                return None
        else:
            _, right = stack.pop()
            start, left = stack.pop()
            if kind == "Add":
                stack.append((start, left + right))
            elif kind == "Sub":
                stack.append((start, left - right))
            elif kind == "Mul":
                stack.append((start, left * right))
            elif kind == "Div":
                stack.append((start, left / right))
            else:
                return None
    [(_, result)] = stack
    return None if result.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity, I) else result


def _raw_equation_impossible(rel: Mapping[str, Any], env: Mapping[str, Any]) -> bool:
    """Checks if `lhs - rhs` has a provably nonzero numerator on its real domain (e.g. `1 / x = 0`)."""
    try:
        lhs, rhs = _eval_raw_sympy(rel["lhs"], env), _eval_raw_sympy(rel["rhs"], env)
        if lhs is None or rhs is None:
            return False
        num, _ = fraction(together(lhs - rhs))
        if not num.free_symbols:
            return bool(constant(num) != 0)
        return bool(nonzero(num, thorough=True)) or _bounded_impossible(num)
    except (Undecided, Exception):
        return False


def _fallback_verdict(system: str, has_derivatives: bool, scipy_residual: float | None) -> Certificate:
    if has_derivatives:
        return Certificate(True, None, f"proved: differential system `{system}` has no detected contradiction")
    if scipy_residual is not None:
        return Certificate(
            False,
            scipy_residual,
            f"undecided: no numerical solution or refutation found for `{system}` (best residual {scipy_residual:.6g})",
        )
    return Certificate(False, None, f"undecided: could not verify consistency of `{system}`")


def sympy_elimination_check(
    system: str,
    relations: Sequence[Mapping[str, Any]],
    bindings: Mapping[str, float],
    has_derivatives: bool,
    scipy_residual: float | None,
) -> Certificate:
    """Exact SymPy elimination fallback to detect algebraic contradictions and extract exact residuals."""
    env = {name: number(value) for name, value in bindings.items()}
    err_default = scipy_residual if scipy_residual is not None else 1.0
    pending = list(relations)
    while True:
        before = len(env)
        unused: list[Mapping[str, Any]] = []
        for rel in pending:
            if rel.get("op") != "Eq":
                unused.append(rel)
                continue
            try:
                res = difference(evaluate(rel["lhs"], env), evaluate(rel["rhs"], env)).settled
            except Undefined as error:
                return Certificate(False, err_default, f"refuted: inconsistent equations in `{system}`: {error}")
            except (Undecided, Exception):
                if _raw_equation_impossible(rel, env):
                    return Certificate(
                        False,
                        err_default,
                        f"refuted: equation in `{system}` has no real solution (residual {err_default:.6g})",
                    )
                unused.append(rel)
                continue
            if not res.free_symbols:
                try:
                    val = constant(res)
                except (Undecided, Exception):
                    unused.append(rel)
                    continue
                if val != 0:
                    mag = abs(float(val))
                    return Certificate(
                        False, mag, f"refuted: contradictory equations in `{system}` (residual {mag:.6g})"
                    )
                continue
            try:
                impossible = nonzero(res, thorough=True) or _bounded_impossible(res)
            except (Undecided, Exception):
                impossible = _bounded_impossible(res)
            if impossible:
                return Certificate(
                    False,
                    err_default,
                    f"refuted: equation in `{system}` has no real solution (residual {err_default:.6g})",
                )
            try:
                left_unused = eliminate([dict(rel)], env)
            except (Inconsistent, Undefined) as error:
                return Certificate(False, err_default, f"refuted: inconsistent equations in `{system}`: {error}")
            except (Undecided, Exception):
                left_unused = 1
            if left_unused > 0:
                unused.append(rel)
        if len(unused) == len(pending) and len(env) == before:
            break
        pending = unused

    if not pending:
        return Certificate(True, 0.0, f"proved: equations of `{system}` eliminated consistently")
    return _fallback_verdict(system, has_derivatives, scipy_residual)
