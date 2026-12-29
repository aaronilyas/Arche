"""Proof of an obligation's goal for all real values of its unknowns that satisfy its assumptions.
Inputs: `dict` with `goal`, `assumptions`, and `bindings` (`dict[str, float]`); outputs: `Outcome`."""

from __future__ import annotations

import math
from random import Random
from typing import Any, NamedTuple

from sympy import Expr, Rational

from arche.oracles.elimination import Inconsistent, eliminate
from arche.oracles.fn_contract_sat import check_fn_contract_sat
from arche.oracles.postfix import Env, Undefined, evaluate, is_opaque
from arche.oracles.signs import Undecided, constant, nonzero, positive, vanishes
from arche.oracles.terms import difference, number

_HOLDS = {
    "Lt": lambda d: d < 0,
    "Le": lambda d: d <= 0,
    "Gt": lambda d: d > 0,
    "Ge": lambda d: d >= 0,
    "Eq": lambda d: d == 0,
    "Ne": lambda d: d != 0,
}
_STRICT = {"Lt", "Gt", "Ne"}


class Outcome(NamedTuple):
    """The fields of a `Certificate`."""

    passed: bool
    residual: float | None
    message: str


def prove(request: dict[str, Any]) -> Outcome:
    """Proves or refutes the goal; whatever goes wrong on the way leaves it undecided."""
    env: Env = {}
    exact = False
    try:
        exact = bool(request.get("exact", False))
        fn_contract = bool(request.get("fn_contract", False))
        env = {name: number(value) for name, value in request["bindings"].items()}
        unused = eliminate(request["assumptions"], env, exact=exact)
        outcome = _judge(request["goal"], env, unused, exact=exact)
        if not fn_contract or outcome.passed or outcome.residual is not None:
            return outcome
        return Outcome(*check_fn_contract_sat(request["goal"], request["assumptions"], env, exact=exact))
    except Inconsistent as error:
        return Outcome(False, None, f"inconsistent assumptions: {error}")
    except Undefined as error:
        if request.get("fn_contract", False):
            return Outcome(False, None, f"refuted: {error}")
        return Outcome(False, None, f"undecided: {error}")
    except Undecided as error:
        if request.get("fn_contract", False):
            return Outcome(*check_fn_contract_sat(request["goal"], request["assumptions"], env, exact=exact))
        return Outcome(False, None, f"undecided: {error}")
    except Exception as error:  # including RecursionError and MemoryError
        return Outcome(False, None, f"undecided: SymPy failed with {type(error).__name__}")


def _judge(goal: dict[str, Any], env: Env, unused: int, *, exact: bool = False) -> Outcome:
    op = goal["op"]
    delta = difference(evaluate(goal["lhs"], env), evaluate(goal["rhs"], env))
    if exact:
        primary, forms = delta.exact, [delta.exact]
    else:
        primary = delta.settled
        # Differences within rounding never help a strict comparison: it must hold with and without them.
        forms = [delta.raw]
        if op in _STRICT and delta.exact != delta.settled:
            forms.append(delta.exact)

    residual = None
    if not primary.free_symbols:
        value = constant(primary, exact=exact)
        residual = _finite(value)
        holds = bool(_HOLDS[op](value))
        if not holds or len(forms) == 1:
            verdict = "proved" if holds else "refuted"
            return Outcome(holds, residual, f"{verdict}: lhs - rhs is {value.evalf(6)} in SI units")

    unknowns = set().union(*(form.free_symbols for form in forms))
    names = ", ".join(sorted(s.name for s in unknowns)) or "the unknowns"
    for thorough in (False, True):
        verdicts = [_holds_everywhere(op, form, thorough, exact=exact) for form in forms]
        if all(verdicts):
            residual = 0.0 if op == "Eq" else residual
            return Outcome(True, residual, f"proved: holds for all real values of {names}")
        failure = _counterexample(op, forms, exact=exact)
        if failure is None and False in verdicts:
            failure = f"some values of {names}"
        if failure:
            caveat = _caveat(unknowns, env, unused)
            verdict = "undecided" if caveat else "refuted"
            return Outcome(False, residual, f"{verdict}: fails for {failure}{caveat}")
    return Outcome(False, residual, f"undecided: no proof found for all real values of {names}")


def _caveat(unknowns: set[Expr], env: Env, unused: int) -> str:
    """Why the unknowns might be unable to take the values for which a goal fails."""
    if unused:
        return f", unless excluded by the {unused} equation(s) that could not be used"
    related = {s for name, term in env.items() if is_opaque(name) for s in term.value.free_symbols}
    if any(is_opaque(s.name) or s in related for s in unknowns):
        return ", unless excluded by properties of derivatives, which are treated as independent unknowns"
    return ""


def _holds_everywhere(op: str, delta: Expr, thorough: bool, *, exact: bool = False) -> bool | None:
    """`None` means that neither a proof nor a refutation was found."""
    if op == "Eq":
        return vanishes(delta, thorough, exact=exact) or (False if nonzero(delta, thorough, exact=exact) else None)
    if op == "Ne":
        return nonzero(delta, thorough, exact=exact) or None
    return positive(delta if op in ("Gt", "Ge") else -delta, op in _STRICT, thorough, exact=exact)


def _counterexample(op: str, forms: list[Expr], *, exact: bool = False) -> str | None:
    """Tries a fixed set of points at which a goal is likely to fail."""
    symbols = sorted(set().union(*(form.free_symbols for form in forms)), key=lambda s: s.name)
    random = Random(0)
    points = [[Rational(value)] * len(symbols) for value in (0, 1, -1)]
    for exponent in (0, 1, 3, 6):
        for _ in range(4):
            sizes = (Rational(10) ** random.randint(-exponent, exponent) for _ in symbols)
            points.append([size * random.choice((-3, -2, 2, 3)) for size in sizes])
    for point in points:
        values = dict(zip(symbols, point))
        try:
            holds = all(_HOLDS[op](constant(form.xreplace(values), exact=exact)) for form in forms)
        except (Undecided, ArithmeticError):  # e.g. SymPy's PrecisionExhausted
            continue
        if not holds:
            return ", ".join(f"{s.name} = {_finite(value)}" for s, value in values.items())
    return None


def _finite(value: Expr) -> float | None:
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None
