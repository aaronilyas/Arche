"""Proof of an obligation's goal for all real values of its unknowns that satisfy its assumptions.
Inputs: `dict` with `goal`, `assumptions`, and `bindings` (`dict[str, float]`); outputs: `Outcome`."""

from __future__ import annotations

import math
from random import Random
from typing import Any, NamedTuple

from sympy import Expr, Rational, Symbol, expand

from arche.oracles.elimination import Inconsistent, eliminate
from arche.oracles.ensures_guards import is_body_definition, verify_domain_guards
from arche.oracles.fn_contract_sat import _eval_relaxed, check_fn_contract_sat
from arche.oracles.postfix import Env, Undefined, evaluate, is_opaque
from arche.oracles.signs import Undecided, constant, nonzero, positive, vanishes
from arche.oracles.terms import Term, difference, number, twin

_HOLDS = {
    "Lt": lambda d: d < 0, "Le": lambda d: d <= 0,
    "Gt": lambda d: d > 0, "Ge": lambda d: d >= 0,
    "Eq": lambda d: d == 0, "Ne": lambda d: d != 0,
}
_STRICT = {"Lt", "Gt", "Ne"}
_NEGATE_OP = {"Lt": "Ge", "Le": "Gt", "Gt": "Le", "Ge": "Lt", "Eq": "Ne", "Ne": "Eq"}
_FLIP_OP = {"Lt": "Gt", "Le": "Ge", "Gt": "Lt", "Ge": "Le"}


class Outcome(NamedTuple):
    """The fields of a `Certificate`."""

    passed: bool
    residual: float | None
    message: str


def prove(request: dict[str, Any]) -> Outcome:
    """Proves or refutes the goal; whatever goes wrong on the way leaves it undecided."""
    env: Env = {}
    exact, fn_contract, unused = False, False, 0
    body_defs: tuple[str, ...] = ()
    try:
        exact = bool(request.get("exact", False))
        fn_contract = bool(request.get("fn_contract", False))
        body_defs = tuple(request.get("body_definitions", ()))
        env = {name: number(value) for name, value in request["bindings"].items()}
        unused = eliminate(request["assumptions"], env, exact=exact)
        outcome = _judge(request["goal"], env, unused, exact=exact)
        if not fn_contract:
            if outcome.passed and (body_defs or any(is_body_definition(r) for r in request["assumptions"])):
                pre_rels = [r for r in request["assumptions"] if not is_body_definition(r, body_defs)]
                sign_subs = _extract_sign_subs(pre_rels, env, exact=exact)
                guard_issue = verify_domain_guards(request["goal"], request["assumptions"], env, sign_subs, _sample_points, _finite, exact=exact, body_definitions=body_defs)
                if guard_issue is not None:
                    return Outcome(False, None, guard_issue[1])
            if not outcome.passed and unused > 0:
                if (resolved := _resolve_with_assumptions(request["goal"], request["assumptions"], env, outcome, exact=exact, body_definitions=body_defs)) is not None:
                    return resolved
            return outcome
        if outcome.passed or outcome.residual is not None:
            return outcome
        return Outcome(*check_fn_contract_sat(request["goal"], request["assumptions"], env, exact=exact))
    except Inconsistent as error:
        return Outcome(False, None, f"inconsistent assumptions: {error}")
    except Undefined as error:
        return Outcome(False, None, f"{'refuted' if fn_contract else 'undecided'}: {error}")
    except Undecided as error:
        if fn_contract:
            return Outcome(*check_fn_contract_sat(request["goal"], request["assumptions"], env, exact=exact))
        if unused > 0 and (proved := _prove_with_sign_assumptions(request["goal"], request["assumptions"], env, exact=exact, body_definitions=body_defs)) is not None:
            return proved
        return Outcome(False, None, f"undecided: {error}")
    except Exception as error:  # including RecursionError and MemoryError
        return Outcome(False, None, f"undecided: SymPy failed with {type(error).__name__}")


def _resolve_with_assumptions(
    goal: dict[str, Any], assumptions: list[dict[str, Any]], env: Env, outcome: Outcome,
    *, exact: bool = False, body_definitions: tuple[str, ...] = (),
) -> Outcome | None:
    """Checks `assumptions => goal` via guarded UNSAT of `assumptions && !goal`, sign bounds, or counterexamples."""
    pre_rels = [r for r in assumptions if not is_body_definition(r, body_definitions)]
    sign_subs = _extract_sign_subs(pre_rels, env, exact=exact)
    guard_issue = verify_domain_guards(
        goal, assumptions, env, sign_subs, _sample_points, _finite, exact=exact, body_definitions=body_definitions
    )
    if guard_issue is not None:
        status, msg = guard_issue
        if status in ("refuted", "inconsistent"):
            return Outcome(False, None, msg)
        if (proved := _prove_with_sign_assumptions(goal, assumptions, env, exact=exact, body_definitions=body_definitions)) is not None:
            return proved
        return Outcome(False, None, msg)
    neg_goal = {**goal, "op": _NEGATE_OP[goal["op"]]}
    sat_ok, _, _ = check_fn_contract_sat(neg_goal, assumptions, env, exact=exact)
    if not sat_ok:
        return Outcome(True, None, "proved: implied by assumptions")
    if (proved := _prove_with_sign_assumptions(goal, assumptions, env, exact=exact, body_definitions=body_definitions)) is not None:
        return proved
    if outcome.message.startswith("undecided"):
        return _counterexample_with_assumptions(goal, assumptions, env, exact=exact)
    return None


def _prove_with_sign_assumptions(
    goal: dict[str, Any], assumptions: list[dict[str, Any]], env: Env,
    *, exact: bool = False, body_definitions: tuple[str, ...] = (),
) -> Outcome | None:
    """Soundly substitutes positive/negative symbol assumptions from linear bounds, re-eliminates, and re-attempts proof."""
    pre_rels = [r for r in assumptions if not is_body_definition(r, body_definitions)]
    sign_subs = _extract_sign_subs(pre_rels, env, exact=exact)
    if not sign_subs:
        return None
    signed_env: Env = {k: Term(t.value.xreplace(sign_subs), t.magnitude) for k, t in env.items()}
    for sym, signed_sym in sign_subs.items():
        signed_env.setdefault(sym.name, Term(signed_sym, twin(sym)))
    try:
        eliminate(assumptions, signed_env, exact=exact)
        signed_outcome = _judge(goal, signed_env, 0, exact=exact)
    except Inconsistent as error:
        return Outcome(False, None, f"refuted: {error}")
    except (Undecided, ArithmeticError):
        return None
    return Outcome(True, signed_outcome.residual, "proved: implied by assumptions") if signed_outcome.passed else None


def _extract_sign_subs(
    assumptions: list[dict[str, Any]], env: Env, *, exact: bool = False
) -> dict[Symbol, Symbol]:
    """Extracts sound sign assumptions (`positive`, `nonnegative`, `negative`, `nonpositive`) from univariate bounds."""
    bounds: dict[Symbol, str] = {}
    rank = {"nonnegative": 1, "positive": 2, "nonpositive": 1, "negative": 2}
    for rel in assumptions:
        op = rel["op"]
        if op not in _FLIP_OP:
            continue
        try:
            expr = expand(difference(evaluate(rel["lhs"], env), evaluate(rel["rhs"], env)).exact)
            if len(expr.free_symbols) != 1:
                continue
            [sym] = expr.free_symbols
            indep, dep = expr.as_independent(sym, as_Add=True)
            coeff, var = dep.as_independent(sym, as_Add=False)
            if var != sym or coeff.free_symbols or indep.free_symbols:
                continue
            av, bv = constant(coeff, exact=exact), constant(indep, exact=exact)
            if av == 0:
                continue
            norm_op, bound = (op if av > 0 else _FLIP_OP[op]), -bv / av
        except (Undecided, ArithmeticError):
            continue
        sign = (
            "positive" if (norm_op == "Gt" and bound >= 0) or (norm_op == "Ge" and bound > 0)
            else "nonnegative" if norm_op == "Ge" and bound == 0
            else "negative" if (norm_op == "Lt" and bound <= 0) or (norm_op == "Le" and bound < 0)
            else "nonpositive" if norm_op == "Le" and bound == 0
            else None
        )
        if sign is None:
            continue
        prev = bounds.get(sym)
        if prev is None:
            bounds[sym] = sign
        elif (prev in ("positive", "nonnegative")) != (sign in ("positive", "nonnegative")):
            bounds.pop(sym, None)
        elif rank[sign] > rank[prev]:
            bounds[sym] = sign
    return {sym: Symbol(sym.name, **{sign: True}) for sym, sign in bounds.items()}


def _sample_points(count: int, *, include_positive: bool = False) -> list[list[Rational]]:
    random = Random(0)
    seeds = (0, 1, -1, 2, -2, 10) if include_positive else (0, 1, -1)
    points = [[Rational(v)] * count for v in seeds]
    if include_positive:
        points.append([Rational(1, 2)] * count)
    for exponent in (0, 1, 3, 6):
        for _ in range(4):
            sizes = [Rational(10) ** random.randint(-exponent, exponent) for _ in range(count)]
            points.append([size * random.choice((-3, -2, 2, 3)) for size in sizes])
            if include_positive:
                points.append([size * random.choice((1, 2, 3, 5)) for size in sizes])
    return points


def _counterexample_with_assumptions(
    goal: dict[str, Any], assumptions: list[dict[str, Any]], env: Env, *, exact: bool = False
) -> Outcome | None:
    """Finds a concrete point satisfying all assumptions (and domain guards) while violating `goal`."""
    op = goal["op"]
    delta = difference(evaluate(goal["lhs"], env), evaluate(goal["rhs"], env))
    forms = [delta.exact] if exact else [delta.raw]
    if not exact and op in _STRICT and delta.exact != delta.settled:
        forms.append(delta.exact)
    checked: list[tuple[str, Expr]] = []
    for rel in assumptions:
        try:
            lhs, g_l = _eval_relaxed(rel["lhs"], env)
            rhs, g_r = _eval_relaxed(rel["rhs"], env)
        except (Undefined, Undecided):
            return None
        checked.extend((*g_l, *g_r, (rel["op"], lhs - rhs)))

    unknowns = set().union(*(f.free_symbols for f in forms), *(e.free_symbols for _, e in checked))
    if not unknowns or _caveat(unknowns, env, 0):
        return None
    symbols = sorted(unknowns, key=lambda s: s.name)
    for point in _sample_points(len(symbols), include_positive=True):
        values = dict(zip(symbols, point))
        try:
            if not all(_HOLDS[a_op](constant(e.xreplace(values), exact=exact)) for a_op, e in checked):
                continue
            goal_holds = all(_HOLDS[op](constant(f.xreplace(values), exact=exact)) for f in forms)
        except (Undecided, ArithmeticError, TypeError, ValueError):
            continue
        if not goal_holds:
            ce = ", ".join(f"{s.name} = {_finite(val)}" for s, val in values.items())
            return Outcome(False, None, f"refuted: fails for {ce}")
    return None


def _judge(goal: dict[str, Any], env: Env, unused: int, *, exact: bool = False) -> Outcome:
    op = goal["op"]
    delta = difference(evaluate(goal["lhs"], env), evaluate(goal["rhs"], env))
    if exact:
        primary, forms = delta.exact, [delta.exact]
    else:
        primary, forms = delta.settled, [delta.raw]
        # Differences within rounding never help a strict comparison: it must hold with and without them.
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
    for point in _sample_points(len(symbols)):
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
