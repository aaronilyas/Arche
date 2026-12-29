"""Domain-guard and assumption-consistency verification for universal implication proofs (`ensures:` / laws / `derive`).
Inputs: `goal`, `assumptions`, `Env`, sign substitutions, `body_definitions`, `exact`; outputs: refutation/undecided `Outcome` or `None`."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from sympy import Expr, Pow, Symbol, acos, asin, cos, fraction, log, tan

from arche.oracles.elimination import Inconsistent, eliminate
from arche.oracles.fn_contract_sat import (
    _eval_relaxed,
    _fourier_motzkin_refute,
    _guard_nonzero,
    _refute_single,
    _univariate_refute,
)
from arche.oracles.postfix import Env, Undefined
from arche.oracles.signs import Undecided, constant, nonzero, positive

_HOLDS = {
    "Lt": lambda d: d < 0, "Le": lambda d: d <= 0,
    "Gt": lambda d: d > 0, "Ge": lambda d: d >= 0,
    "Eq": lambda d: d == 0, "Ne": lambda d: d != 0,
}
_NEGATE_OP = {"Lt": "Ge", "Le": "Gt", "Gt": "Le", "Ge": "Lt", "Eq": "Ne", "Ne": "Eq"}


def is_result_definition(rel: dict[str, Any]) -> bool:
    """Whether `rel` is a function-body definition `result == <expr>`."""
    return rel.get("op") == "Eq" and rel.get("lhs") == [{"Quantity": "result"}]


def is_body_definition(rel: dict[str, Any], body_definitions: Collection[str] = ()) -> bool:
    """Whether `rel` defines `result` or a `derive`-bound variable (`lhs == rhs`), never a trusted precondition."""
    if rel.get("op") != "Eq":
        return False
    lhs = rel.get("lhs")
    if not isinstance(lhs, list) or len(lhs) != 1 or not isinstance(lhs[0], dict):
        return False
    name = lhs[0].get("Quantity")
    return isinstance(name, str) and (name == "result" or name in body_definitions)


def collect_expr_guards(expr: Expr, guards: list[tuple[str, Expr]]) -> None:
    """Collects singularity/domain guards introduced by symbolic differentiation (e.g. `1 / sqrt(t)` -> `t > 0`)."""
    for node in expr.atoms(Pow):
        base, exp = node.as_base_exp()
        if not base.free_symbols:
            continue
        if exp.is_number:
            if exp < 0:
                if exp.is_integer is True:
                    _guard_nonzero(base, guards)
                else:
                    guards.append(("Gt", base))
            elif exp.is_integer is not True:
                guards.append(("Ge", base))
        else:
            guards.append(("Gt", base))
    for node in expr.atoms(log):
        if node.args[0].free_symbols:
            guards.append(("Gt", node.args[0]))
    for node in expr.atoms(tan):
        if node.args[0].free_symbols:
            _guard_nonzero(cos(node.args[0]), guards)
    for node in (*expr.atoms(asin), *expr.atoms(acos)):
        if node.args[0].free_symbols:
            guards.extend((("Ge", node.args[0] + 1), ("Ge", 1 - node.args[0])))
    _, den = fraction(expr)
    if den != 1 and den.free_symbols:
        _guard_nonzero(den, guards)


def constraints_unsat(constraints: list[tuple[str, Expr]], *, exact: bool = False) -> str | None:
    """Returns a refutation reason if `constraints` has no real solution, else `None`."""
    for op, delta in constraints:
        if (reason := _refute_single(op, delta, exact=exact)) is not None:
            return reason
    if (reason := _fourier_motzkin_refute(constraints, exact=exact)) is not None:
        return reason
    return _univariate_refute(constraints)


def eval_relation_constraints(
    rels: list[dict[str, Any]], env: Env, *, exact: bool = False
) -> tuple[list[tuple[str, Expr]], Env] | str:
    """Eliminates equations and lowers `rels` (plus their domain guards) into `(op, delta)` constraints."""
    local_env = dict(env)
    try:
        eliminate(rels, local_env, exact=exact)
    except Inconsistent as error:
        return f"inconsistent assumptions: {error}"
    constraints: list[tuple[str, Expr]] = []
    for rel in rels:
        try:
            lhs, g_l = _eval_relaxed(rel["lhs"], local_env)
            rhs, g_r = _eval_relaxed(rel["rhs"], local_env)
        except Undefined as error:
            return f"undefined operation ({error})"
        except Undecided:
            continue
        constraints.extend((*g_l, *g_r, (rel["op"], lhs - rhs)))
    return constraints, local_env


def guard_implied(
    g_op: str,
    g_expr: Expr,
    pre_constraints: list[tuple[str, Expr]],
    sign_subs: dict[Symbol, Symbol],
    *,
    exact: bool = False,
) -> bool:
    """Checks whether `g_expr <g_op> 0` is guaranteed to hold on every point satisfying `pre_constraints`."""
    signed = g_expr.xreplace(sign_subs) if sign_subs else g_expr
    try:
        if g_op == "Ge" and positive(signed, strict=False, thorough=True, exact=exact) is True:
            return True
        if g_op == "Gt" and positive(signed, strict=True, thorough=True, exact=exact) is True:
            return True
        if g_op == "Ne" and nonzero(signed, thorough=True, exact=exact) is True:
            return True
    except (Undecided, ArithmeticError):
        pass
    neg_guard = (_NEGATE_OP[g_op], g_expr)
    return constraints_unsat([*pre_constraints, neg_guard], exact=exact) is not None


def find_guard_counterexample(
    g_op: str,
    g_expr: Expr,
    pre_constraints: list[tuple[str, Expr]],
    sample_points_fn: Any,
    finite_fn: Any,
    *,
    exact: bool = False,
) -> str | None:
    """Searches sample points satisfying `pre_constraints` for one violating domain guard `g_expr <g_op> 0`."""
    unknowns = set(g_expr.free_symbols).union(*(e.free_symbols for _, e in pre_constraints))
    if not unknowns:
        try:
            if not _HOLDS[g_op](constant(g_expr, exact=exact)):
                return "constant domain violation"
        except (Undecided, ArithmeticError):
            pass
        return None
    symbols = sorted(unknowns, key=lambda s: s.name)
    for point in sample_points_fn(len(symbols), include_positive=True):
        values = dict(zip(symbols, point))
        try:
            if not all(_HOLDS[op](constant(e.xreplace(values), exact=exact)) for op, e in pre_constraints):
                continue
            ok = _HOLDS[g_op](constant(g_expr.xreplace(values), exact=exact))
        except (Undecided, ArithmeticError, TypeError, ValueError):
            continue
        if not ok:
            return ", ".join(f"{s.name} = {finite_fn(v)}" for s, v in values.items())
    return None


def verify_domain_guards(
    goal: dict[str, Any],
    assumptions: list[dict[str, Any]],
    env: Env,
    sign_subs: dict[Symbol, Symbol],
    sample_points_fn: Any,
    finite_fn: Any,
    *,
    exact: bool = False,
    body_definitions: Collection[str] = (),
) -> tuple[str, str] | None:
    """Verifies assumption consistency and that body / derive-binding / goal domain guards follow from preconditions.

    Returns `None` if UNSAT-of-negated-goal is sound to run, or `(status, message)` where `status` is
    `"refuted"`, `"inconsistent"`, or `"skip_unsat"`."""
    body_defs = set(body_definitions) | {"result"}
    body_rels = [r for r in assumptions if is_body_definition(r, body_defs)]
    pre_rels = [r for r in assumptions if not is_body_definition(r, body_defs)]

    # 1. Preconditions themselves must not be contradictory.
    pre_base_env = {k: v for k, v in env.items() if k not in body_defs}
    pre_eval = eval_relation_constraints(pre_rels, pre_base_env, exact=exact)
    if isinstance(pre_eval, str):
        return ("inconsistent", f"inconsistent assumptions: {pre_eval}")
    verified_constraints, verified_env = pre_eval
    if verified_constraints and constraints_unsat(verified_constraints, exact=exact) is not None:
        return ("inconsistent", "inconsistent assumptions: preconditions are unsatisfiable")

    # 2. Verify every domain guard of `result = ...` and `derive` bindings sequentially before trusting them.
    verified_rels = list(pre_rels)
    for brel in body_rels:
        try:
            _, body_guards = _eval_relaxed(brel["rhs"], verified_env)
        except Undefined as error:
            return ("refuted", f"refuted: function body or binding is undefined ({error})")
        except Undecided:
            return ("skip_unsat", "undecided: function body or binding could not be symbolically evaluated")
        for g_op, g_expr in body_guards:
            if not guard_implied(g_op, g_expr, verified_constraints, sign_subs, exact=exact):
                ce = find_guard_counterexample(
                    g_op, g_expr, verified_constraints, sample_points_fn, finite_fn, exact=exact
                )
                if ce is not None:
                    return ("refuted", f"refuted: body or binding undefined for {ce}")
                return ("skip_unsat", "undecided: body or binding domain requirement not implied by preconditions")
        verified_rels.append(brel)
        step_eval = eval_relation_constraints(verified_rels, pre_base_env, exact=exact)
        if isinstance(step_eval, str):
            return ("inconsistent", f"inconsistent assumptions: {step_eval}")
        verified_constraints, verified_env = step_eval

    # 3. Full assumptions (preconditions + verified body definitions) must be jointly consistent.
    all_eval = eval_relation_constraints(assumptions, env, exact=exact)
    if isinstance(all_eval, str):
        return ("inconsistent", f"inconsistent assumptions: {all_eval}")
    all_constraints, all_env = all_eval
    if all_constraints and constraints_unsat(all_constraints, exact=exact) is not None:
        return ("inconsistent", "inconsistent assumptions: assumptions are unsatisfiable")

    # 4. Every domain guard of `goal` itself must be implied by `assumptions` before negating `goal`.
    try:
        _, g_l = _eval_relaxed(goal["lhs"], all_env)
        _, g_r = _eval_relaxed(goal["rhs"], all_env)
    except Undefined as error:
        return ("refuted", f"refuted: goal is undefined ({error})")
    except Undecided:
        return ("skip_unsat", "undecided: goal could not be symbolically evaluated")
    for g_op, g_expr in (*g_l, *g_r):
        if not guard_implied(g_op, g_expr, all_constraints, sign_subs, exact=exact):
            ce = find_guard_counterexample(
                g_op, g_expr, all_constraints, sample_points_fn, finite_fn, exact=exact
            )
            if ce is not None:
                return ("refuted", f"refuted: goal undefined for {ce}")
            return ("skip_unsat", "undecided: goal domain requirement not implied by assumptions")
    return None
