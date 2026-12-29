"""Symbolic derivative-aware ODE/PDE residual prover and Tier-2 proof dispatcher (ODE -> SymPy -> Z3).
Inputs: obligation request `dict` (`goal`, `assumptions`, `bindings`, optional `body_definitions`/`diff_vars`/`timeout`); output: `Outcome`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sympy import Derivative, Expr, I, S, Symbol, cancel, diff, expand, powsimp, radsimp, simplify, trigsimp

from arche.oracles import z3_oracle
from arche.oracles.ensures_guards import collect_expr_guards, constraints_unsat, find_guard_counterexample, guard_implied, is_body_definition, is_result_definition
from arche.oracles.fn_contract_sat import _apply_binary_relaxed, _apply_op_relaxed, _apply_unary_relaxed, _guard_nonzero
from arche.oracles.postfix import _BINARY_FUNCTIONS, _DERIVATIVES, Env, Undefined, _parts, _render, is_opaque
from arche.oracles.prover import _HOLDS, Outcome, _extract_sign_subs, _finite, _sample_points, prove
from arche.oracles.signs import Undecided, constant, nonzero, positive
from arche.oracles.terms import number, symbol

_DIFF_SPEC: dict[str, tuple[str, int]] = {"ddt": ("t", 1), "grad": ("x", 1), "laplacian": ("x", 2)}
_SIMPLIFY_STEPS = (expand, lambda e: powsimp(e, force=False), trigsimp, cancel, radsimp, simplify)


def has_derivative_call(code: list[Any]) -> bool:
    """Whether postfix `code` invokes any differential operator (`ddt`, `grad`, `div`, `curl`, `laplacian`)."""
    return any((parts := _parts(instr))[0] == "Call" and parts[1] in _DERIVATIVES for instr in code)


def obligation_has_derivatives(request: dict[str, Any]) -> bool:
    """Whether an obligation's goal or any of its assumptions invokes a differential operator."""
    rels = (request["goal"], *request.get("assumptions", ()))
    return any(has_derivative_call(rel["lhs"]) or has_derivative_call(rel["rhs"]) for rel in rels)


def prove_ode_residual(request: dict[str, Any]) -> Outcome:
    """Proves or refutes symbolic ODE/PDE residual identities with domain-guard soundness."""
    try:
        return _prove_ode_residual_impl(request)
    except Undefined as error:
        return Outcome(False, None, f"refuted: domain guard violated ({error})")
    except Undecided:
        return Outcome(False, None, "undecided: could not prove symbolic derivative identity")
    except Exception as error:
        return Outcome(False, None, f"undecided: symbolic derivative check failed ({type(error).__name__})")


def prove_obligation_tier2(request: dict[str, Any]) -> Outcome:
    """Tier-2 dispatcher: symbolic ODE residual (for `derive` steps) -> SymPy prover -> optional Z3 fallback."""
    fn_contract = bool(request.get("fn_contract", False))
    is_derive = request.get("derive_step") is not None
    if is_derive and obligation_has_derivatives(request) and not fn_contract:
        ode_outcome = prove_ode_residual(request)
        if ode_outcome.passed or ode_outcome.message.startswith(("refuted", "inconsistent")):
            return ode_outcome

    outcome = prove(request)
    if not outcome.passed and outcome.message.startswith("undecided") and not fn_contract and z3_oracle.is_available():
        timeout_ms = int(min(float(request.get("timeout", 5.0)), 5.0) * 1000)
        z3_res = z3_oracle.try_prove_smt(
            request["goal"],
            request["assumptions"],
            request["bindings"],
            timeout_ms=timeout_ms,
            body_definitions=request.get("body_definitions", ()),
        )
        if z3_res is not None:
            return Outcome(*z3_res)
    return outcome


def _prove_ode_residual_impl(request: dict[str, Any]) -> Outcome:
    exact = bool(request.get("exact", False))
    goal, assumptions, bindings = request["goal"], list(request.get("assumptions", ())), dict(request.get("bindings", {}))
    diff_vars: dict[str, str] = dict(request.get("diff_vars", {}))
    body_defs = set(request.get("body_definitions", ())) | {"result"}
    non_result_defs, result_rels, pre_rels, def_guards = _extract_definitions(assumptions, bindings, body_defs, diff_vars)

    base_env: Env = {k: number(v) for k, v in bindings.items() if k not in body_defs}
    sign_subs = _extract_sign_subs(pre_rels, base_env, exact=exact)
    pre_constraints: list[tuple[str, Expr]] = []
    for rel in pre_rels:
        pre_guards: list[tuple[str, Expr]] = []
        try:
            lhs = _eval_symbolic_deriv(rel["lhs"], non_result_defs, pre_guards, diff_vars)
            rhs = _eval_symbolic_deriv(rel["rhs"], non_result_defs, pre_guards, diff_vars)
        except Undefined as error:
            return Outcome(False, None, f"inconsistent assumptions: {error}")
        except Undecided:
            continue
        pre_constraints.extend((*pre_guards, (rel["op"], lhs - rhs)))

    if pre_constraints and constraints_unsat(pre_constraints, exact=exact) is not None:
        return Outcome(False, None, "inconsistent assumptions: preconditions are unsatisfiable")

    all_defs = dict(non_result_defs)
    for rel in result_rels:
        if "result" not in all_defs and "result" not in _code_quantities(rel["rhs"]):
            local_guards: list[tuple[str, Expr]] = []
            expr = _eval_symbolic_deriv(rel["rhs"], all_defs, local_guards, diff_vars)
            if symbol("result") not in expr.free_symbols:
                all_defs["result"] = expr
                def_guards.extend(local_guards)

    goal_guards: list[tuple[str, Expr]] = []
    g_lhs = _eval_symbolic_deriv(goal["lhs"], all_defs, goal_guards, diff_vars)
    g_rhs = _eval_symbolic_deriv(goal["rhs"], all_defs, goal_guards, diff_vars)

    for g_op, g_expr in (*def_guards, *goal_guards):
        if not guard_implied(g_op, g_expr, pre_constraints, sign_subs, exact=exact):
            ce = find_guard_counterexample(g_op, g_expr, pre_constraints, _sample_points, _finite, exact=exact)
            if ce is not None:
                return Outcome(False, None, f"refuted: domain guard violated for {ce}")
            return Outcome(False, None, "undecided: domain requirement not implied by preconditions")

    op, delta = goal["op"], g_lhs - g_rhs
    signed_delta = delta.xreplace(sign_subs) if sign_subs else delta
    if (proved := _check_delta_proved(op, signed_delta, exact=exact)) is not None:
        return proved
    if (ce_outcome := _probe_counterexample(op, delta, pre_constraints, exact=exact)) is not None:
        return ce_outcome
    return Outcome(False, None, "undecided: could not prove symbolic derivative identity")


def _code_quantities(code: list[Any]) -> set[str]:
    return {operand for instr in code for kind, operand in [_parts(instr)] if kind == "Quantity"}


def _single_lhs_name(rel: dict[str, Any]) -> str | None:
    lhs = rel.get("lhs")
    if rel.get("op") == "Eq" and isinstance(lhs, list) and len(lhs) == 1:
        kind, operand = _parts(lhs[0])
        if kind == "Quantity" and isinstance(operand, str):
            return operand
    return None


def _extract_definitions(
    assumptions: list[dict[str, Any]],
    bindings: dict[str, float],
    body_defs: set[str],
    diff_vars: Mapping[str, str],
) -> tuple[dict[str, Expr], list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, Expr]]]:
    defs: dict[str, Expr] = {k: number(v).value for k, v in bindings.items() if k not in body_defs}
    def_guards: list[tuple[str, Expr]] = []
    pre_rels, result_rels, pending = [], [], []
    explicit_body = len(body_defs) > 1
    for rel in assumptions:
        if is_result_definition(rel):
            result_rels.append(rel)
        elif (name := _single_lhs_name(rel)) is None or name in defs or name in _code_quantities(rel["rhs"]):
            pre_rels.append(rel)
        elif explicit_body and not is_body_definition(rel, body_defs):
            pre_rels.append(rel)
        else:
            pending.append((name, rel))

    while pending:
        pending_names = {n for n, _ in pending}
        next_pending, progressed = [], False
        for name, rel in pending:
            if name in defs:
                pre_rels.append(rel)
                continue
            if _code_quantities(rel["rhs"]) & pending_names:
                next_pending.append((name, rel))
                continue
            local_guards: list[tuple[str, Expr]] = []
            expr = _eval_symbolic_deriv(rel["rhs"], defs, local_guards, diff_vars)
            if symbol(name) in expr.free_symbols:
                pre_rels.append(rel)
                continue
            defs[name] = expr
            def_guards.extend(local_guards)
            progressed = True
        if not progressed:
            pre_rels.extend(rel for _, rel in next_pending)
            break
        pending = next_pending
    return defs, result_rels, pre_rels, def_guards


def _eval_symbolic_deriv(
    code: list[Any], defs: dict[str, Expr], guards: list[tuple[str, Expr]], diff_vars: Mapping[str, str]
) -> Expr:
    """Evaluates postfix code symbolically, expanding definitions and differentiating `ddt`/`grad`/`laplacian`."""
    stack: list[tuple[int, Expr]] = []
    for index, instruction in enumerate(code):
        kind, operand = _parts(instruction)
        if kind == "Number":
            stack.append((index, number(operand).value))
            continue
        if kind == "Quantity":
            stack.append((index, defs[operand] if operand in defs else symbol(operand)))
            continue
        start, val = stack.pop()
        if kind == "Neg":
            result = -val
        elif kind == "Pow":
            if operand < 0:
                _guard_nonzero(val, guards)
            result = val ** operand
        elif kind == "Call" and operand in _DERIVATIVES:
            result = _eval_derivative(operand, code[start:index], val, defs, diff_vars, guards)
        elif kind == "Call" and operand in _BINARY_FUNCTIONS:
            start, left = stack.pop()
            result = _apply_binary_relaxed(operand, left, val, guards)
        elif kind == "Call":
            result = _apply_unary_relaxed(operand, val, guards)
        else:
            start, left = stack.pop()
            result = _apply_op_relaxed(kind, left, val, guards)
        stack.append((start, result))
    [(_, result)] = stack
    return result


def _eval_derivative(
    op: str, arg_code: list[Any], arg_expr: Expr, defs: dict[str, Expr],
    diff_vars: Mapping[str, str], guards: list[tuple[str, Expr]],
) -> Expr:
    if (spec := _DIFF_SPEC.get(op)) is not None:
        default_var, order = spec
        var_sym = symbol(diff_vars.get(op) or default_var)
        bare_qty = len(arg_code) == 1 and _parts(arg_code[0])[0] == "Quantity"
        is_const_expr = not arg_expr.free_symbols and not (bare_qty and _parts(arg_code[0])[1] not in defs)
        if var_sym in arg_expr.free_symbols or is_const_expr:
            deriv = diff(arg_expr, var_sym, order)
            if deriv.has(Derivative, S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity, I):
                raise Undecided(f"could not differentiate `{op}` cleanly")
            collect_expr_guards(deriv, guards)
            return deriv
    opaque_name = f"{op}({_render(arg_code)})"
    return defs[opaque_name] if opaque_name in defs else symbol(opaque_name)


def _simplify_forms(expr: Expr) -> list[Expr]:
    forms = [expr]
    if expr == 0:
        return forms
    for fn in _SIMPLIFY_STEPS:
        for base in (forms[-1], expr):
            try:
                nxt = fn(base)
            except Exception:
                continue
            if nxt == 0:
                return [*forms, nxt]
            if nxt != forms[-1]:
                forms.append(nxt)
    return forms


def _check_delta_proved(op: str, signed_delta: Expr, *, exact: bool) -> Outcome | None:
    if op != "Eq" and (quick := _check_non_eq(op, signed_delta, exact=exact)) is not None:
        return quick
    forms = _simplify_forms(signed_delta)
    if op == "Eq":
        for form in forms:
            if form == 0 or (not form.free_symbols and constant(form, exact=exact) == 0):
                return Outcome(True, 0.0, "proved (ode): symbolic derivative residual is identically 0")
        return None
    for form in reversed(forms):
        if (verdict := _check_non_eq(op, form, exact=exact)) is not None:
            return verdict
    return None


def _check_non_eq(op: str, form: Expr, *, exact: bool) -> Outcome | None:
    if not form.free_symbols:
        val = constant(form, exact=exact)
        return (
            Outcome(True, _finite(val), "proved (ode): symbolic derivative relation holds")
            if _HOLDS[op](val)
            else Outcome(False, _finite(val), f"refuted (ode): lhs - rhs is {val.evalf(6)} in SI units")
        )
    if op == "Ne":
        return Outcome(True, None, "proved (ode): symbolic derivative relation holds") if nonzero(form, thorough=True, exact=exact) else None
    target = form if op in ("Gt", "Ge") else -form
    return Outcome(True, None, "proved (ode): symbolic derivative relation holds") if positive(target, op in ("Gt", "Lt"), thorough=True, exact=exact) is True else None


def _probe_counterexample(op: str, delta: Expr, pre_constraints: list[tuple[str, Expr]], *, exact: bool) -> Outcome | None:
    unknowns: set[Symbol] = set(delta.free_symbols).union(*(e.free_symbols for _, e in pre_constraints))
    if any(is_opaque(s.name) for s in unknowns):
        return None
    if not unknowns:
        val = constant(delta, exact=exact)
        return None if _HOLDS[op](val) else Outcome(False, _finite(val), f"refuted (ode): lhs - rhs is {val.evalf(6)} in SI units")
    symbols = sorted(unknowns, key=lambda s: s.name)
    for point in _sample_points(len(symbols), include_positive=True):
        values = dict(zip(symbols, point))
        try:
            if not all(_HOLDS[a_op](constant(e.xreplace(values), exact=exact)) for a_op, e in pre_constraints):
                continue
            d_val = constant(delta.xreplace(values), exact=exact)
        except (Undecided, ArithmeticError, TypeError, ValueError):
            continue
        if not _HOLDS[op](d_val):
            ce = ", ".join(f"{s.name} = {_finite(v)}" for s, v in values.items())
            return Outcome(False, _finite(d_val), f"refuted (ode): fails for {ce}")
    return None
