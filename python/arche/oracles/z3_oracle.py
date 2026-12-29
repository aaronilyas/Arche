"""Optional Z3 real-arithmetic SMT prover for universal implication obligations with domain-guard soundness.
Inputs: `goal` relation, `assumptions` list, `bindings` (`dict[str, float]`), `timeout_ms`, `body_definitions`; output: `(bool, float | None, str) | None`."""

from __future__ import annotations

import math
import time
from collections.abc import Collection
from fractions import Fraction
from typing import Any

try:
    import z3
except ImportError:
    z3 = None

from arche.oracles.ensures_guards import is_body_definition
from arche.oracles.postfix import _parts

_MAX_INT_EXP = 32
_MAX_HALF_EXP = 16
_REL_OPS = {
    "Lt": lambda a, b: a < b, "Le": lambda a, b: a <= b,
    "Gt": lambda a, b: a > b, "Ge": lambda a, b: a >= b,
    "Eq": lambda a, b: a == b, "Ne": lambda a, b: a != b,
}


class _Unsupported(Exception):
    """Raised when an expression uses an operator outside the supported Z3 real-arithmetic fragment."""


def is_available() -> bool:
    """Whether `z3-solver` is installed and importable."""
    return z3 is not None


def try_prove_smt(
    goal: dict[str, Any],
    assumptions: list[dict[str, Any]],
    bindings: dict[str, float],
    timeout_ms: int = 2000,
    body_definitions: Collection[str] = (),
) -> tuple[bool, float | None, str] | None:
    """Attempts to prove or refute `assumptions => goal` in Z3 over the reals with domain-guard soundness."""
    if z3 is None:
        return None
    deadline = time.monotonic() + max(timeout_ms, 1) / 1000.0
    try:
        return _prove_smt(goal, assumptions, bindings, deadline, body_definitions=body_definitions)
    except (_Unsupported, z3.Z3Exception):
        return None


def _prove_smt(
    goal: dict[str, Any],
    assumptions: list[dict[str, Any]],
    bindings: dict[str, float],
    deadline: float,
    *,
    body_definitions: Collection[str] = (),
) -> tuple[bool, float | None, str] | None:
    body_defs = set(body_definitions) | {"result"}
    bound_vals = {name: _real_val(float(val)) for name, val in bindings.items()}
    pre_bound = {k: v for k, v in bound_vals.items() if k not in body_defs}
    user_vars: dict[str, Any] = {}
    aux_counter = [0]
    pre_rels = [r for r in assumptions if not is_body_definition(r, body_defs)]
    body_rels = [r for r in assumptions if is_body_definition(r, body_defs)]

    # 1. Translate all relations up-front so unsupported ops bail out before invoking Z3.
    pre_constraints: list[Any] = []
    for rel in pre_rels:
        lhs, g_l, aux_l = _translate(rel["lhs"], pre_bound, user_vars, aux_counter)
        rhs, g_r, aux_r = _translate(rel["rhs"], pre_bound, user_vars, aux_counter)
        pre_constraints.extend((*aux_l, *aux_r, *(g for g, _ in (*g_l, *g_r)), _make_rel(rel["op"], lhs, rhs)))

    translated_bodies = [
        (brel["lhs"][0]["Quantity"], *_translate(brel["rhs"], pre_bound, user_vars, aux_counter))
        for brel in body_rels
    ]
    goal_aux: list[Any] = []
    g_lhs, g_l_guards, _ = _translate(goal["lhs"], bound_vals, user_vars, aux_counter, aux_out=goal_aux)
    g_rhs, g_r_guards, _ = _translate(goal["rhs"], bound_vals, user_vars, aux_counter, aux_out=goal_aux)
    goal_rel = _make_rel(goal["op"], g_lhs, g_rhs)

    # 2. Preconditions must be satisfiable (not contradictory).
    if pre_constraints:
        status, _ = _check_sat(pre_constraints, deadline)
        if status != "sat":
            return None if status == "unknown" else (False, None, "inconsistent assumptions: preconditions are unsatisfiable (z3)")

    # 3. Verify domain guards of `result = ...` and `derive` bindings sequentially against prior verified constraints.
    all_constraints = list(pre_constraints)
    verified_body_names: set[str] = set()
    for lhs_name, rhs, body_guards, body_aux in translated_bodies:
        unverified = body_defs - verified_body_names
        if (guard_res := _verify_guards(all_constraints, body_guards, deadline, user_vars, exclude=unverified)) is not None:
            return None if guard_res == "unknown" else guard_res
        lhs_var = user_vars.setdefault(lhs_name, z3.Real(lhs_name))
        all_constraints.extend((*body_aux, lhs_var == rhs))
        verified_body_names.add(lhs_name)

    if body_rels:
        all_status, _ = _check_sat(all_constraints, deadline)
        if all_status != "sat":
            return None if all_status == "unknown" else (False, None, "inconsistent assumptions: assumptions are unsatisfiable (z3)")

    # 4. Every domain guard of `goal` must be implied by all assumptions before negating `goal`.
    if (guard_res := _verify_guards(all_constraints, (*g_l_guards, *g_r_guards), deadline, user_vars)) is not None:
        return None if guard_res == "unknown" else guard_res

    # 5. Check `assumptions && !goal`.
    final_status, model = _check_sat([*all_constraints, *goal_aux, z3.Not(goal_rel)], deadline)
    if final_status == "unsat":
        return (True, None, "proved (z3): implied by assumptions")
    if final_status == "sat":
        return (False, None, f"refuted (z3): fails for {_format_model(model, user_vars)}")
    return None


def _verify_guards(
    base: list[Any],
    guards: Any,
    deadline: float,
    user_vars: dict[str, Any],
    *,
    exclude: set[str] | None = None,
) -> tuple[bool, float | None, str] | str | None:
    for guard_expr, aux_snap in guards:
        status, model = _check_sat([*base, *aux_snap, z3.Not(guard_expr)], deadline)
        if status == "unknown":
            return "unknown"
        if status == "sat":
            return (False, None, f"refuted (z3): domain guard violated for {_format_model(model, user_vars, exclude=exclude)}")
    return None


def _real_val(value: float) -> Any:
    if not math.isfinite(value):
        raise _Unsupported("non-finite number")
    frac = Fraction(repr(float(value)))
    return z3.Q(frac.numerator, frac.denominator)


def _int_pow(base: Any, exp: int) -> Any:
    if exp == 0:
        return z3.Q(1, 1)
    result, factor, n = None, base, exp
    while n > 0:
        if n & 1:
            result = factor if result is None else result * factor
        n >>= 1
        if n > 0:
            factor = factor * factor
    return result


def _make_sqrt(arg: Any, guards: list[tuple[Any, list[Any]]], aux: list[Any], aux_counter: list[int], *, strict: bool = False) -> Any:
    guards.append((arg > 0 if strict else arg >= 0, list(aux)))
    s = z3.Real(f"__sqrt_{aux_counter[0]}")
    aux_counter[0] += 1
    aux.extend((s >= 0, s * s == arg))
    return s


def _translate(
    code: list[Any],
    bound_vals: dict[str, Any],
    user_vars: dict[str, Any],
    aux_counter: list[int],
    *,
    aux_out: list[Any] | None = None,
) -> tuple[Any, list[tuple[Any, list[Any]]], list[Any]]:
    """Translates postfix code into `(z3_expr, [(guard, aux_snapshot), ...], aux_constraints)`."""
    stack: list[Any] = []
    guards: list[tuple[Any, list[Any]]] = []
    aux: list[Any] = aux_out if aux_out is not None else []
    for instruction in code:
        kind, operand = _parts(instruction)
        if kind == "Number":
            stack.append(_real_val(float(operand)))
            continue
        if kind == "Quantity":
            stack.append(bound_vals[operand] if operand in bound_vals else user_vars.setdefault(operand, z3.Real(operand)))
            continue
        val = stack.pop()
        if kind == "Neg":
            stack.append(-val)
        elif kind == "Pow":
            stack.append(_translate_int_pow(val, operand, guards, aux))
        elif kind == "Call":
            stack.append(_translate_call(operand, val, stack, guards, aux, aux_counter))
        elif kind in ("Add", "Sub", "Mul", "Div"):
            left = stack.pop()
            if kind == "Div":
                guards.append((val != 0, list(aux)))
                stack.append(left / val)
            else:
                stack.append(left + val if kind == "Add" else left - val if kind == "Sub" else left * val)
        else:
            raise _Unsupported(f"unsupported instruction `{kind}`")
    if len(stack) != 1:
        raise _Unsupported("malformed postfix stack")
    return stack[0], guards, aux


def _translate_int_pow(val: Any, exp: Any, guards: list[tuple[Any, list[Any]]], aux: list[Any]) -> Any:
    if not isinstance(exp, int) or isinstance(exp, bool) or abs(exp) > _MAX_INT_EXP:
        raise _Unsupported(f"unsupported exponent `{exp}`")
    if exp < 0:
        guards.append((val != 0, list(aux)))
        return z3.Q(1, 1) / _int_pow(val, -exp)
    return _int_pow(val, exp)


def _translate_call(
    name: str, val: Any, stack: list[Any], guards: list[tuple[Any, list[Any]]], aux: list[Any], aux_counter: list[int]
) -> Any:
    if name == "sqrt":
        return _make_sqrt(val, guards, aux, aux_counter)
    if name == "abs":
        return z3.If(val >= 0, val, -val)
    if name == "min":
        left = stack.pop()
        return z3.If(left <= val, left, val)
    if name == "max":
        left = stack.pop()
        return z3.If(left >= val, left, val)
    if name == "pow":
        left = stack.pop()
        if not z3.is_rational_value(val):
            raise _Unsupported("non-constant exponent in `pow`")
        num, den = val.numerator_as_long(), val.denominator_as_long()
        if den == 1:
            return _translate_int_pow(left, num, guards, aux)
        if den == 2 and abs(num) <= _MAX_HALF_EXP:
            s = _make_sqrt(left, guards, aux, aux_counter, strict=num < 0)
            return z3.Q(1, 1) / _int_pow(s, -num) if num < 0 else _int_pow(s, num)
        raise _Unsupported(f"unsupported rational exponent `{num}/{den}` in `pow`")
    raise _Unsupported(f"unsupported function `{name}`")


def _make_rel(op: str, lhs: Any, rhs: Any) -> Any:
    fn = _REL_OPS.get(op)
    if fn is None:
        raise _Unsupported(f"unsupported relation `{op}`")
    return fn(lhs, rhs)


def _check_sat(constraints: list[Any], deadline: float) -> tuple[str, Any]:
    remaining_ms = int((deadline - time.monotonic()) * 1000)
    if remaining_ms <= 0:
        return "unknown", None
    solver = z3.Solver()
    solver.set("timeout", remaining_ms)
    solver.add(constraints)
    result = solver.check()
    if result == z3.unsat:
        return "unsat", None
    return ("sat", solver.model()) if result == z3.sat else ("unknown", None)


def _format_model(model: Any, user_vars: dict[str, Any], *, exclude: set[str] | None = None) -> str:
    skip = exclude or set()
    parts = [f"{name} = {_val_str(model.eval(user_vars[name], model_completion=True))}" for name in sorted(user_vars) if name not in skip]
    return ", ".join(parts) if parts else "constant values"


def _val_str(val: Any) -> str:
    if z3.is_rational_value(val):
        fval = float(val.as_fraction())
        return str(fval) if math.isfinite(fval) else str(val)
    if z3.is_algebraic_value(val):
        fval = float(val.approx(10).as_fraction())
        return str(fval) if math.isfinite(fval) else str(val)
    return str(val)
