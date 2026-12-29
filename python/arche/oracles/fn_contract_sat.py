"""Joint satisfiability checking for runtime-guarded `fn` contracts (`requires:` / `assume:` / `in Field`).
Inputs: `goal` relation, `assumptions` relations, `Env` after elimination; output: `(passed, residual, message)`."""

from __future__ import annotations

from typing import Any

from sympy import Add, Eq, Expr, Ne, S, Symbol, cos, expand, fraction, together
from sympy.solvers.inequalities import reduce_inequalities

from arche.oracles.elimination import Inconsistent, eliminate
from arche.oracles.postfix import (
    _BINARY_FUNCTIONS,
    _DERIVATIVES,
    _FUNCTIONS,
    Env,
    Undefined,
    _parts,
    _render,
)
from arche.oracles.signs import Undecided, constant, nonzero, positive, vanishes
from arche.oracles.terms import number, quantity

_HOLDS = {
    "Lt": lambda d: d < 0, "Le": lambda d: d <= 0,
    "Gt": lambda d: d > 0, "Ge": lambda d: d >= 0,
    "Eq": lambda d: d == 0, "Ne": lambda d: d != 0,
}
_STRICT = {"Lt", "Gt", "Ne"}
_NEGATE_OP = {"Lt": "Ge", "Le": "Gt", "Gt": "Le", "Ge": "Lt", "Eq": "Ne", "Ne": "Eq"}
_MAX_FM_INEQS = 250


def check_fn_contract_sat(
    goal: dict[str, Any],
    assumptions: list[dict[str, Any]],
    env: Env,
    *,
    exact: bool = False,
) -> tuple[bool, float | None, str]:
    """Refutes unsatisfiable single or conjoined `fn` contracts; otherwise accepts as runtime-guarded."""
    joint_env = dict(env)
    all_rels = [*assumptions, goal]
    try:
        eliminate(all_rels, joint_env, exact=exact)
    except Inconsistent as error:
        return (False, None, f"refuted: contradictory contracts ({error})")

    constraints: list[tuple[str, Expr]] = []
    for rel in all_rels:
        try:
            lhs, g_l = _eval_relaxed(rel["lhs"], joint_env)
            rhs, g_r = _eval_relaxed(rel["rhs"], joint_env)
        except Undefined as error:
            return (False, None, f"refuted: unsatisfiable contract ({error})")
        except Undecided:
            continue
        constraints.extend(g_l)
        constraints.extend(g_r)
        constraints.append((rel["op"], lhs - rhs))

    for op, delta in constraints:
        if (reason := _refute_single(op, delta, exact=exact)) is not None:
            return (False, None, reason)
    if (reason := _fourier_motzkin_refute(constraints, exact=exact)) is not None:
        return (False, None, reason)
    if (reason := _univariate_refute(constraints)) is not None:
        return (False, None, reason)
    return (True, None, "runtime-guarded (satisfiable contract)")


def _eval_relaxed(code: list[Any], env: Env) -> tuple[Expr, list[tuple[str, Expr]]]:
    """Evaluates postfix code symbolically, turning symbolic domain requirements into explicit guards."""
    stack: list[tuple[int, Expr]] = []
    guards: list[tuple[str, Expr]] = []
    for index, instruction in enumerate(code):
        kind, operand = _parts(instruction)
        if kind == "Number":
            stack.append((index, number(operand).value))
            continue
        if kind == "Quantity":
            stack.append((index, (env.get(operand) or quantity(operand)).value))
            continue
        start, val = stack.pop()
        if kind == "Neg":
            result = -val
        elif kind == "Pow":
            if operand < 0:
                _guard_nonzero(val, guards)
            result = val ** operand
        elif kind == "Call" and operand in _DERIVATIVES:
            name = f"{operand}({_render(code[start:index])})"
            result = (env.get(name) or quantity(name)).value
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
    return result, guards


def _guard_nonzero(expr: Expr, guards: list[tuple[str, Expr]]) -> None:
    if (not expr.free_symbols and constant(expr) == 0) or vanishes(expr, thorough=False):
        raise Undefined("division by zero")
    guards.append(("Ne", expr))


def _apply_op_relaxed(kind: str, left: Expr, right: Expr, guards: list[tuple[str, Expr]]) -> Expr:
    if kind == "Add":
        return left + right
    if kind == "Sub":
        return left - right
    if kind == "Mul":
        return left * right
    if kind == "Div":
        _guard_nonzero(right, guards)
        return left / right
    raise Undecided(f"unsupported instruction `{kind}`")


def _apply_unary_relaxed(name: str, arg: Expr, guards: list[tuple[str, Expr]]) -> Expr:
    if name not in _FUNCTIONS:
        raise Undecided(f"unsupported function `{name}`")
    if name == "sqrt":
        if not arg.free_symbols and constant(arg) < 0:
            raise Undefined("sqrt of negative constant")
        guards.append(("Ge", arg))
    elif name in ("ln", "log10", "log2"):
        if not arg.free_symbols and constant(arg) <= 0:
            raise Undefined("log of non-positive constant")
        guards.append(("Gt", arg))
    elif name == "tan":
        _guard_nonzero(cos(arg), guards)
    elif name in ("asin", "acos"):
        guards.extend([("Ge", arg + 1), ("Ge", 1 - arg)])
    return _FUNCTIONS[name](arg)


def _apply_binary_relaxed(name: str, left: Expr, right: Expr, guards: list[tuple[str, Expr]]) -> Expr:
    if name == "pow":
        if right.is_integer is True and right < 0:
            _guard_nonzero(left, guards)
        elif right.is_integer is not True:
            guards.append(("Gt", left))
    return _BINARY_FUNCTIONS[name](left, right)


def _refute_single(op: str, delta: Expr, *, exact: bool = False) -> str | None:
    """Returns a refutation reason if `delta <op> 0` has no real solution on its domain."""
    num, den = fraction(together(delta))
    if not den.free_symbols and constant(den, exact=exact) == 0:
        return "refuted: unsatisfiable contract (division by zero)"
    if op == "Eq":
        if (not num.free_symbols and constant(num, exact=exact) != 0) or (
            num.free_symbols and nonzero(num, thorough=True, exact=exact)
        ):
            return f"refuted: unsatisfiable contract (`{delta} == 0` has no real solution)"
        return None
    if op == "Ne":
        if (not num.free_symbols and constant(num, exact=exact) == 0) or (
            num.free_symbols and vanishes(num, thorough=True, exact=exact)
        ):
            return f"refuted: unsatisfiable contract (`{delta} != 0` never holds)"
        return None
    signed = expand(num * den)
    if not signed.free_symbols:
        val = constant(signed, exact=exact)
        return None if _HOLDS[op](val) else f"refuted: unsatisfiable contract (lhs - rhs is {val.evalf(6)} in SI units)"
    neg_op = _NEGATE_OP[op]
    target = signed if neg_op in ("Gt", "Ge") else -signed
    if positive(target, neg_op in _STRICT, thorough=True, exact=exact) is True:
        return f"refuted: unsatisfiable contract (`{delta}` never satisfies `{op}`)"
    return None


def _extract_linear(expr: Expr) -> tuple[dict[Symbol, Expr], Expr] | None:
    """Extracts `(coeffs, const)` for a linear expression `sum(c_i * x_i) + const`, else `None`."""
    expr = expand(expr)
    if expr.has(S.NaN, S.ComplexInfinity, S.Infinity, S.NegativeInfinity):
        return None
    coeffs: dict[Symbol, Expr] = {}
    const = S.Zero
    for term in Add.make_args(expr):
        syms = term.free_symbols
        if not syms:
            const += term
            continue
        if len(syms) != 1:
            return None
        [sym] = syms
        coeff, dep = term.as_independent(sym, as_Add=False)
        if dep != sym or coeff.free_symbols:
            return None
        coeffs[sym] = coeffs.get(sym, S.Zero) + coeff
    return {s: c for s, c in coeffs.items() if c != 0}, const


def _fourier_motzkin_refute(constraints: list[tuple[str, Expr]], *, exact: bool = False) -> str | None:
    """Exact Fourier-Motzkin elimination over linear constraints (`>`, `>=`, `<`, `<=`, `==`)."""
    ineqs: list[tuple[dict[Symbol, Expr], Expr, bool]] = []
    for op, delta in constraints:
        if op == "Ne" or (lin := _extract_linear(delta)) is None:
            continue
        coeffs, const = lin
        if op in ("Gt", "Ge"):
            ineqs.append((coeffs, const, op == "Gt"))
        elif op in ("Lt", "Le"):
            ineqs.append(({s: -c for s, c in coeffs.items()}, -const, op == "Lt"))
        elif op == "Eq":
            ineqs.append((coeffs, const, False))
            ineqs.append(({s: -c for s, c in coeffs.items()}, -const, False))

    for var in sorted({s for c, _, _ in ineqs for s in c}, key=lambda s: s.name):
        pos, neg, zero = [], [], []
        for coeffs, const, strict in ineqs:
            coeff = coeffs.get(var, S.Zero)
            if coeff == 0:
                zero.append((coeffs, const, strict))
                continue
            rest = {s: c for s, c in coeffs.items() if s != var}
            if constant(coeff, exact=exact) > 0:
                pos.append(({s: c / coeff for s, c in rest.items()}, const / coeff, strict))
            else:
                neg.append(({s: c / (-coeff) for s, c in rest.items()}, const / (-coeff), strict))
        combined = list(zero)
        for p_c, p_k, p_s in pos:
            for n_c, n_k, n_s in neg:
                merged = dict(p_c)
                for s, c in n_c.items():
                    merged[s] = merged.get(s, S.Zero) + c
                merged = {s: c for s, c in merged.items() if c != 0}
                new_k, new_s = p_k + n_k, p_s or n_s
                if not merged:
                    val = constant(new_k, exact=exact)
                    if (new_s and val <= 0) or (not new_s and val < 0):
                        return "refuted: contradictory contracts (no real values satisfy all preconditions)"
                else:
                    combined.append((merged, new_k, new_s))
                if len(combined) > _MAX_FM_INEQS:
                    return None
        ineqs = combined
    return None


def _univariate_refute(constraints: list[tuple[str, Expr]]) -> str | None:
    """Checks subsets of constraints sharing a single symbol via SymPy `reduce_inequalities`."""
    ops = {
        "Lt": lambda d: d < 0, "Le": lambda d: d <= 0,
        "Gt": lambda d: d > 0, "Ge": lambda d: d >= 0,
        "Eq": lambda d: Eq(d, 0), "Ne": lambda d: Ne(d, 0),
    }
    by_sym: dict[Symbol, list[Expr]] = {}
    for op, delta in constraints:
        if len(delta.free_symbols) == 1 and op in ops:
            [sym] = delta.free_symbols
            by_sym.setdefault(sym, []).append(ops[op](delta))
    for sym, rels in by_sym.items():
        if len(rels) < 2:
            continue
        try:
            if reduce_inequalities(rels, sym) in (S.false, False):
                return f"refuted: contradictory contracts on `{sym}`"
        except Exception:
            continue
    return None
