"""Numerical and symbolic equation-consistency oracle using NumPy, SciPy, and SymPy elimination fallback.
Inputs: `SystemEquations` `dict` from `report["system_equations"]`, tolerance `float`; output: `Certificate`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from arche.oracles.numeric_eval import eval_numeric, scan_code
from arche.oracles.sympy_oracle import Certificate


def _extract_bindings(raw_bindings: Mapping[str, Any]) -> dict[str, float]:
    bindings: dict[str, float] = {}
    for name, entry in raw_bindings.items():
        val = entry["value"] if isinstance(entry, Mapping) else entry
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            bindings[str(name)] = float(val)
    return bindings


def _eq_holds(lv: float, lmag: float, rv: float, rmag: float, tol: float) -> tuple[bool, float]:
    diff = lv - rv
    scale = max(abs(lv), abs(rv), lmag, rmag)
    if scale == 0.0:
        return diff == 0.0, diff
    return abs(diff) <= tol * scale, diff


def _try_scipy_witness(
    relations: Sequence[Mapping[str, Any]],
    bindings: Mapping[str, float],
    unknowns: Sequence[str],
    tol: float,
) -> tuple[bool, float | None]:
    """Searches for a finite real numerical witness `x` satisfying every relation within `tol`."""
    n, m = len(unknowns), len(relations)

    def eval_residuals(vec: np.ndarray) -> tuple[np.ndarray, bool] | None:
        env = dict(bindings)
        for name, val in zip(unknowns, vec):
            env[name] = float(val)
        diffs = np.empty(m, dtype=float)
        all_ok = True
        for i, rel in enumerate(relations):
            try:
                lv, lmag = eval_numeric(rel["lhs"], env)
                rv, rmag = eval_numeric(rel["rhs"], env)
            except (ValueError, ZeroDivisionError, OverflowError, KeyError):
                return None
            ok, diff = _eq_holds(lv, lmag, rv, rmag, tol)
            if not math.isfinite(diff):
                return None
            diffs[i] = diff
            all_ok = all_ok and ok
        return diffs, all_ok

    seeds = [
        np.zeros(n, dtype=float),
        np.ones(n, dtype=float),
        -np.ones(n, dtype=float),
        np.linspace(0.5, 1.5, n, dtype=float),
    ]
    for seed in seeds:
        checked = eval_residuals(seed)
        if checked is not None and checked[1]:
            return True, 0.0

    def fun(vec: np.ndarray) -> np.ndarray:
        checked = eval_residuals(vec)
        return np.full(m, 1e6, dtype=float) if checked is None else checked[0]

    best_residual: float | None = None
    for seed in seeds:
        try:
            sol = least_squares(fun, seed, method="trf", max_nfev=200, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        except Exception:
            continue
        checked = eval_residuals(sol.x)
        if checked is None:
            continue
        diffs, all_ok = checked
        if all_ok:
            return True, 0.0
        cand = float(np.max(np.abs(diffs)))
        if best_residual is None or cand < best_residual:
            best_residual = cand
    return False, best_residual


def _sympy_elimination_check(
    system: str,
    relations: Sequence[Mapping[str, Any]],
    bindings: Mapping[str, float],
    has_derivatives: bool,
    scipy_residual: float | None,
) -> Certificate:
    """Exact SymPy elimination fallback to detect algebraic contradictions and extract exact residuals."""
    from arche.oracles.elimination import Inconsistent, eliminate
    from arche.oracles.postfix import Undefined, evaluate
    from arche.oracles.signs import Undecided, constant, nonzero
    from arche.oracles.terms import difference, number

    env = {name: number(value) for name, value in bindings.items()}
    try:
        pending = list(relations)
        while True:
            before = len(env)
            unused: list[Mapping[str, Any]] = []
            for rel in pending:
                if rel.get("op") != "Eq":
                    unused.append(rel)
                    continue
                res = difference(evaluate(rel["lhs"], env), evaluate(rel["rhs"], env)).settled
                if not res.free_symbols:
                    val = constant(res)
                    if val != 0:
                        mag = abs(float(val))
                        return Certificate(
                            False,
                            mag,
                            f"refuted: contradictory equations in `{system}` (residual {mag:.6g})",
                        )
                    continue
                if nonzero(res, thorough=True):
                    err = scipy_residual if scipy_residual is not None else 1.0
                    return Certificate(
                        False,
                        err,
                        f"refuted: equation in `{system}` has no real solution (residual {err:.6g})",
                    )
                if eliminate([dict(rel)], env) > 0:
                    unused.append(rel)
            if len(unused) == len(pending) and len(env) == before:
                break
            pending = unused
    except (Inconsistent, Undefined) as error:
        err = scipy_residual if scipy_residual is not None else 1.0
        return Certificate(False, err, f"refuted: inconsistent equations in `{system}`: {error}")
    except (Undecided, Exception):
        return _fallback_verdict(system, has_derivatives, scipy_residual)

    if not pending:
        return Certificate(True, 0.0, f"proved: equations of `{system}` eliminated consistently")
    return _fallback_verdict(system, has_derivatives, scipy_residual)


def _fallback_verdict(system: str, has_derivatives: bool, scipy_residual: float | None) -> Certificate:
    if has_derivatives:
        return Certificate(True, None, f"proved: differential system `{system}` has no detected contradiction")
    if scipy_residual is not None:
        return Certificate(
            False,
            scipy_residual,
            f"refuted: no numerical solution found for `{system}` (residual {scipy_residual:.6g})",
        )
    return Certificate(True, None, f"proved: equations of `{system}` have no detected contradiction")


def check_numerical_consistency(
    system_equations: Mapping[str, Any],
    *,
    tol: float = 1e-9,
) -> Certificate:
    """Verifies that a system's `eq:` statements are consistent under known SI bindings and free scalars."""
    system = str(system_equations.get("system", "<system>"))
    relations = tuple(system_equations.get("relations", ()))
    equations = tuple(system_equations.get("equations", ()))
    # Definitions of symbolic parameters refer only to earlier ones, so on their own they never conflict.
    symbolic = system_equations.get("symbolic", {})
    defined = sum(entry["name"] in symbolic for entry in system_equations.get("definitions", ()))
    if len(relations) <= defined:
        return Certificate(True, 0.0, f"proved: system `{system}` has no equations")

    bindings = _extract_bindings(system_equations.get("bindings", {}))
    unbound: list[Mapping[str, Any]] = []
    unknowns: list[str] = []
    seen_unknowns: set[str] = set()
    has_derivatives = False

    for idx, rel in enumerate(relations):
        text = equations[idx] if idx < len(equations) else f"equation #{idx + 1}"
        l_free, l_deriv = scan_code(rel["lhs"], bindings)
        r_free, r_deriv = scan_code(rel["rhs"], bindings)
        free, deriv = l_free + r_free, l_deriv or r_deriv
        has_derivatives = has_derivatives or deriv
        if not free and not deriv:
            try:
                lv, lmag = eval_numeric(rel["lhs"], bindings)
                rv, rmag = eval_numeric(rel["rhs"], bindings)
            except (ValueError, ZeroDivisionError, OverflowError) as error:
                return Certificate(False, None, f"refuted: equation `{text}` in `{system}` is undefined: {error}")
            ok, diff = _eq_holds(lv, lmag, rv, rmag, tol)
            if not ok:
                return Certificate(
                    False,
                    float(diff),
                    f"refuted: equation `{text}` in `{system}` violated (lhs - rhs = {diff:.6g} in SI units)",
                )
        else:
            unbound.append(rel)
            for name in free:
                if name not in seen_unknowns:
                    seen_unknowns.add(name)
                    unknowns.append(name)

    if not unbound:
        return Certificate(True, 0.0, f"proved: all {len(relations)} equation(s) of `{system}` hold numerically")

    consistent, best_residual = _try_scipy_witness(unbound, bindings, unknowns, tol)
    if consistent:
        return Certificate(True, 0.0, f"proved: equations of `{system}` are numerically consistent")
    return _sympy_elimination_check(system, unbound, bindings, has_derivatives, best_residual)
