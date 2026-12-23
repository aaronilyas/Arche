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


def _partition_relations(
    system_equations: Mapping[str, Any], tol: float
) -> tuple[
    Certificate | None,
    dict[str, float],
    list[Mapping[str, Any]],
    list[str],
    list[Mapping[str, Any]],
    list[str],
]:
    system = str(system_equations.get("system", "<system>"))
    relations = tuple(system_equations.get("relations", ()))
    equations = tuple(system_equations.get("equations", ()))
    # Definitions of symbolic parameters refer only to earlier ones, so on their own they never conflict.
    symbolic = system_equations.get("symbolic", {})
    defined = sum(entry["name"] in symbolic for entry in system_equations.get("definitions", ()))
    if len(relations) <= defined:
        return Certificate(True, 0.0, f"proved: system `{system}` has no equations"), {}, [], [], [], []

    bindings = _extract_bindings(system_equations.get("bindings", {}))
    alg_rels: list[Mapping[str, Any]] = []
    alg_unknowns: list[str] = []
    seen_alg: set[str] = set()
    diff_rels: list[Mapping[str, Any]] = []
    diff_unknowns: list[str] = []
    seen_diff: set[str] = set()

    for idx, rel in enumerate(relations):
        text = equations[idx] if idx < len(equations) else f"equation #{idx + 1}"
        l_free, l_deriv = scan_code(rel["lhs"], bindings)
        r_free, r_deriv = scan_code(rel["rhs"], bindings)
        free, deriv = l_free + r_free, l_deriv or r_deriv
        if not free and not deriv:
            try:
                lv, lmag = eval_numeric(rel["lhs"], bindings)
                rv, rmag = eval_numeric(rel["rhs"], bindings)
            except (ValueError, ZeroDivisionError, OverflowError) as error:
                cert = Certificate(False, None, f"refuted: equation `{text}` in `{system}` is undefined: {error}")
                return cert, bindings, [], [], [], []
            ok, diff = _eq_holds(lv, lmag, rv, rmag, tol)
            if not ok:
                cert = Certificate(
                    False,
                    float(diff),
                    f"refuted: equation `{text}` in `{system}` violated (lhs - rhs = {diff:.6g} in SI units)",
                )
                return cert, bindings, [], [], [], []
        elif deriv:
            diff_rels.append(rel)
            for name in free:
                if name not in seen_diff:
                    seen_diff.add(name)
                    diff_unknowns.append(name)
        else:
            alg_rels.append(rel)
            for name in free:
                if name not in seen_alg:
                    seen_alg.add(name)
                    alg_unknowns.append(name)

    if not alg_rels and not diff_rels:
        cert = Certificate(True, 0.0, f"proved: all {len(relations)} equation(s) of `{system}` hold numerically")
        return cert, bindings, [], [], [], []
    return None, bindings, alg_rels, alg_unknowns, diff_rels, diff_unknowns


def fast_check_consistency(system_equations: Mapping[str, Any], *, tol: float = 1e-9) -> Certificate | None:
    """Decides trivial or purely concrete systems in-process; returns `None` when solver isolation is needed."""
    cert, *_ = _partition_relations(system_equations, tol)
    return cert


def _check_subset(
    system: str,
    relations: Sequence[Mapping[str, Any]],
    bindings: Mapping[str, float],
    unknowns: Sequence[str],
    *,
    has_derivatives: bool,
    tol: float,
) -> Certificate:
    consistent, best_residual = _try_scipy_witness(relations, bindings, unknowns, tol)
    if consistent:
        return Certificate(True, 0.0, f"proved: equations of `{system}` are numerically consistent")
    from arche.oracles.symbolic_consistency import sympy_elimination_check

    return sympy_elimination_check(system, relations, bindings, has_derivatives, best_residual)


def check_numerical_consistency(
    system_equations: Mapping[str, Any],
    *,
    tol: float = 1e-9,
) -> Certificate:
    """Verifies that a system's `eq:` statements are consistent under known SI bindings and free scalars."""
    system = str(system_equations.get("system", "<system>"))
    cert, bindings, alg_rels, alg_unknowns, diff_rels, diff_unknowns = _partition_relations(system_equations, tol)
    if cert is not None:
        return cert
    if alg_rels:
        alg_cert = _check_subset(system, alg_rels, bindings, alg_unknowns, has_derivatives=False, tol=tol)
        if not alg_cert.passed or not diff_rels:
            return alg_cert
    all_rels = [*alg_rels, *diff_rels]
    all_unknowns = list(dict.fromkeys((*alg_unknowns, *diff_unknowns)))
    return _check_subset(system, all_rels, bindings, all_unknowns, has_derivatives=True, tol=tol)
