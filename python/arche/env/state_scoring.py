"""Quantitative next-state prediction error and physical consequence scoring for continuous Arche states.
Inputs: `CompiledSystem`, state/prediction/control dicts, `StepResult`; outputs: scalar errors, margin dicts, consequence `tuple`s."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from arche.sim.eval_ops import NUMPY, Missing, judge
from arche.sim.ir import CompiledSystem
from arche.sim.runtime import Binding, bind, missing_names
from arche.sim.simulator import StepResult

__all__ = [
    "combined_physics_error",
    "judge_snapshot",
    "prediction_error",
    "prediction_physics_error",
    "system_env_id",
    "truth_physics_error",
]

_RESIDUAL_TOL = 1e-9
_NON_FINITE_PENALTY = 5.0
_PenaltyKey = tuple[str, str]


def _as_np(value: Any) -> Any:
    return np.asarray(value, dtype=float)[()]


def prediction_error(
    predicted: Mapping[str, Any],
    truth: Mapping[str, float],
    start_state: Mapping[str, float],
    reference: Mapping[str, float],
) -> float:
    """Normalized RMS prediction error between `predicted` and simulator `truth`."""
    if not truth:
        return 0.0
    sq_errors: list[float] = []
    for name, target in truth.items():
        if name not in predicted:
            sq_errors.append(_NON_FINITE_PENALTY**2)
            continue
        pred_val = float(predicted[name])
        if not (math.isfinite(pred_val) and math.isfinite(target)):
            sq_errors.append(_NON_FINITE_PENALTY**2)
            continue
        scale = max(abs(target), abs(start_state.get(name, 0.0)), abs(reference.get(name, 0.0)), 1e-12)
        sq_errors.append(((pred_val - target) / scale) ** 2)
    return math.sqrt(sum(sq_errors) / len(sq_errors))


def _prediction_snapshot_args(
    system: CompiledSystem,
    start_state: Mapping[str, float],
    predicted: Mapping[str, Any],
    controls: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, float]] | str:
    for name, raw in predicted.items():
        if not math.isfinite(float(raw)):
            return f"non_finite_prediction: `{name}` is non-finite ({raw})"
    reached = {n: float(v) for n, v in predicted.items() if n in system.dynamic}
    claimed = {
        n: float(v)
        for n, v in predicted.items()
        if n not in system.dynamic and n not in controls and n in system.names
    }
    return {**start_state, **reached}, {**controls, **claimed}


def prediction_physics_error(
    system: CompiledSystem,
    start_state: Mapping[str, float],
    predicted: Mapping[str, Any],
    controls: Mapping[str, float],
) -> tuple[float, tuple[str, ...]]:
    """Judges a predicted next state directly against regimes, assumptions, equations, and balances."""
    prepared = _prediction_snapshot_args(system, start_state, predicted, controls)
    if isinstance(prepared, str):
        return _NON_FINITE_PENALTY, (prepared,)
    state_arg, control_arg = prepared
    _, _, penalty, consequences = judge_snapshot(
        system, state_arg, control_arg, pinned=frozenset(controls)
    )
    return penalty, consequences


def _truth_item_penalties(truth: StepResult) -> dict[_PenaltyKey, float]:
    items: dict[_PenaltyKey, float] = {}
    if not truth.valid and any(c.startswith("non_finite") for c in truth.consequences):
        items[("non_finite", "")] = _NON_FINITE_PENALTY
    for text, mag in truth.violations.items():
        if math.isfinite(mag) and mag > 0.0:
            weight = 1.0 if text in truth.regime_margins else 0.35
            items[("constraint", text)] = weight * math.log1p(mag)
    for text, res in truth.equation_residuals.items():
        if math.isfinite(res) and abs(res) > _RESIDUAL_TOL:
            items[("equation", text)] = 0.5 * math.log1p(abs(res))
    for text, res in truth.conservation_residuals.items():
        if math.isfinite(res) and abs(res) > _RESIDUAL_TOL:
            items[("balance", text)] = 0.5 * math.log1p(abs(res))
    return items


def truth_physics_error(truth: StepResult) -> float:
    """Aggregates physical breakdown penalties reported on the reference simulator's `StepResult`."""
    return sum(_truth_item_penalties(truth).values())


def combined_physics_error(
    system: CompiledSystem,
    start_state: Mapping[str, float],
    predicted: Mapping[str, Any],
    controls: Mapping[str, float],
    truth: StepResult,
) -> tuple[float, float, float, tuple[str, ...]]:
    """Merges truth and prediction physical penalties without double-counting shared control/input violations.

    Returns `(total_physics_error, prediction_only_error, environment_truth_error, consequences)`."""
    truth_items = _truth_item_penalties(truth)
    truth_err = sum(truth_items.values())

    prepared = _prediction_snapshot_args(system, start_state, predicted, controls)
    if isinstance(prepared, str):
        conseq = tuple(dict.fromkeys((*truth.consequences, prepared)))
        return truth_err + _NON_FINITE_PENALTY, _NON_FINITE_PENALTY, truth_err, conseq

    state_arg, control_arg = prepared
    _, _, pred_items, pred_conseq = _snapshot_details(
        system, state_arg, control_arg, pinned=frozenset(controls)
    )
    all_keys = truth_items.keys() | pred_items.keys()
    total_err = sum(max(truth_items.get(k, 0.0), pred_items.get(k, 0.0)) for k in all_keys)
    pred_only_err = sum(max(0.0, pred_items[k] - truth_items.get(k, 0.0)) for k in pred_items)
    extra_conseq = [
        pred_conseq[k] for k in pred_items if pred_items[k] > truth_items.get(k, 0.0) and k in pred_conseq
    ]
    consequences = tuple(dict.fromkeys((*truth.consequences, *extra_conseq)))
    return total_err, pred_only_err, truth_err, consequences


def _snapshot_details(
    system: CompiledSystem,
    state: Mapping[str, float],
    controls: Mapping[str, float],
    *,
    pinned: frozenset[str] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[_PenaltyKey, float], dict[_PenaltyKey, str]]:
    with np.errstate(all="ignore"):
        binding = bind(system, state, controls, NUMPY, _as_np, strict=False)
        if pinned is not None:
            binding = Binding(**{**vars(binding), "pinned": pinned})
        env = binding.complete(binding.initial)
        regimes: dict[str, float] = {}
        assumptions: dict[str, float] = {}
        penalties: dict[_PenaltyKey, float] = {}
        consequences: dict[_PenaltyKey, str] = {}

        for eq, diff in binding.equations(env):
            if isinstance(diff, Missing):
                continue
            if not np.all(np.abs(diff.value) <= _RESIDUAL_TOL * diff.size):
                rel = float(np.max(np.abs(diff.value) / np.maximum(diff.size, 1e-12)))
                key = ("equation", eq.text)
                penalties[key] = 0.5 * math.log1p(rel) if math.isfinite(rel) else _NON_FINITE_PENALTY
                consequences[key] = f"equation_violated: `{eq.text}` has relative residual {rel:.3g}"

        for constraint, left, right in binding.constraints(env):
            target = regimes if constraint.hard else assumptions
            if missing_names(left, right):
                target[constraint.text] = math.nan
                continue
            margin, holds = judge(constraint.op, left, right)
            target[constraint.text] = float(np.min(margin))
            if not np.all(holds):
                norm = np.abs(margin) / np.maximum(np.abs(right.value), 1e-12)
                viol = float(np.max(np.where(holds, 0.0, norm)))
                weight = 1.0 if constraint.hard else 0.35
                key = ("constraint", constraint.text)
                penalties[key] = weight * math.log1p(viol) if math.isfinite(viol) else _NON_FINITE_PENALTY
                kind = "regime" if constraint.hard else "assumption"
                consequences[key] = f"{kind}_violated: `{constraint.text}` fails (normalized {viol:.3g})"

        for balance, flows in binding.balances(env):
            if isinstance(flows, Missing):
                continue
            total_flow = float(np.max(np.abs(sum(flows))))
            scale = max(float(np.max(sum(np.abs(f) for f in flows))), 1e-12)
            if total_flow > _RESIDUAL_TOL * scale:
                key = ("balance", balance.text)
                penalties[key] = 0.5 * math.log1p(total_flow / scale)
                consequences[key] = f"conservation_violated: `{balance.text}` is off by {total_flow:.6g}"

    return regimes, assumptions, penalties, consequences


def judge_snapshot(
    system: CompiledSystem,
    state: Mapping[str, float],
    controls: Mapping[str, float],
    *,
    pinned: frozenset[str] | None = None,
) -> tuple[dict[str, float], dict[str, float], float, tuple[str, ...]]:
    """Evaluates margins, residuals, and physical penalty at a single state snapshot."""
    regimes, assumptions, penalties, consequences = _snapshot_details(system, state, controls, pinned=pinned)
    return regimes, assumptions, sum(penalties.values()), tuple(consequences.values())


def system_env_id(system: CompiledSystem) -> str:
    """Deterministic digest ID distinguishing compiled systems even when they share the same `name`."""
    payload = {
        "name": system.name,
        "states": list(system.states),
        "equations": [(eq.text, eq.defines) for eq in system.equations],
        "constraints": [(c.text, c.hard, c.op) for c in system.constraints],
        "conservation": [(b.text, b.inflows, b.outflows, b.implied) for b in system.conservation],
        "bindings": [(k, repr(v)) for k, v in sorted(system.bindings.items())],
        "names": sorted(system.names),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"{system.name}:{digest}"
