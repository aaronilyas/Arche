"""Differentiable simulation and physics losses of compiled systems on PyTorch.
Inputs: state and control `dict[str, Tensor | float]`s in SI units, broadcast over batches; outputs: `DifferentiableStep`, scalar loss `Tensor`s."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from arche.certification import SearchPaths
from arche.sim.eval_ops import NUMPY, Missing, evaluate, signed_margin, torch_ops
from arche.sim.ir import CompiledSystem, SimulationError, compile_system
from arche.sim.runtime import Binding, State, advance, bind, missing_names
from arche.sim.spatial import SpatialMode, SpatialOperator

# Loss of an undefined term, e.g. `ln(c)` at c < 0. It has no gradient, so that those of the others stay usable.
UNDEFINED_LOSS = 1e3
# Repulsive half-width (in units of constraint scale) for strict inequality `!=` barriers.
_NE_BAND = 0.1


@dataclass(frozen=True)
class DifferentiableStep:
    """A step's outcome; penalties and losses are dimensionless scalars, zero if the physics holds."""

    next_state: dict[str, Tensor]
    derived: dict[str, Tensor]
    # Squared residuals of the equations that are not used to compute something.
    equation_loss: Tensor
    regime_penalty: Tensor
    assumption_penalty: Tensor
    conservation_penalty: Tensor
    total_physics_loss: Tensor
    # Equations, constraints, and balances that lack a value and hence contribute nothing.
    undetermined: tuple[str, ...] = ()


class DifferentiableSystem(torch.nn.Module):
    """Advances a compiled system in time like `SystemSimulator`, with gradients.

    Residuals and margins are normalized by detached per-call scales from the active `(state, controls, dt)`
    (falling back to `reference`/parameter scales when zero or non-finite). A violation v costs v + v^2/2 with
    barrier "hinge", or softplus(sharpness * v) / sharpness with "softplus"."""

    def __init__(
        self,
        system: CompiledSystem,
        *,
        reference: Mapping[str, float] | None = None,
        barrier: Literal["hinge", "softplus"] = "hinge",
        sharpness: float = 10.0,
    ) -> None:
        super().__init__()
        if barrier not in ("hinge", "softplus"):
            raise ValueError(f"barrier must be 'hinge' or 'softplus', found {barrier!r}")
        self.system = system
        self.barrier = barrier
        self.sharpness = sharpness
        self._ops = torch_ops()
        self._scales = _reference_scales(system, reference or {})

    @classmethod
    def from_source(
        cls,
        source: str,
        system: str | None = None,
        *,
        states: Sequence[str] = (),
        spatial_mode: SpatialMode = "modal",
        operators: Mapping[str, SpatialOperator] | None = None,
        search_paths: SearchPaths = None,
        **options: Any,
    ) -> DifferentiableSystem:
        """Compiles `source`, see `compile_system`; `options` are those of the constructor."""
        compiled = compile_system(
            source, system, states=states, spatial_mode=spatial_mode, operators=operators, search_paths=search_paths
        )
        return cls(compiled, **options)

    def forward(
        self,
        state: Mapping[str, Any],
        controls: Mapping[str, Any] | None = None,
        dt: float | Tensor = 1.0,
        method: str = "rk4",
    ) -> DifferentiableStep:
        """Advances `state` by `dt` seconds with "rk4" or "euler" and judges the state it reaches."""
        controls = controls or {}
        binding = self._bind(state, controls)
        reached = advance(binding.rates, binding.initial, dt, method)
        scales = _call_scales(self.system, self._scales, state, controls, reached)
        return self._judge(binding, reached, scales)

    def physics_loss(
        self,
        state: Mapping[str, Any],
        next_state_pred: Mapping[str, Any],
        controls: Mapping[str, Any] | None = None,
        dt: float | Tensor = 1.0,
        method: str = "rk4",
    ) -> Tensor:
        """How far a predicted next state is from the simulated one, plus the physics loss at the prediction.
        Predicted quantities without a rate, e.g. a flux, are held against the equations."""
        controls = controls or {}
        binding = self._bind(state, controls)
        absent = binding.initial.keys() - next_state_pred.keys()
        if absent:
            raise SimulationError(f"the prediction lacks the states {', '.join(sorted(absent))}")
        simulated = binding.complete(advance(binding.rates, binding.initial, dt, method))
        scales = _call_scales(self.system, self._scales, state, controls, simulated)
        loss = self._ops.constant(0.0)
        for name in binding.reported:
            if name in next_state_pred:
                error = (_tensor(next_state_pred[name]) - simulated[name]) / scales.get(name, 1.0)
                loss = loss + _reduce_sq(error)

        reached = {n: v for n, v in next_state_pred.items() if n in binding.initial}
        claimed = {n: v for n, v in next_state_pred.items() if n not in binding.initial and n not in controls}
        judged = self._bind({**state, **reached}, {**controls, **claimed}, overridden=controls)
        return loss + self._judge(judged, judged.initial, scales).total_physics_loss

    def _bind(
        self, state: Mapping[str, Any], controls: Mapping[str, Any], overridden: Mapping[str, Any] | None = None
    ) -> Binding:
        binding = bind(self.system, state, controls, self._ops, _tensor)
        if overridden is None:
            return binding
        # Unlike a control, a prediction does not excuse a parameter from its definition.
        return Binding(**{**vars(binding), "pinned": frozenset(overridden)})

    def _judge(self, binding: Binding, reached: State, scales: Mapping[str, float | Tensor]) -> DifferentiableStep:
        env = binding.complete(reached)
        zero = self._ops.constant(0.0)
        undetermined: list[str] = []
        equation_loss, conservation = zero, zero
        penalties = {True: zero, False: zero}
        for equation, difference in binding.equations(env):
            if isinstance(difference, Missing):
                undetermined.append(equation.text)
            else:
                scaled = difference.value / scales.get(equation.text, 1.0)
                equation_loss = equation_loss + _reduce_sq(scaled)
        for constraint, left, right in binding.constraints(env):
            if missing_names(left, right):
                undetermined.append(constraint.text)
                continue
            scale = scales.get(constraint.text, 1.0)
            violation = (
                _ne_violation(left.value, right.value, scale)
                if constraint.op == "Ne"
                else -signed_margin(constraint.op, left.value, right.value) / scale
            )
            penalties[constraint.hard] = penalties[constraint.hard] + self._reduce_penalty(violation)
        for balance, flows in binding.balances(env):
            if isinstance(flows, Missing):
                undetermined.append(balance.text)
            else:
                conservation = conservation + _conservation_loss(flows)
        return DifferentiableStep(
            next_state={name: env[name] for name in binding.reported},
            derived={step.name: env[step.name] for step in binding.schedule.steps},
            equation_loss=equation_loss,
            regime_penalty=penalties[True],
            assumption_penalty=penalties[False],
            conservation_penalty=conservation,
            total_physics_loss=equation_loss + penalties[True] + penalties[False] + conservation,
            undetermined=tuple(undetermined),
        )

    def _reduce_penalty(self, violation: Tensor) -> Tensor:
        with torch.no_grad():
            ok = torch.isfinite(violation)
            if self.barrier == "hinge":
                ex = torch.relu(torch.where(ok, violation, 0.0))
                ok = ok & torch.isfinite(ex + ex * ex / 2)
        safe = torch.where(ok, violation, 0.0)
        if self.barrier == "softplus":
            pen = torch.nn.functional.softplus(safe, beta=self.sharpness)
        else:
            excess = torch.relu(safe)
            pen = excess + excess**2 / 2
        return torch.where(ok & torch.isfinite(pen), pen, UNDEFINED_LOSS).mean()


def _ne_violation(left: Tensor, right: Tensor, scale: float | Tensor) -> Tensor:
    """Repulsive violation for `left != right`, positive inside `_NE_BAND * scale` with non-zero subgradient at 0."""
    diff = left - right
    with torch.no_grad():
        ok = torch.isfinite(diff)
        direction = torch.where(torch.where(ok, diff, 0.0) < 0, -1.0, 1.0)
    dist = torch.where(ok, diff, 0.0) * direction
    return torch.where(ok, 1.0 - dist / (_NE_BAND * scale), torch.nan)


def _conservation_loss(flows: Sequence[Tensor]) -> Tensor:
    """Convex squared flow imbalance normalized by detached flow energy so gradients always balance flows."""
    total = sum(flows)
    with torch.no_grad():
        finite = torch.isfinite(total)
        max_abs = torch.zeros_like(total)
        for flow in flows:
            finite = finite & torch.isfinite(flow)
            max_abs = torch.maximum(max_abs, torch.where(torch.isfinite(flow), flow.detach().abs(), 0.0))
        norm = torch.where(max_abs > 0, max_abs, torch.ones_like(max_abs))
        rel_sq = sum((torch.where(torch.isfinite(flow), flow.detach(), 0.0) / norm) ** 2 for flow in flows)
        scale = torch.where(max_abs > 0, max_abs * torch.sqrt(rel_sq), torch.ones_like(max_abs))
        finite = finite & torch.isfinite(scale) & (scale > 0)
    safe_total = torch.where(finite, total, 0.0)
    scaled = safe_total / torch.where(finite, scale, 1.0)
    return _reduce_sq(torch.where(finite, scaled, torch.nan))


def _measure_scales(
    system: CompiledSystem,
    state: Mapping[str, Any],
    controls: Mapping[str, Any],
    reached: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], set[str]]:
    """Evaluates raw NumPy magnitudes of states, equations, and constraints, plus constant-bound keys."""
    raw: dict[str, Any] = {}
    constant_keys: set[str] = set()
    with np.errstate(all="ignore"):
        binding = bind(system, state, controls, NUMPY, lambda v: np.asarray(v, dtype=float)[()], strict=False)
        known = binding.complete(binding.initial)
        raw.update((name, np.abs(val)) for name, val in known.items())
        if reached:
            for name, val in reached.items():
                mag = np.abs(val)
                raw[name] = np.maximum(raw[name], mag) if name in raw else mag
            eval_env = binding.complete({**binding.initial, **{k: v for k, v in reached.items() if k in binding.initial}})
        else:
            eval_env = known
        for equation, difference in binding.equations(eval_env):
            if not isinstance(difference, Missing):
                raw[equation.text] = difference.size
        for constraint, left, right in binding.constraints(eval_env):
            for code in (constraint.rhs, constraint.lhs):
                bound = evaluate(code, {}, NUMPY, system.closure)
                if not isinstance(bound, Missing) and np.all(bound.value != 0):
                    raw[constraint.text] = np.abs(bound.value)
                    constant_keys.add(constraint.text)
                    break
            else:
                if not missing_names(left, right):
                    raw[constraint.text] = np.maximum(left.size, right.size)
    return raw, constant_keys


def _call_scales(
    system: CompiledSystem,
    fallback: Mapping[str, float],
    state: Mapping[str, Any],
    controls: Mapping[str, Any],
    reached: Mapping[str, Any] | None = None,
) -> dict[str, float | Tensor]:
    """Detached per-call magnitudes from `(state, controls, reached)`, falling back to `fallback` if zero/non-finite."""
    inputs = (*state.values(), *controls.values())
    quantize = any(isinstance(v, Tensor) and v.requires_grad for v in inputs)
    device = next((v.device for v in inputs if isinstance(v, Tensor)), None)
    to_np = lambda m: {k: (v.detach().cpu().numpy() if isinstance(v, Tensor) else v) for k, v in m.items()}
    raw, constant_keys = _measure_scales(system, to_np(state), to_np(controls), to_np(reached) if reached else None)
    scales: dict[str, float | Tensor] = dict(fallback)
    for name, val in raw.items():
        base = fallback.get(name, 1.0)
        arr = np.abs(np.asarray(val, dtype=np.float64))
        ok = np.isfinite(arr) & (arr > 0)
        resolved = (
            np.where(ok, np.exp2(np.floor(np.log2(np.where(ok, arr, 1.0)) + 0.5)), base)
            if quantize and name not in constant_keys
            else np.where(ok, arr, base)
        )
        scales[name] = float(resolved) if resolved.ndim == 0 else torch.as_tensor(resolved, dtype=torch.float64, device=device)
    return scales


def _reference_scales(system: CompiledSystem, reference: Mapping[str, float]) -> dict[str, float]:
    """Typical magnitudes of states, equations, and constraints, where the known values determine them."""
    raw, _ = _measure_scales(system, reference, {})
    return {name: abs(float(s)) for name, s in raw.items() if np.ndim(s) == 0 and np.isfinite(s) and s != 0}


def _tensor(value: Any) -> Tensor:
    return value if isinstance(value, Tensor) else torch.as_tensor(value, dtype=torch.float64)


def _reduce_sq(x: Tensor) -> Tensor:
    with torch.no_grad():
        ok = torch.isfinite(x)
        sx = torch.where(ok, x, 0.0)
        ok = ok & torch.isfinite(sx * sx) & torch.isfinite(2.0 * sx)
    safe = torch.where(ok, x, 0.0)
    return torch.where(ok, safe * safe, UNDEFINED_LOSS).mean()
