"""Differentiable simulation and physics losses of compiled systems on PyTorch.
Inputs: state and control `dict[str, Tensor | float]`s in SI units, broadcast over batches; outputs: `DifferentiableStep`, scalar loss `Tensor`s."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from arche.sim.eval_ops import NUMPY, Missing, evaluate, signed_margin, torch_ops
from arche.sim.ir import CompiledSystem, SimulationError, compile_system
from arche.sim.runtime import Binding, State, advance, bind, missing_names
from arche.sim.spatial import SpatialMode, SpatialOperator

# Loss of an undefined term, e.g. `ln(c)` at c < 0. It has no gradient, so that those of the others stay usable.
UNDEFINED_LOSS = 1e3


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

    Residuals and margins are divided by fixed scales, taken from the system's parameters and overridden by
    `reference`, which should have a typical value of every state without one. Something whose scale cannot be
    determined enters the loss in SI units. A violation v costs v + v^2/2 with the barrier "hinge", so that
    gradient descent crosses the bound rather than creeping up to it, or softplus(sharpness * v) / sharpness
    with "softplus", which is smooth and also repels from the inside."""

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
        **options: Any,
    ) -> DifferentiableSystem:
        """Compiles `source`, see `compile_system`; `options` are those of the constructor."""
        compiled = compile_system(source, system, states=states, spatial_mode=spatial_mode, operators=operators)
        return cls(compiled, **options)

    def forward(
        self,
        state: Mapping[str, Any],
        controls: Mapping[str, Any] | None = None,
        dt: float | Tensor = 1.0,
        method: str = "rk4",
    ) -> DifferentiableStep:
        """Advances `state` by `dt` seconds with "rk4" or "euler" and judges the state it reaches."""
        binding = self._bind(state, controls or {})
        return self._judge(binding, advance(binding.rates, binding.initial, dt, method))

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
        loss = self._ops.constant(0.0)
        for name in binding.reported:
            if name in next_state_pred:
                error = (_tensor(next_state_pred[name]) - simulated[name]) / self._scales.get(name, 1.0)
                loss = loss + _reduce(error**2)

        reached = {n: v for n, v in next_state_pred.items() if n in binding.initial}
        claimed = {n: v for n, v in next_state_pred.items() if n not in binding.initial and n not in controls}
        judged = self._bind({**state, **reached}, {**controls, **claimed}, overridden=controls)
        return loss + self._judge(judged, judged.initial).total_physics_loss

    def _bind(
        self, state: Mapping[str, Any], controls: Mapping[str, Any], overridden: Mapping[str, Any] | None = None
    ) -> Binding:
        binding = bind(self.system, state, controls, self._ops, _tensor)
        if overridden is None:
            return binding
        # Unlike a control, a prediction does not excuse a parameter from its definition.
        return Binding(**{**vars(binding), "pinned": frozenset(overridden)})

    def _judge(self, binding: Binding, reached: State) -> DifferentiableStep:
        env = binding.complete(reached)
        zero = self._ops.constant(0.0)
        undetermined: list[str] = []
        equation_loss, conservation = zero, zero
        penalties = {True: zero, False: zero}
        for equation, difference in binding.equations(env):
            if isinstance(difference, Missing):
                undetermined.append(equation.text)
            else:
                scaled = difference.value / self._scales.get(equation.text, 1.0)
                equation_loss = equation_loss + _reduce(scaled**2)
        for constraint, left, right in binding.constraints(env):
            if missing_names(left, right):
                undetermined.append(constraint.text)
                continue
            margin = signed_margin(constraint.op, left.value, right.value)
            penalty = self._penalty(-margin / self._scales.get(constraint.text, 1.0))
            penalties[constraint.hard] = penalties[constraint.hard] + _reduce(penalty)
        for balance, flows in binding.balances(env):
            if isinstance(flows, Missing):
                undetermined.append(balance.text)
            else:
                # Relative to the flows themselves, as they have no nominal values.
                size = sum(flow**2 for flow in flows)
                nonzero = torch.where(size == 0, torch.ones_like(size), size)
                conservation = conservation + _reduce(sum(flows) ** 2 / nonzero)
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

    def _penalty(self, violation: Tensor) -> Tensor:
        if self.barrier == "softplus":
            return torch.nn.functional.softplus(violation, beta=self.sharpness)
        excess = torch.relu(violation)
        return excess + excess**2 / 2


def _reference_scales(system: CompiledSystem, reference: Mapping[str, float]) -> dict[str, float]:
    """Typical magnitudes of states, equations, and constraints, where the known values determine them."""
    scales: dict[str, Any] = {}
    with np.errstate(all="ignore"):
        binding = bind(system, reference, {}, NUMPY, np.float64, strict=False)
        known = binding.complete(binding.initial)
        scales.update(known)
        for equation, difference in binding.equations(known):
            if not isinstance(difference, Missing):
                scales[equation.text] = difference.size
        for constraint, left, right in binding.constraints(known):
            # A constant bound is a better scale than the actual value, which may be far away from it.
            for code in (constraint.rhs, constraint.lhs):
                bound = evaluate(code, {}, NUMPY, system.closure)
                if not isinstance(bound, Missing) and bound.value != 0:
                    scales[constraint.text] = bound.value
                    break
            else:
                if not missing_names(left, right):
                    scales[constraint.text] = np.maximum(left.size, right.size)
    return {name: abs(float(s)) for name, s in scales.items() if np.isfinite(s) and s != 0}


def _tensor(value: Any) -> Tensor:
    return value if isinstance(value, Tensor) else torch.as_tensor(value, dtype=torch.float64)


def _reduce(loss: Tensor) -> Tensor:
    return torch.where(torch.isfinite(loss), loss, UNDEFINED_LOSS).mean()
