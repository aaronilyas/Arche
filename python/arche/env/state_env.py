"""Stateful continuous physical next-state prediction and control environment over Arche simulators.
Inputs: compiled/source `.arc` systems, states, controls, predicted next states; outputs: `StateObservation`, `StateStepResult`, loss `Tensor`s."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from arche.certification import SearchPaths
from arche.env.curriculum import Scenario
from arche.env.state_scoring import (
    combined_physics_error,
    judge_snapshot,
    prediction_error,
    system_env_id,
)
from arche.sim.ir import CompiledSystem, compile_system
from arche.sim.simulator import StepResult, SystemSimulator
from arche.sim.spatial import SpatialMode, SpatialOperator

if TYPE_CHECKING:
    from torch import Tensor

    from arche.sim.differentiable import DifferentiableSystem

__all__ = ["StateObservation", "StateStepResult", "NextStateEnv"]


@dataclass(frozen=True)
class StateObservation:
    """Current physical state, active controls, and constraint margins in SI units."""

    state: dict[str, float]
    controls: dict[str, float]
    regime_margins: dict[str, float]
    assumption_margins: dict[str, float]
    step_index: int
    dt: float


@dataclass(frozen=True)
class StateStepResult:
    """Outcome of a single next-state prediction step compared against Arche's reference simulator."""

    next_observation: StateObservation
    ground_truth: StepResult
    prediction_error: float
    physics_error: float
    error_magnitude: float
    reward: float
    consequences: tuple[str, ...]
    done: bool
    info: dict[str, Any]


class NextStateEnv:
    """Continuous physical next-state prediction environment wrapping `SystemSimulator` and `DifferentiableSystem`."""

    def __init__(
        self,
        system: CompiledSystem,
        *,
        default_dt: float = 1.0,
        method: str = "rk4",
        max_steps: int = 32,
        reference: Mapping[str, float] | None = None,
        barrier: Literal["hinge", "softplus"] = "hinge",
        sharpness: float = 10.0,
    ) -> None:
        if not (math.isfinite(default_dt) and default_dt > 0.0):
            raise ValueError(f"default_dt must be positive and finite, got {default_dt}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.system = system
        self.simulator = SystemSimulator(system)
        self.default_dt = float(default_dt)
        self.method = method
        self.max_steps = int(max_steps)
        self._reference = dict(reference) if reference is not None else {}
        self._barrier = barrier
        self._sharpness = float(sharpness)
        self._diff: DifferentiableSystem | None = None
        self._env_id = system_env_id(system)

        self._state: dict[str, float] = {}
        self._base_controls: dict[str, float] = {}
        self._controls: dict[str, float] = {}
        self._base_dt: float = self.default_dt
        self._dt: float = self.default_dt
        self._step_index: int = 0
        self.reset()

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
        **kwargs: Any,
    ) -> NextStateEnv:
        """Compiles `source` and builds a `NextStateEnv`."""
        compiled = compile_system(
            source,
            system,
            states=states,
            spatial_mode=spatial_mode,
            operators=operators,
            search_paths=search_paths,
        )
        return cls(compiled, **kwargs)

    @classmethod
    def from_scenario(cls, scenario: Scenario, **kwargs: Any) -> NextStateEnv:
        """Compiles a `Scenario` and resets the environment to its initial state, controls, and `dt`."""
        reference = {**scenario.initial_state, **scenario.controls, **kwargs.pop("reference", {})}
        env = cls.from_source(
            scenario.source,
            scenario.system,
            default_dt=kwargs.pop("default_dt", scenario.dt),
            reference=reference,
            **kwargs,
        )
        env.reset(scenario.initial_state, scenario.controls, dt=scenario.dt)
        return env

    @property
    def env_id(self) -> str:
        """Deterministic identifier distinguishing compiled systems even when they share a name."""
        return self._env_id

    @property
    def state(self) -> dict[str, float]:
        return dict(self._state)

    @property
    def controls(self) -> dict[str, float]:
        return dict(self._controls)

    @property
    def base_controls(self) -> dict[str, float]:
        """Immutable baseline controls captured at the most recent `reset()`."""
        return dict(self._base_controls)

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def base_dt(self) -> float:
        """Baseline step size captured at the most recent `reset()`."""
        return self._base_dt

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def differentiable(self) -> DifferentiableSystem:
        """Lazily constructed `DifferentiableSystem` so PyTorch is imported only on demand."""
        if self._diff is None:
            from arche.sim.differentiable import DifferentiableSystem

            self._diff = DifferentiableSystem(
                self.system,
                reference=self._reference,
                barrier=self._barrier,
                sharpness=self._sharpness,
            )
        return self._diff

    def reset(
        self,
        state: Mapping[str, Any] | None = None,
        controls: Mapping[str, Any] | None = None,
        *,
        dt: float | None = None,
    ) -> StateObservation:
        """Resets the physical state, controls, and step counter and computes initial constraint margins."""
        base = {n: float(self.system.bindings[n]) for n in self.system.states if n in self.system.bindings}
        if state is not None:
            base.update((k, float(v)) for k, v in state.items())
        self._state = base
        reset_controls = {k: float(v) for k, v in (controls or {}).items()}
        self._base_controls = dict(reset_controls)
        self._controls = dict(reset_controls)
        self._dt = self.default_dt if dt is None else float(dt)
        self._base_dt = self._dt
        self._step_index = 0
        regimes, assumptions, _, _ = judge_snapshot(self.system, self._state, self._controls)
        return StateObservation(
            state=dict(self._state),
            controls=dict(self._controls),
            regime_margins=regimes,
            assumption_margins=assumptions,
            step_index=0,
            dt=self._dt,
        )

    def step(
        self,
        predicted_next_state: Mapping[str, Any],
        *,
        controls: Mapping[str, Any] | None = None,
        dt: float | None = None,
        state: Mapping[str, Any] | None = None,
    ) -> StateStepResult:
        """Advances the reference simulator and scores prediction and physical consequence errors.

        Passing an explicit `state` runs a stateless transition check against `base_controls` without
        mutating episode `_state`, `_controls`, `_dt`, or `_step_index`."""
        stateless = state is not None
        start = {k: float(v) for k, v in state.items()} if stateless else dict(self._state)
        base_controls = self._base_controls if stateless else self._controls
        active_controls = {**base_controls, **({k: float(v) for k, v in controls.items()} if controls else {})}
        step_dt = (self._base_dt if stateless else self._dt) if dt is None else float(dt)

        truth = self.simulator.step(start, controls=active_controls, dt=step_dt, method=self.method)
        pred_err = prediction_error(predicted_next_state, truth.next_state, start, self._reference)
        physics_err, pred_phys_err, env_phys_err, consequences = combined_physics_error(
            self.system, start, predicted_next_state, active_controls, truth
        )
        error_mag = pred_err + physics_err
        reward = 1.0 - 2.0 * (error_mag / (1.0 + error_mag))
        next_state = {k: float(v) for k, v in truth.next_state.items()}

        if stateless:
            result_step_index = 1
            done = not truth.valid
        else:
            self._step_index += 1
            self._state = next_state
            self._controls = active_controls
            self._dt = step_dt
            result_step_index = self._step_index
            done = (not truth.valid) or (self._step_index >= self.max_steps)

        next_obs = StateObservation(
            state=dict(next_state),
            controls=dict(active_controls),
            regime_margins=dict(truth.regime_margins),
            assumption_margins=dict(truth.assumption_margins),
            step_index=result_step_index,
            dt=step_dt,
        )
        return StateStepResult(
            next_observation=next_obs,
            ground_truth=truth,
            prediction_error=pred_err,
            physics_error=physics_err,
            error_magnitude=error_mag,
            reward=reward,
            consequences=consequences,
            done=done,
            info={
                "prediction_error": pred_err,
                "physics_error": physics_err,
                "prediction_physics_error": pred_phys_err,
                "environment_physics_error": env_phys_err,
                "valid": truth.valid,
                "violations": dict(truth.violations),
                "step_index": result_step_index,
                "stateless": stateless,
            },
        )

    def differentiable_loss(
        self,
        state: Mapping[str, Any],
        predicted_next_state: Mapping[str, Any],
        controls: Mapping[str, Any] | None = None,
        dt: float | Any | None = None,
        *,
        method: str | None = None,
    ) -> Tensor:
        """Computes PyTorch differentiable physics + next-state loss via `DifferentiableSystem.physics_loss`."""
        active_controls = {**self._base_controls, **(controls or {})}
        step_dt = self._base_dt if dt is None else dt
        step_method = method or ("rk4" if self.method == "scipy" else self.method)
        return self.differentiable.physics_loss(
            state, predicted_next_state, controls=active_controls, dt=step_dt, method=step_method
        )
