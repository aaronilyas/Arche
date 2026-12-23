"""Reference simulator of compiled systems on NumPy and SciPy, which judges every state it reaches.
Inputs: state and control `dict[str, float | ndarray]`s in SI units, step sizes `float`; outputs: `StepResult`s."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from arche.certification import SearchPaths
from arche.sim.eval_ops import NUMPY, Missing, judge
from arche.sim.ir import CompiledSystem, compile_system
from arche.sim.runtime import Binding, State, advance, bind, missing_names
from arche.sim.spatial import SpatialMode, SpatialOperator

# Relative residual above which an equation or balance counts as violated.
_RESIDUAL_TOLERANCE = 1e-9
# Relative difference between one step and two half steps above which a step counts as inaccurate.
_STEP_TOLERANCE = 1e-2


@dataclass(frozen=True)
class StepResult:
    """A step's outcome in SI units; everything but `next_state` is evaluated at `next_state`.

    Margins are positive inside a constraint and negative outside; at the bound, where strict comparisons fail,
    they are 0, and they are NaN if undetermined. For array states they are the worst over the array."""

    next_state: dict[str, float]
    derived: dict[str, float]
    # Left minus right side of every equation, zero for those used to compute something.
    equation_residuals: dict[str, float]
    regime_margins: dict[str, float]
    assumption_margins: dict[str, float]
    # Inflow minus outflow.
    conservation_residuals: dict[str, float]
    # Whether the state is finite and all `regime:` constraints are known to hold.
    valid: bool
    # `code: explanation` for every breakdown, e.g. "regime_violated: `D > 0` ...".
    consequences: tuple[str, ...]
    # Dimensionless |lhs - rhs| / max(|rhs|, 1e-12) of violated constraints, as in the static checker.
    violations: dict[str, float] = field(default_factory=dict)


class SystemSimulator:
    """Advances a compiled system in time."""

    def __init__(self, system: CompiledSystem) -> None:
        self.system = system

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
    ) -> SystemSimulator:
        """Compiles `source`; see `compile_system`."""
        return cls(
            compile_system(
                source,
                system,
                states=states,
                spatial_mode=spatial_mode,
                operators=operators,
                search_paths=search_paths,
            )
        )

    def step(
        self,
        state: Mapping[str, Any],
        *,
        controls: Mapping[str, Any] | None = None,
        dt: float = 1.0,
        method: str = "rk4",
    ) -> StepResult:
        """Advances `state` by `dt` seconds with "euler", "rk4", or adaptively with "scipy". `controls` pin
        parameters, other quantities, port flows (`node.port`), or operator terms (`grad(c)`) during the step.
        Physical breakdowns are reported in the result; if the state would become non-finite, it stays put."""
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt must be positive and finite, found {dt}")
        if method not in ("euler", "rk4", "scipy"):
            raise ValueError(f"method must be 'euler', 'rk4', or 'scipy', found {method!r}")
        with np.errstate(all="ignore"):
            binding = bind(self.system, state, controls or {}, NUMPY, _array)
            integrate = _solve_ivp if method == "scipy" else _explicit
            reached, troubles = integrate(binding, dt, method)
            return _judge(binding, reached, troubles)

    def rollout(
        self,
        initial_state: Mapping[str, Any],
        steps: int,
        *,
        dt: float = 1.0,
        controls_seq: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
        method: str = "rk4",
    ) -> list[StepResult]:
        """Takes `steps` steps, each from the last one's `next_state`. `controls_seq` has the controls of each
        step, or is one mapping for all steps."""
        if controls_seq is None or isinstance(controls_seq, Mapping):
            controls_seq = [controls_seq] * steps
        if len(controls_seq) != steps:
            raise ValueError(f"controls_seq has {len(controls_seq)} entries for {steps} steps")
        results: list[StepResult] = []
        state = initial_state
        for controls in controls_seq:
            results.append(self.step(state, controls=controls, dt=dt, method=method))
            state = results[-1].next_state
        return results


def _explicit(binding: Binding, dt: float, method: str) -> tuple[State, list[str]]:
    start = binding.initial
    end = advance(binding.rates, start, dt, method)
    if not _finite(end):
        return start, [_diverged(binding)]
    halfway = advance(binding.rates, start, dt / 2, method)
    refined = advance(binding.rates, halfway, dt / 2, method)
    troubles = []
    for name, value in end.items():
        scale = np.max(np.maximum(np.abs(start[name]), np.abs(value)))
        error = np.max(np.abs(value - refined[name]))
        if scale > 0 and not error <= _STEP_TOLERANCE * scale:
            troubles.append(
                f"step_inaccurate: `{name}` changes by {error / scale:.3g} (relative) if the {method} step is "
                "halved; reduce dt or use method 'scipy'"
            )
    return end, troubles


class _Diverged(Exception):
    pass


def _solve_ivp(binding: Binding, dt: float, _: str) -> tuple[State, list[str]]:
    from scipy.integrate import solve_ivp

    start = binding.initial
    if not start:
        return start, []
    initial_rates = binding.rates(start)
    if not (_finite(start) and _finite(initial_rates)):
        return start, [_diverged(binding)]
    # The rates may have a larger shape than a scalar state that they act on.
    shapes = {n: np.broadcast_shapes(np.shape(v), np.shape(initial_rates[n])) for n, v in start.items()}
    splits = np.cumsum([math.prod(shape) for shape in shapes.values()])[:-1]

    def pack(values: State) -> np.ndarray:
        return np.concatenate([np.broadcast_to(values[n], shape).ravel() for n, shape in shapes.items()])

    def unpack(vector: np.ndarray) -> State:
        return {n: part.reshape(shapes[n])[()] for n, part in zip(shapes, np.split(vector, splits))}

    def rates(_: float, vector: np.ndarray) -> np.ndarray:
        result = pack(binding.rates(unpack(vector)))
        if not np.all(np.isfinite(result)):
            raise _Diverged
        return result

    y0 = pack(start)
    # SI values differ by many orders of magnitude, so the absolute tolerance follows each component.
    atol = 1e-14 * np.maximum(np.abs(y0), np.abs(pack(initial_rates)) * dt) + 1e-300
    try:
        solution = solve_ivp(rates, (0.0, dt), y0, method="LSODA", rtol=1e-10, atol=atol)
    except _Diverged:
        return start, [_diverged(binding)]
    y1 = solution.y[:, -1]
    try:
        end_rates = rates(dt, y1)
    except _Diverged:
        end_rates = np.zeros_like(y1)
    # Suppress tiny sign-flip noise only for asymptotically decayed quantities whose rate opposes crossing zero;
    # genuine zero-crossings keep their negative/positive sign.
    decayed = (y0 != 0) & (y1 * y0 < 0) & (np.abs(y1) <= atol) & (end_rates * y0 >= 0)
    end = unpack(np.where(decayed, np.copysign(y1, y0), y1))
    if not (solution.success and _finite(end)):
        return start, [f"{_diverged(binding)} ({solution.message})"]
    return end, []


def _judge(binding: Binding, reached: State, consequences: list[str]) -> StepResult:
    env = binding.complete(reached)
    next_state = {name: _plain(env[name]) for name in binding.reported}
    finite = not consequences or not consequences[0].startswith("non_finite")
    if finite and not _finite({name: env[name] for name in binding.reported}):
        finite = False
        consequences.append(f"non_finite: `{binding.system.name}` was given or reached a non-finite state")

    residuals: dict[str, float] = {}
    for equation, difference in binding.equations(env):
        if isinstance(difference, Missing):
            consequences.append(f"equation_undetermined: `{equation.text}` needs {missing_names(difference)}")
            continue
        residuals[equation.text] = _worst(difference.value)
        if not np.all(np.abs(difference.value) <= _RESIDUAL_TOLERANCE * difference.size):
            relative = np.max(np.abs(difference.value) / difference.size)
            consequences.append(
                f"equation_violated: `{equation.text}` has residual {residuals[equation.text]:.6g} "
                f"(relative {relative:.3g})"
            )

    margins: dict[bool, dict[str, float]] = {True: {}, False: {}}
    violations: dict[str, float] = {}
    valid = finite
    for constraint, left, right in binding.constraints(env):
        kind = "regime" if constraint.hard else "assumption"
        if missing := missing_names(left, right):
            margins[constraint.hard][constraint.text] = math.nan
            valid = valid and not constraint.hard
            consequences.append(f"{kind}_undetermined: `{constraint.text}` needs {missing}")
            continue
        margin, holds = judge(constraint.op, left, right)
        margins[constraint.hard][constraint.text] = value = float(np.min(margin))
        if not np.all(holds):
            valid = valid and not constraint.hard
            normalized = np.abs(margin) / np.maximum(np.abs(right.value), 1e-12)
            violations[constraint.text] = violation = float(np.max(np.where(holds, 0.0, normalized)))
            consequences.append(
                f"{kind}_violated: `{constraint.text}` fails with margin {value:.6g} (normalized {violation:.3g})"
            )

    imbalances: dict[str, float] = {}
    for balance, flows in binding.balances(env):
        if isinstance(flows, Missing):
            consequences.append(f"conservation_undetermined: `{balance.text}` needs {missing_names(flows)}")
            continue
        imbalances[balance.text] = residual = _worst(sum(flows))
        if not np.all(np.abs(sum(flows)) <= _RESIDUAL_TOLERANCE * sum(map(np.abs, flows))):
            consequences.append(f"conservation_violated: `{balance.text}` is off by {residual:.6g}")

    return StepResult(
        next_state=next_state,
        derived={step.name: _plain(env[step.name]) for step in binding.schedule.steps},
        equation_residuals=residuals,
        regime_margins=margins[True],
        assumption_margins=margins[False],
        conservation_residuals=imbalances,
        valid=valid,
        consequences=tuple(consequences),
        violations=violations,
    )


def _diverged(binding: Binding) -> str:
    return f"non_finite: `{binding.system.name}` is unstable or undefined in this step; the state was kept"


def _finite(state: State) -> bool:
    return all(bool(np.all(np.isfinite(value))) for value in state.values())


def _array(value: Any) -> Any:
    return np.asarray(value, dtype=float)[()]


def _plain(value: Any) -> Any:
    return float(value) if np.ndim(value) == 0 else value


def _worst(value: Any) -> float:
    """The entry of the largest magnitude; NaN if there is one."""
    flat = np.ravel(value)
    return float(flat[np.argmax(np.abs(flat))])
