"""What the NumPy and PyTorch simulators share: binding given quantities, time integration, and residuals.
Inputs: `CompiledSystem`, state and control mappings, `Ops`; outputs: `Binding`, environments, residual `Value`s."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from arche.sim.eval_ops import Missing, Ops, Value, evaluate
from arche.sim.ir import Balance, CompiledSystem, Constraint, Equation, SimulationError
from arche.sim.schedule import Schedule
from arche.sim.spatial import TIME_DERIVATIVE

State = dict[str, Any]


def rate_name(name: str) -> str:
    return f"{TIME_DERIVATIVE}({name})"


@dataclass(frozen=True)
class Binding:
    """A system with values for everything that is given."""

    system: CompiledSystem
    ops: Ops
    schedule: Schedule
    # Constant during a step: parameters, controls, and states without a rate that no equation determines.
    fixed: State
    # The dynamic quantities that no control pins, at the start of the step.
    initial: State
    # The quantities of the next state.
    reported: tuple[str, ...]
    pinned: frozenset[str]

    def complete(self, state: Mapping[str, Any]) -> State:
        """All known quantities at the dynamic `state`."""
        return self.schedule.run({**self.fixed, **state}, self.ops, self.system.closure)

    def rates(self, state: Mapping[str, Any]) -> State:
        env = self.complete(state)
        return {name: env[rate_name(name)] for name in self.initial}

    def equations(self, env: Mapping[str, Any]) -> Iterator[tuple[Equation, Value | Missing]]:
        """The difference of both sides of each equation; a control overrides a parameter's definition."""
        for equation in self.system.equations:
            if equation.defines is None or equation.defines not in self.pinned:
                yield equation, evaluate(equation.difference, env, self.ops, self.system.closure)

    def constraints(self, env: Mapping[str, Any]) -> Iterator[tuple[Constraint, Value | Missing, Value | Missing]]:
        for constraint in self.system.constraints:
            sides = (evaluate(code, env, self.ops, self.system.closure) for code in (constraint.lhs, constraint.rhs))
            yield constraint, *sides

    def balances(self, env: Mapping[str, Any]) -> Iterator[tuple[Balance, list[Any] | Missing]]:
        """The flows into (positive) and out of (negative) each balance."""
        for balance in self.system.conservation:
            flows: list[Any] = []
            absent = []
            for side, sign in ((balance.inflows, 1.0), (balance.outflows, -1.0)):
                for candidates in side:
                    name = next((n for n in candidates if n in env), None)
                    absent += [candidates[0]] if name is None else []
                    flows += [] if name is None else [sign * env[name]]
            if not absent:
                yield balance, flows
            elif not balance.implied:
                yield balance, Missing(frozenset(absent))


def bind(
    system: CompiledSystem,
    state: Mapping[str, Any],
    controls: Mapping[str, Any],
    ops: Ops,
    convert: Callable[[Any], Any],
    *,
    strict: bool = True,
) -> Binding:
    """Gives values to `system`. Controls pin any quantity or operator term and take precedence over everything.
    A state may set dynamic quantities and parameters; any other state is held unless equations determine it.
    With `strict`, raises `SimulationError` if a dynamic quantity cannot be advanced."""
    unknown = {*state, *controls} - system.names
    if unknown:
        raise SimulationError(f"`{system.name}` has no quantities {', '.join(sorted(unknown))}")
    defined = {e.defines for e in system.equations}
    fixed = {n: convert(v) for n, v in system.bindings.items() if n not in defined and n not in system.dynamic}
    optional = [n for n in dict.fromkeys((*system.requested, *state)) if n not in system.dynamic]
    fixed.update((n, convert(state[n])) for n in optional if n in state and n in fixed)
    fixed.update((n, convert(v)) for n, v in controls.items())
    initial: State = {}
    for name in system.dynamic:
        if name in controls:
            fixed.setdefault(rate_name(name), convert(0.0))
        elif name in state or name in system.bindings:
            initial[name] = convert(state[name] if name in state else system.bindings[name])
        elif strict:
            raise SimulationError(f"`{system.name}` needs an initial value of the state `{name}`")

    schedule = system.schedule({*fixed, *initial}, [n for n in optional if n in state])
    fixed.update((name, convert(state[name])) for name in schedule.held)
    known = {*fixed, *initial, *(step.name for step in schedule.steps)}
    undetermined = [name for name in initial if rate_name(name) not in known]
    if strict and undetermined:
        raise SimulationError(_explain(schedule, rate_name(undetermined[0])))
    reported = tuple(n for n in dict.fromkeys((*system.states, *optional)) if n in known)
    return Binding(system, ops, schedule, fixed, initial, reported, frozenset(controls))


def _explain(schedule: Schedule, rate: str) -> str:
    needs = [
        f"`{equation.text}` needs {' and '.join(f'`{n}`' for n in names if n != rate) or 'a linear rate'}"
        for equation, names in schedule.unresolved
        if rate in names
    ]
    return f"cannot determine `{rate}`: {'; '.join(needs) or 'no equation is left for it'}"


def advance(rates: Callable[[State], State], state: State, dt: Any, method: str) -> State:
    """One explicit step of size `dt`; differentiable if the values are tensors."""

    def moved(rate: State, h: Any) -> State:
        return {name: value + h * rate[name] for name, value in state.items()}

    if method == "euler":
        return moved(rates(state), dt)
    if method != "rk4":
        raise ValueError(f"unknown integration method {method!r}")
    k1 = rates(state)
    k2 = rates(moved(k1, dt / 2))
    k3 = rates(moved(k2, dt / 2))
    k4 = rates(moved(k3, dt))
    return moved({n: (k1[n] + 2 * k2[n] + 2 * k3[n] + k4[n]) / 6 for n in state}, dt)


def missing_names(*results: Value | Missing | list[Any]) -> str:
    """The names that prevent evaluation, for messages; empty if there are none."""
    names: Iterable[str] = (n for r in results if isinstance(r, Missing) for n in r.names)
    return ", ".join(sorted(set(names)))
