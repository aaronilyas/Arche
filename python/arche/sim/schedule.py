"""Ordering of equations by dependency: which equation computes which quantity, and which are left as checks.
Inputs: `Equation`s, operator terms, `SpatialClosure`, given and optional names; output: `Schedule`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from arche.sim.eval_ops import NUMPY, Applied, Missing, Nonlinear, Ops, Value, evaluate, solve
from arche.sim.spatial import SPATIAL_OPERATORS, TIME_DERIVATIVE, SpatialClosure

if TYPE_CHECKING:
    from arche.sim.ir import Equation


@dataclass(frozen=True)
class Step:
    """Computes `name` from an equation in which it occurs linearly, or without one, as the default wavenumber."""

    name: str
    equation: Equation | None


@dataclass(frozen=True)
class Schedule:
    # In order of evaluation.
    steps: tuple[Step, ...]
    # Optional names whose given values are used.
    held: tuple[str, ...]
    # Equations between known quantities, which can only be checked.
    residuals: tuple[Equation, ...]
    # Equations that cannot be evaluated, with the unknowns that prevent it.
    unresolved: tuple[tuple[Equation, tuple[str, ...]], ...]

    @property
    def rates(self) -> tuple[Step, ...]:
        """The steps that compute some `ddt(x)`."""
        return tuple(s for s in self.steps if s.name.startswith(f"{TIME_DERIVATIVE}("))

    @property
    def algebraic(self) -> tuple[Step, ...]:
        """The steps that compute quantities other than rates."""
        return tuple(s for s in self.steps if not s.name.startswith(f"{TIME_DERIVATIVE}("))

    def run(self, env: Mapping[str, Any], ops: Ops, closure: SpatialClosure) -> dict[str, Any]:
        """Extends `env`, which has all given and held names, by the computed quantities."""
        result = dict(env)
        for step in self.steps:
            if step.equation is None:
                result[step.name] = closure.default_wavenumber(result)
            else:
                result[step.name] = solve(step.equation.difference, step.name, result, ops, closure)
        return result


def build_schedule(
    equations: Sequence[Equation],
    terms: Mapping[str, Applied],
    closure: SpatialClosure,
    given: frozenset[str],
    optional: Sequence[str],
) -> Schedule:
    """Repeatedly takes the first equation in source order with a single, linear unknown. Only when there is none
    are other sources used: the default wavenumber, then equations for an operator term such as `grad(mu)`
    whose argument is unknown, and then optional values."""
    closure = closure.structural()
    # Distinct positive probe values avoid accidental cancellation (e.g. a - b = 0) during dependency checks.
    probe_index = 0

    def next_probe() -> np.float64:
        nonlocal probe_index
        probe_index += 1
        return np.float64(1.0 + 0.137 * probe_index)

    known = {name: next_probe() for name in sorted(given)}
    waiting = [name for name in optional if name not in known]
    pending = list(equations)
    steps: list[Step] = []
    held: list[str] = []
    residuals: list[Equation] = []
    modal = closure.mode == "modal" and any(t.operator in SPATIAL_OPERATORS for t in terms.values())

    def missing(equation: Equation) -> tuple[str, ...]:
        result = evaluate(equation.difference, known, NUMPY, closure)
        return tuple(sorted(result.names)) if isinstance(result, Missing) else ()

    def solvable(name: str, equation: Equation, for_terms: bool) -> bool:
        if equation.defines is not None and name != equation.defines:
            return False
        term = terms.get(name)
        if (term is not None and term.operator != TIME_DERIVATIVE) != for_terms:
            return False
        if for_terms and (modal or term.operator in closure.operators):
            # Such a term follows from its argument, so an equation for it is to be checked instead.
            if term.quantities <= known.keys() | set(waiting):
                return False
        try:
            target = Value(NUMPY.constant(0.0), 0.0, NUMPY.constant(1.0))
            result = evaluate(equation.difference, {**known, name: target}, NUMPY, closure)
        except Nonlinear:
            return False
        if isinstance(result, Missing) or result.slope is None:
            return False
        return bool(np.all(np.isfinite(result.slope)) and np.all(result.slope != 0.0))

    def progress(for_terms: bool) -> bool:
        for equation in pending:
            names = missing(equation)
            if not names:
                residuals.append(equation)
            elif len(names) == 1 and solvable(names[0], equation, for_terms):
                known[names[0]] = next_probe()
                steps.append(Step(names[0], equation))
            else:
                continue
            pending.remove(equation)
            return True
        return False

    def hold(name: str) -> bool:
        waiting.remove(name)
        if name not in known:
            known[name] = next_probe()
            held.append(name)
        return True

    def default_wavenumber() -> bool:
        if not modal or closure.wavenumber in known:
            return False
        for name in (closure.wavenumber, closure.length):
            if name in waiting:
                return hold(name)
        if closure.length not in known:
            return False
        known[closure.wavenumber] = next_probe()
        steps.append(Step(closure.wavenumber, None))
        return True

    with np.errstate(all="ignore"):
        while progress(False) or default_wavenumber() or progress(True) or (waiting and hold(waiting[0])):
            pass
        unresolved = tuple((equation, missing(equation)) for equation in pending)
    return Schedule(tuple(steps), tuple(held), tuple(residuals), unresolved)
