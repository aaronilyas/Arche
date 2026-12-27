"""Compilation of one `system` (or `diagram`) of an `.arc` program to an executable intermediate representation.
Inputs: `.arc` source `str`, optional system name and spatial settings; output: `CompiledSystem`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import threading
from typing import Any

from arche._native import verify
from arche.certification import SearchPaths
from arche.oracles.conservation_oracle import exclusive_one_to_one, group_diagram_wires
from arche.sim.eval_ops import Applied, Code, prepare
from arche.sim.schedule import Schedule, build_schedule
from arche.sim.spatial import TIME_DERIVATIVE, SpatialClosure, SpatialMode, SpatialOperator, build_closure

# A violated regime is what simulation quantifies; any other error leaves the program without a meaning.
_SIMULABLE = {"RegimeViolated", "IdealizationViolated"}


class SimulationError(ValueError):
    """The program or the given quantities do not determine a simulation."""


@dataclass(frozen=True)
class Equation:
    text: str
    lhs: Code
    rhs: Code
    # Code of `lhs - rhs`.
    difference: Code
    # The parameter whose value this is, if it comes from `params:` rather than `eq:`.
    defines: str | None = None


@dataclass(frozen=True)
class Constraint:
    text: str
    hard: bool  # `regime:` rather than `assume:`
    op: str
    lhs: Code
    rhs: Code


@dataclass(frozen=True)
class Balance:
    """What flows in flows out. Each flow lists the names it can be given by: its port, or one wired to it."""

    text: str
    inflows: tuple[tuple[str, ...], ...]
    outflows: tuple[tuple[str, ...], ...]
    # Continuity along a wire; needs no flows, unlike a balance claimed by a node.
    implied: bool = False


@dataclass(frozen=True)
class CompiledSystem:
    """A system in SI units. Which equations compute which quantities depends on what is given: `schedule`."""

    name: str
    bindings: Mapping[str, float]
    # Quantities advanced in time, i.e. `x` of every `ddt(x)` in an equation, and names requested as states.
    dynamic: tuple[str, ...]
    requested: tuple[str, ...]
    equations: tuple[Equation, ...]
    constraints: tuple[Constraint, ...]
    conservation: tuple[Balance, ...]
    closure: SpatialClosure
    # Applied differential operators by their text, e.g. `grad(c)`.
    terms: Mapping[str, Applied]
    # Everything that may be given.
    names: frozenset[str]
    _schedules: dict[Any, Schedule] = field(default_factory=dict, repr=False, compare=False)
    _schedules_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )

    @property
    def states(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.dynamic, *self.requested)))

    @property
    def regimes(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if c.hard)

    @property
    def assumptions(self) -> tuple[Constraint, ...]:
        return tuple(c for c in self.constraints if not c.hard)

    def schedule(self, given: Iterable[str] | None = None, optional: Sequence[str] = ()) -> Schedule:
        """Orders the equations so that each computes one quantity from those before it, starting from `given`
        (by default the bound parameters and the dynamic states). Names in `optional` are given too, but are
        used only if the equations do not determine them."""
        if given is None:
            defined = {e.defines for e in self.equations}
            given = {*self.dynamic, *(n for n in self.bindings if n not in defined)}
        key = (frozenset(given), tuple(n for n in optional if n not in set(given)))
        schedule = self._schedules.get(key)
        if schedule is not None:
            return schedule
        with self._schedules_lock:
            schedule = self._schedules.get(key)
            if schedule is None:
                schedule = build_schedule(self.equations, self.terms, self.closure, *key)
                self._schedules[key] = schedule
            return schedule


def compile_system(
    source: str,
    system: str | None = None,
    *,
    states: Sequence[str] = (),
    spatial_mode: SpatialMode = "modal",
    operators: Mapping[str, SpatialOperator] | None = None,
    search_paths: SearchPaths = None,
) -> CompiledSystem:
    """Compiles the system called `system`, by default the first one, together with the balances of all diagrams;
    if `system` names a diagram, or there are only diagrams, just the balances. `states` are reported in every
    next state even if they have no `ddt`. Raises `SimulationError` for anything but violated regimes."""
    report = verify(source, search_paths=search_paths)
    errors = [d["error"]["message"] for d in report["diagnostics"] if d["error"]["kind"] not in _SIMULABLE]
    if errors:
        raise SimulationError("cannot simulate an invalid program: " + "; ".join(errors))
    systems = {entry["system"]: entry for entry in reversed(report["system_equations"])}
    diagrams = {entry["diagram"] for entry in report["conservation"]}
    obligations = report["conservation"]
    if system is None and systems:
        system = report["system_equations"][0]["system"]
    elif system is not None and system not in systems:
        obligations = [entry for entry in obligations if entry["diagram"] == system]
    if system not in systems and not obligations:
        available = ", ".join((*systems, *sorted(diagrams))) or "none"
        wanted = "system" if system is None else f"system or conserving diagram `{system}`"
        raise SimulationError(f"no {wanted} to simulate (available: {available})")

    raw = systems.get(system, {})
    equations = _equations(raw)
    constraints = _constraints(raw.get("constraints", ()))
    codes = [code for item in (*equations, *constraints) for code in (item.lhs, item.rhs)]
    terms = {op.term: op for code in codes for kind, op in code if kind == "Apply"}
    dynamic = _dynamic(equations)
    # A parameter's value is only where a dynamic quantity starts.
    equations = tuple(e for e in equations if e.defines not in dynamic)

    bound = raw.get("bindings", {})
    dimensions = {**raw.get("symbolic", {}), **{name: q["dimension"] for name, q in bound.items()}}
    closure = build_closure(spatial_mode, dimensions, operators)
    balances = _balances(report.get("diagram_wires", ()), obligations)
    ports = {name for b in balances for flow in (*b.inflows, *b.outflows) for name in flow}
    names = frozenset((*dimensions, *terms, *ports, closure.wavenumber))
    unknown = set(states) - names
    if unknown:
        raise SimulationError(f"unknown states: {', '.join(sorted(unknown))}")
    return CompiledSystem(
        name=system if system is not None else obligations[0]["diagram"],
        bindings={name: float(q["value"]) for name, q in bound.items()},
        dynamic=dynamic,
        requested=tuple(states),
        equations=equations,
        constraints=constraints,
        conservation=balances,
        closure=closure,
        terms=terms,
        names=names,
    )


def _equations(raw: Mapping[str, Any]) -> tuple[Equation, ...]:
    definitions = raw.get("definitions", ())
    # The report's equations start with the definitions of symbolic parameters.
    repeated = sum(d["name"] in raw["symbolic"] for d in definitions)
    entries = [(d["text"], d["relation"], d["name"]) for d in definitions]
    entries += [(t, r, None) for t, r in zip(raw.get("equations", ()), raw.get("relations", ()))][repeated:]
    texts = _distinct([text for text, _, _ in entries])
    return tuple(
        Equation(text, prepare(r["lhs"]), prepare(r["rhs"]), prepare([*r["lhs"], *r["rhs"], "Sub"]), name)
        for text, (_, r, name) in zip(texts, entries)
    )


def _constraints(raw: Sequence[Mapping[str, Any]]) -> tuple[Constraint, ...]:
    texts = _distinct([c["text"] for c in raw])
    return tuple(
        Constraint(text, c["kind"] == "Regime", r["op"], prepare(r["lhs"]), prepare(r["rhs"]))
        for text, c in zip(texts, raw)
        for r in (c["relation"],)
    )


def _dynamic(equations: Sequence[Equation]) -> tuple[str, ...]:
    dynamic: dict[str, None] = {}
    for equation in equations:
        for kind, operand in equation.difference:
            if kind != "Apply" or operand.operator != TIME_DERIVATIVE:
                continue
            for name in operand.quantities:
                if operand.term != f"{TIME_DERIVATIVE}({name})":
                    raise SimulationError(
                        f"`{equation.text}` differentiates an expression in time; give it a name and use ddt(name)"
                    )
                dynamic[name] = None
    return tuple(dynamic)


def _balances(
    diagram_wires: Sequence[Mapping[str, Any]], obligations: Sequence[Mapping[str, Any]]
) -> tuple[Balance, ...]:
    if not obligations:
        return ()
    claimed: list[tuple[str, Balance]] = []
    links: list[tuple[str, Balance]] = []
    wires = group_diagram_wires(diagram_wires)
    for diagram in dict.fromkeys(entry["diagram"] for entry in obligations):
        # Only a wire joining exactly two ports carries the same flow at both ends.
        joined = exclusive_one_to_one(wires.get(diagram, ()))
        peers = {a: b for pair in joined for a, b in (pair, pair[::-1])}

        def flow(port: str, *others: str) -> tuple[str, ...]:
            return tuple(name for p in (port, *others) for name in (p, f"{diagram}.{p}"))

        def flows(ports: Sequence[str]) -> tuple[tuple[str, ...], ...]:
            return tuple(flow(p, *([peers[p]] if p in peers else [])) for p in ports)

        for entry in (e for e in obligations if e["diagram"] == diagram):
            claimed.append((diagram, Balance(entry["equation"], flows(entry["inflows"]), flows(entry["outflows"]))))
        for a, b in joined:
            links.append((diagram, Balance(f"{a} == {b}", (flow(a),), (flow(b),), implied=True)))
    texts = [b.text for _, b in (*claimed, *links)]
    return tuple(
        balance if texts.count(balance.text) == 1 else _renamed(balance, f"{diagram}: {balance.text}")
        for diagram, balance in (*claimed, *links)
    )


def _renamed(balance: Balance, text: str) -> Balance:
    return Balance(text, balance.inflows, balance.outflows, balance.implied)


def _distinct(texts: Sequence[str]) -> list[str]:
    """Numbers repeated texts, as they serve as keys."""
    seen: dict[str, int] = {}
    result = []
    for text in texts:
        seen[text] = seen.get(text, 0) + 1
        result.append(text if seen[text] == 1 else f"{text} #{seen[text]}")
    return result
