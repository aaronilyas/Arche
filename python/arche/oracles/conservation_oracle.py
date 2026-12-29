"""Discharges diagram conservation obligations via structural balance checks and linear flux verification.
Inputs: conservation obligation `dict`s, `diagram_wires` from `arche-core`, and flow bindings; outputs: `tuple[Certificate, ...]`."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import linprog

from arche.oracles.sympy_oracle import Certificate

_TOL = 1e-12
_SOLVE_TOL = 1e-9
WireTuple = tuple[list[str], list[str]]
WireComponent = tuple[tuple[str, ...], tuple[str, ...]]


def group_diagram_wires(diagram_wires: Sequence[Mapping[str, Any]] | None) -> dict[str, list[WireTuple]]:
    """Groups `arche-core` `report["diagram_wires"]` entries by diagram name."""
    grouped: dict[str, list[WireTuple]] = defaultdict(list)
    for entry in diagram_wires or ():
        diagram = str(entry.get("diagram", ""))
        srcs = [str(p) for p in entry.get("sources", ()) if p]
        dsts = [str(p) for p in entry.get("targets", ()) if p]
        if diagram and srcs and dsts:
            grouped[diagram].append((srcs, dsts))
    return grouped


def exclusive_one_to_one(wires: Sequence[WireTuple]) -> list[tuple[str, str]]:
    """Returns `(src, dst)` pairs for wires whose endpoints participate in no other wire."""
    src_counts: dict[str, int] = defaultdict(int)
    dst_counts: dict[str, int] = defaultdict(int)
    for srcs, dsts in wires:
        for s in srcs:
            src_counts[s] += 1
        for d in dsts:
            dst_counts[d] += 1
    return [
        (srcs[0], dsts[0])
        for srcs, dsts in wires
        if len(srcs) == 1 and len(dsts) == 1 and src_counts[srcs[0]] == 1 and dst_counts[dsts[0]] == 1
    ]


def _wire_components(wires: Sequence[WireTuple]) -> list[WireComponent]:
    """Merges wires sharing any port (fan-in, fan-out, hyperedges) into flow-conserving components."""
    port_to_wires: dict[str, list[int]] = defaultdict(list)
    for idx, (srcs, dsts) in enumerate(wires):
        for port in (*srcs, *dsts):
            port_to_wires[port].append(idx)

    visited = [False] * len(wires)
    components: list[WireComponent] = []
    for start in range(len(wires)):
        if visited[start]:
            continue
        stack, visited[start] = [start], True
        srcs_seen: dict[str, None] = {}
        dsts_seen: dict[str, None] = {}
        while stack:
            w_srcs, w_dsts = wires[stack.pop()]
            for s in w_srcs:
                srcs_seen[s] = None
            for d in w_dsts:
                dsts_seen[d] = None
            for port in (*w_srcs, *w_dsts):
                for nxt in port_to_wires[port]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
        components.append((tuple(srcs_seen), tuple(dsts_seen)))
    return components


def _numeric_value(raw: Any) -> float | None:
    if isinstance(raw, Mapping):
        raw = raw.get("value")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return float(raw)
    return None


def _propagate_bindings(
    diagram: str,
    ports: set[str],
    components: Sequence[WireComponent],
    system_bindings: Mapping[str, Any] | None,
) -> tuple[dict[str, float], dict[str, float]]:
    all_ports = set(ports)
    for srcs, dsts in components:
        all_ports.update(srcs)
        all_ports.update(dsts)
    resolved: dict[str, float] = {}
    if system_bindings:
        for port in all_ports:
            for key in (f"{diagram}.{port}", port):
                if key in system_bindings and (val := _numeric_value(system_bindings[key])) is not None:
                    resolved[port] = val
                    break

    conflicts: dict[str, float] = {}
    changed = True
    while changed:
        changed = False
        for srcs, dsts in components:
            unknown_s = [p for p in srcs if p not in resolved]
            unknown_d = [p for p in dsts if p not in resolved]
            if not unknown_s and not unknown_d:
                diff = abs(sum(resolved[p] for p in srcs) - sum(resolved[p] for p in dsts))
                scale = max(sum(abs(resolved[p]) for p in srcs), sum(abs(resolved[p]) for p in dsts))
                if diff > (_TOL * scale if scale > 0.0 else 0.0):
                    for p in (*srcs, *dsts):
                        conflicts[p] = max(conflicts.get(p, 0.0), diff)
            elif len(unknown_s) + len(unknown_d) == 1:
                if len(unknown_s) == 1:
                    u = unknown_s[0]
                    resolved[u] = sum(resolved[p] for p in dsts) - sum(resolved[p] for p in srcs if p != u)
                else:
                    u = unknown_d[0]
                    resolved[u] = sum(resolved[p] for p in srcs) - sum(resolved[p] for p in dsts if p != u)
                changed = True
    return resolved, conflicts


def _check_group_feasibility(
    group: Sequence[Mapping[str, Any]],
    components: Sequence[WireComponent],
    bindings: Mapping[str, float],
) -> tuple[bool, float]:
    seen = {p for ob in group for p in (*ob.get("inflows", ()), *ob.get("outflows", ()))}
    relevant = [comp for comp in components if any(p in seen for p in (*comp[0], *comp[1]))]
    ports = list(dict.fromkeys(
        [*(p for ob in group for p in (*ob.get("inflows", ()), *ob.get("outflows", ()))),
         *(p for srcs, dsts in relevant for p in (*srcs, *dsts))]
    ))
    idx = {p: i for i, p in enumerate(ports)}
    n = len(ports)
    rows: list[np.ndarray] = []
    for ob in group:
        row = np.zeros(n, dtype=float)
        for p in ob.get("inflows", ()):
            row[idx[p]] += 1.0
        for p in ob.get("outflows", ()):
            row[idx[p]] -= 1.0
        rows.append(row)
    for srcs, dsts in relevant:
        row = np.zeros(n, dtype=float)
        for s in srcs:
            row[idx[s]] += 1.0
        for d in dsts:
            row[idx[d]] -= 1.0
        rows.append(row)

    a_mat = np.vstack(rows)
    bound_idx = [i for i, p in enumerate(ports) if p in bindings]
    if bound_idx:
        free_idx = [i for i, p in enumerate(ports) if p not in bindings]
        x_bound = np.array([bindings[ports[i]] for i in bound_idx], dtype=float)
        rhs = -(a_mat[:, bound_idx] @ x_bound)
        if free_idx:
            a_free = a_mat[:, free_idx]
            sol, _, _, _ = np.linalg.lstsq(a_free, rhs, rcond=None)
            err = a_free @ sol - rhs
        else:
            err = rhs
        max_err = float(np.max(np.abs(err))) if err.size else 0.0
        max_b = float(np.max(np.abs(x_bound)))
        tol = _SOLVE_TOL * max_b if max_b > 0.0 else 0.0
        return (False, max_err) if max_err > tol else (True, 0.0)

    b_zero = np.zeros(len(rows), dtype=float)
    res = linprog(np.zeros(n, dtype=float), A_eq=a_mat, b_eq=b_zero, bounds=[(1.0, None)] * n, method="highs")
    return (True, 0.0) if res.success else (False, 1.0)


def _dim_key(dim: Any) -> Any:
    if isinstance(dim, list):
        return tuple(tuple(e) if isinstance(e, list) else e for e in dim)
    return str(dim)


def discharge_conservation(
    conservation_obligations: Sequence[Mapping[str, Any]],
    *,
    diagram_wires: Sequence[Mapping[str, Any]] | None = None,
    source: str | None = None,
    system_bindings: Mapping[str, Any] | None = None,
) -> tuple[Certificate, ...]:
    """Verifies diagram `Conserves` obligations for structural balance, wiring consistency, and flux residuals."""
    if not conservation_obligations:
        return ()
    if diagram_wires is None and source:
        from arche._native import verify

        diagram_wires = verify(source).get("diagram_wires", ())
    components_by_diagram = {
        name: _wire_components(wires) for name, wires in group_diagram_wires(diagram_wires).items()
    }
    groups: dict[tuple[str, Any], list[Mapping[str, Any]]] = defaultdict(list)
    ports_by_diagram: dict[str, set[str]] = defaultdict(set)
    for ob in conservation_obligations:
        diagram, dim = str(ob.get("diagram", "")), ob.get("dimension")
        groups[(diagram, _dim_key(dim))].append(ob)
        ports_by_diagram[diagram].update((*ob.get("inflows", ()), *ob.get("outflows", ())))

    bindings_by_diagram = {
        d: _propagate_bindings(d, ports, components_by_diagram.get(d, ()), system_bindings)
        for d, ports in ports_by_diagram.items()
    }
    group_verdicts: dict[tuple[str, Any], tuple[bool, float]] = {}
    for key, group in groups.items():
        if all(ob.get("inflows") and ob.get("outflows") for ob in group):
            resolved, _ = bindings_by_diagram[key[0]]
            group_verdicts[key] = _check_group_feasibility(group, components_by_diagram.get(key[0], ()), resolved)

    certs: list[Certificate] = []
    for ob in conservation_obligations:
        diagram, node = str(ob.get("diagram", "")), str(ob.get("node", ""))
        inflows, outflows = tuple(ob.get("inflows", ())), tuple(ob.get("outflows", ()))
        dim_key = _dim_key(ob.get("dimension"))
        resolved, conflicts = bindings_by_diagram[diagram]
        certs.append(
            _judge_balance(
                diagram,
                node,
                inflows,
                outflows,
                str(ob.get("equation", "")),
                resolved,
                conflicts,
                group_verdicts.get((diagram, dim_key)),
                has_bindings=bool(resolved),
            )
        )
    return tuple(certs)


def _judge_balance(
    diagram: str,
    node: str,
    inflows: tuple[str, ...],
    outflows: tuple[str, ...],
    equation: str,
    resolved: Mapping[str, float],
    conflicts: Mapping[str, float],
    group_verdict: tuple[bool, float] | None,
    *,
    has_bindings: bool,
) -> Certificate:
    if not inflows and not outflows:
        return Certificate(True, 0.0, f"proved: trivial conservation balance `{equation}`")
    if inflows and not outflows:
        bound_in = [resolved[p] for p in inflows if p in resolved]
        total = sum(bound_in) if bound_in else 0.0
        residual = float(total) if bound_in and abs(total) > _TOL else float(len(inflows))
        return Certificate(False, residual, f"refuted: unilateral sink `{diagram}.{node}` ({equation})")
    if outflows and not inflows:
        bound_out = [resolved[p] for p in outflows if p in resolved]
        total = sum(bound_out) if bound_out else 0.0
        residual = -float(total) if bound_out and abs(total) > _TOL else -float(len(outflows))
        return Certificate(False, residual, f"refuted: unilateral source `{diagram}.{node}` ({equation})")

    for port in (*inflows, *outflows):
        if port in conflicts:
            diff = float(conflicts[port])
            return Certificate(False, diff, f"refuted: conflicting wired bindings at `{port}` (residual {diff:.6g})")

    if all(p in resolved for p in (*inflows, *outflows)):
        in_sum, out_sum = sum(resolved[p] for p in inflows), sum(resolved[p] for p in outflows)
        residual = in_sum - out_sum
        scale = max(sum(abs(resolved[p]) for p in inflows), sum(abs(resolved[p]) for p in outflows))
        if abs(residual) <= (_TOL * scale if scale > 0.0 else 0.0):
            return Certificate(True, 0.0, f"proved: conservation balance `{equation}` holds numerically")
        return Certificate(False, float(residual), f"refuted: `{equation}` violated (flux residual {residual:.6g})")

    if group_verdict is not None and not group_verdict[0]:
        err = float(group_verdict[1])
        return Certificate(False, err, f"refuted: `{equation}` infeasible under wiring/bindings (residual {err:.6g})")
    if has_bindings:
        return Certificate(True, 0.0, f"structurally feasible (partially bound): `{equation}` is feasible")
    return Certificate(True, 0.0, f"structurally feasible (unbound): `{equation}` is structurally balanced")
