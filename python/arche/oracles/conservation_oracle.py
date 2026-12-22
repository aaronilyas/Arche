"""Discharges diagram conservation obligations via structural balance checks and linear flux verification.
Inputs: conservation obligation `dict`s, optional `.arc` source `str` and flow bindings; outputs: `tuple[Certificate, ...]`."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import linprog

from arche.oracles.sympy_oracle import Certificate

_TOL = 1e-12
_LINE_COMMENT = re.compile(r"//[^\n]*")
_DIAGRAM_HEAD = re.compile(r"\bdiagram\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{")
_WIRE_DECL = re.compile(r"\bwire\s+([^;]+?)\s*->\s*([^;]+?)\s*;")


def _extract_diagram_wires(source: str | None) -> dict[str, list[tuple[list[str], list[str]]]]:
    if not source:
        return {}
    cleaned = _LINE_COMMENT.sub("", source)
    wires_by_diagram: dict[str, list[tuple[list[str], list[str]]]] = {}
    for match in _DIAGRAM_HEAD.finditer(cleaned):
        name = match.group(1)
        if name in wires_by_diagram:
            continue
        body = _brace_body(cleaned, match.end() - 1)
        if body is None:
            continue
        wires = []
        for wire_match in _WIRE_DECL.finditer(body):
            srcs = [p.strip() for p in wire_match.group(1).split(",") if p.strip()]
            dsts = [p.strip() for p in wire_match.group(2).split(",") if p.strip()]
            if srcs and dsts:
                wires.append((srcs, dsts))
        wires_by_diagram[name] = wires
    return wires_by_diagram


def _brace_body(text: str, open_idx: int) -> str | None:
    depth = 0
    for idx in range(open_idx, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : idx]
    return None


def _exclusive_one_to_one(wires: Sequence[tuple[list[str], list[str]]]) -> list[tuple[str, str]]:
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


def _numeric_value(raw: Any) -> float | None:
    if isinstance(raw, Mapping):
        raw = raw.get("value")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw):
        return float(raw)
    return None


def _propagate_bindings(
    diagram: str,
    ports: set[str],
    one_to_one: Sequence[tuple[str, str]],
    system_bindings: Mapping[str, Any] | None,
) -> tuple[dict[str, float], dict[str, float]]:
    all_ports = set(ports)
    adj: dict[str, list[str]] = defaultdict(list)
    for src, dst in one_to_one:
        all_ports.update((src, dst))
        adj[src].append(dst)
        adj[dst].append(src)

    direct: dict[str, float] = {}
    if system_bindings:
        for port in all_ports:
            for key in (f"{diagram}.{port}", port):
                if key in system_bindings:
                    val = _numeric_value(system_bindings[key])
                    if val is not None:
                        direct[port] = val
                        break

    resolved: dict[str, float] = {}
    conflicts: dict[str, float] = {}
    visited: set[str] = set()
    for start in all_ports:
        if start in visited:
            continue
        comp, stack = [], [start]
        visited.add(start)
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for nxt in adj.get(curr, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        bound_vals = [direct[p] for p in comp if p in direct]
        if not bound_vals:
            continue
        lo, hi = min(bound_vals), max(bound_vals)
        scale = max(abs(lo), abs(hi))
        if (hi - lo) > (_TOL * scale if scale > 0.0 else 0.0):
            for p in comp:
                conflicts[p] = hi - lo
        else:
            for p in comp:
                resolved[p] = bound_vals[0]
    return resolved, conflicts


def _check_group_feasibility(
    group: Sequence[Mapping[str, Any]],
    one_to_one: Sequence[tuple[str, str]],
    bindings: Mapping[str, float],
) -> tuple[bool, float]:
    ports: list[str] = []
    seen: set[str] = set()
    for ob in group:
        for p in (*ob.get("inflows", ()), *ob.get("outflows", ())):
            if p not in seen:
                seen.add(p)
                ports.append(p)
    relevant_wires = [(s, d) for s, d in one_to_one if s in seen or d in seen]
    for s, d in relevant_wires:
        for p in (s, d):
            if p not in seen:
                seen.add(p)
                ports.append(p)

    idx = {p: i for i, p in enumerate(ports)}
    n = len(ports)
    rows: list[np.ndarray] = []
    rhs: list[float] = []
    for ob in group:
        row = np.zeros(n, dtype=float)
        for p in ob.get("inflows", ()):
            row[idx[p]] += 1.0
        for p in ob.get("outflows", ()):
            row[idx[p]] -= 1.0
        rows.append(row)
        rhs.append(0.0)
    for s, d in relevant_wires:
        row = np.zeros(n, dtype=float)
        row[idx[s]], row[idx[d]] = 1.0, -1.0
        rows.append(row)
        rhs.append(0.0)
    bound_ports = [p for p in ports if p in bindings]
    for p in bound_ports:
        row = np.zeros(n, dtype=float)
        row[idx[p]] = 1.0
        rows.append(row)
        rhs.append(bindings[p])

    a_mat, b_vec = np.vstack(rows), np.array(rhs, dtype=float)
    if bound_ports:
        sol, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
        err = a_mat @ sol - b_vec
        max_err = float(np.max(np.abs(err))) if err.size else 0.0
        return (False, max_err) if max_err > 1e-9 * max(1.0, float(np.max(np.abs(b_vec)))) else (True, 0.0)

    res = linprog(np.zeros(n, dtype=float), A_eq=a_mat, b_eq=b_vec, bounds=[(1.0, None)] * n, method="highs")
    return (True, 0.0) if res.success else (False, 1.0)


def discharge_conservation(
    conservation_obligations: Sequence[Mapping[str, Any]],
    *,
    source: str | None = None,
    system_bindings: Mapping[str, Any] | None = None,
) -> tuple[Certificate, ...]:
    """Verifies diagram `Conserves` obligations for structural balance, wiring consistency, and flux residuals."""
    if not conservation_obligations:
        return ()
    wires_by_diagram = _extract_diagram_wires(source)
    one_to_one = {name: _exclusive_one_to_one(wires) for name, wires in wires_by_diagram.items()}

    groups: dict[tuple[str, Any], list[Mapping[str, Any]]] = defaultdict(list)
    ports_by_diagram: dict[str, set[str]] = defaultdict(set)
    for ob in conservation_obligations:
        diagram = str(ob.get("diagram", ""))
        dim = ob.get("dimension")
        dim_key = tuple(dim) if isinstance(dim, list) else str(dim)
        groups[(diagram, dim_key)].append(ob)
        ports_by_diagram[diagram].update(ob.get("inflows", ()))
        ports_by_diagram[diagram].update(ob.get("outflows", ()))

    bindings_by_diagram = {
        d: _propagate_bindings(d, ports, one_to_one.get(d, ()), system_bindings)
        for d, ports in ports_by_diagram.items()
    }
    group_verdicts: dict[tuple[str, Any], tuple[bool, float]] = {}
    for key, group in groups.items():
        if all(ob.get("inflows") and ob.get("outflows") for ob in group):
            resolved, _ = bindings_by_diagram[key[0]]
            group_verdicts[key] = _check_group_feasibility(group, one_to_one.get(key[0], ()), resolved)

    certs: list[Certificate] = []
    for ob in conservation_obligations:
        diagram, node = str(ob.get("diagram", "")), str(ob.get("node", ""))
        inflows, outflows = tuple(ob.get("inflows", ())), tuple(ob.get("outflows", ()))
        equation = str(ob.get("equation", ""))
        dim = ob.get("dimension")
        dim_key = tuple(dim) if isinstance(dim, list) else str(dim)
        resolved, conflicts = bindings_by_diagram[diagram]
        certs.append(
            _judge_balance(
                diagram, node, inflows, outflows, equation, resolved, conflicts, group_verdicts.get((diagram, dim_key))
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
    return Certificate(True, 0.0, f"proved: conservation balance `{equation}` is structurally balanced")
