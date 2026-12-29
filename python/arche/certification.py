"""Verification of `.arc` sources combining static checking with parallel SymPy, conservation, and SciPy oracles.
Inputs: source `str` (or optional locked `spec_src`) or sequence of `str`s, timeout `float`, optional `max_workers`; outputs: `Certification`s."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche._native import (
    verify,
    verify_against_spec,
    verify_against_spec_batch,
    verify_batch,
)
from arche.oracles.conservation_oracle import discharge_conservation
from arche.oracles.scipy_oracle import fast_check_consistency
from arche.oracles.sympy_oracle import Certificate, discharge_mixed_batch

SearchPaths = Sequence[str | os.PathLike[str]] | None


@dataclass(frozen=True)
class Certification:
    """The combined verdict of the static checker and the oracles."""

    passed: bool
    report: dict[str, Any]
    # One per entry of `report["obligations"]`, in order; empty if the source is rejected.
    certificates: tuple[Certificate, ...]
    # One per entry of `report["conservation"]`, in order; empty if the source is rejected.
    conservation_certificates: tuple[Certificate, ...] = ()
    # One per entry of `report["system_equations"]`, in order; empty if the source is rejected.
    consistency_certificates: tuple[Certificate, ...] = ()
    # Merged Tier-0/1/2 per-step verdicts corresponding to `report["derive_steps"]`.
    derive_certificates: tuple[dict[str, Any], ...] = ()


def _validate_args(timeout: float, max_workers: int | None) -> None:
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, found {max_workers}")


def _prepare_obligations(
    obligations: Sequence[Mapping[str, Any]],
) -> tuple[list[Certificate | None], list[tuple[int, Mapping[str, Any]]]]:
    """Short-circuits `StoichiometryUnknown` conservatively and queues regime/assumption/ensures/fn-contract obligations."""
    results: list[Certificate | None] = []
    deferred: list[tuple[int, Mapping[str, Any]]] = []
    for idx, ob in enumerate(obligations):
        if ob.get("kind") == "StoichiometryUnknown":
            reason = ob.get("regime") or "stoichiometry decision procedure unavailable"
            results.append(Certificate(False, None, f"undecided: {reason}"))
        else:
            results.append(None)
            deferred.append((idx, ob))
    return results, deferred


def _prepare_consistency(
    sys_eqs: Sequence[Mapping[str, Any]],
) -> tuple[list[Certificate | None], list[tuple[int, Mapping[str, Any]]]]:
    """Evaluates trivial/concrete systems in-process and queues symbolic ones for worker isolation."""
    results: list[Certificate | None] = []
    deferred: list[tuple[int, Mapping[str, Any]]] = []
    for idx, sys_eq in enumerate(sys_eqs):
        fast = fast_check_consistency(sys_eq)
        results.append(fast)
        if fast is None:
            deferred.append((idx, sys_eq))
    return results, deferred


def _merge_derive_steps(
    report: Mapping[str, Any],
    certificates: Sequence[Certificate],
) -> tuple[dict[str, Any], ...]:
    """Merges Tier-2 oracle certificates onto `derive_steps` and propagates earlier step failures to dependents."""
    obs = report.get("obligations", ())
    by_step: dict[tuple[str, int], list[Certificate]] = {}
    for idx, ob in enumerate(obs):
        if ob.get("kind") == "DeriveStep" and isinstance(ob.get("derive_step"), int) and idx < len(certificates):
            by_step.setdefault((str(ob.get("system", "")), ob["derive_step"]), []).append(certificates[idx])

    merged: list[dict[str, Any]] = []
    failed_status: dict[tuple[str, int], str] = {}
    for raw in report.get("derive_steps", ()):
        step = dict(raw)
        dname, sidx = str(step.get("derive_name", "")), int(step.get("step_index", -1))
        ob_idx = step.get("obligation_index")
        if step.get("status") == "Undecided":
            step_certs = by_step.get((dname, sidx), [])
            if not step_certs and isinstance(ob_idx, int) and 0 <= ob_idx < len(certificates):
                step_certs = [certificates[ob_idx]]
            if step_certs:
                if all(c.passed for c in step_certs):
                    step["status"] = "Proved"
                    step["tier"] = "tier2_z3" if any("(z3)" in c.message for c in step_certs) else "tier2_sympy"
                    step["reason"] = step_certs[0].message
                else:
                    bad = next((c for c in step_certs if not c.passed and c.message.startswith(("refuted", "inconsistent"))), None)
                    bad = bad or next(c for c in step_certs if not c.passed)
                    step["status"] = "Refuted" if bad.message.startswith(("refuted", "inconsistent")) else "Undecided"
                    step["tier"] = "tier2_z3" if "(z3)" in bad.message else "tier2_sympy"
                    step["reason"] = bad.message
        deps = step.get("depends_on", ())
        refuted_dep = next((d for d in deps if failed_status.get((dname, d)) == "Refuted"), None)
        undecided_dep = next((d for d in deps if failed_status.get((dname, d)) == "Undecided"), None)
        if refuted_dep is not None and step.get("status") != "Refuted":
            step["status"] = "Refuted"
            step["reason"] = f"invalidated by earlier refuted step #{refuted_dep}"
        elif undecided_dep is not None and step.get("status") == "Proved":
            step["status"] = "Undecided"
            step["reason"] = f"depends on unproved step #{undecided_dep}"
        if step.get("status") in ("Refuted", "Undecided"):
            failed_status[(dname, sidx)] = str(step["status"])
        merged.append(step)
    return tuple(merged)


def _certify_report(
    report: dict[str, Any],
    timeout: float,
    *,
    max_workers: int | None = None,
    system_bindings: Mapping[str, Any] | None = None,
) -> Certification:
    if report["status"] == "Rejected":
        derive_certs = tuple(dict(s) for s in report.get("derive_steps", ()))
        return Certification(False, report, (), (), (), derive_certs)

    ob_slots, deferred_obs = _prepare_obligations(report["obligations"])
    eq_slots, deferred_eqs = _prepare_consistency(report.get("system_equations", ()))
    requests: list[tuple[str, Mapping[str, Any]]] = [
        *[("obligation", ob) for _, ob in deferred_obs],
        *[("consistency", sys_eq) for _, sys_eq in deferred_eqs],
    ]
    dispatched = discharge_mixed_batch(requests, timeout=timeout, max_workers=max_workers)
    for (slot_idx, _), cert in zip(deferred_obs, dispatched[: len(deferred_obs)]):
        ob_slots[slot_idx] = cert
    for (slot_idx, _), cert in zip(deferred_eqs, dispatched[len(deferred_obs) :]):
        eq_slots[slot_idx] = cert
    certificates = tuple(cert for cert in ob_slots if cert is not None)
    consistency_certs = tuple(cert for cert in eq_slots if cert is not None)
    conservation_certs = discharge_conservation(
        report["conservation"],
        diagram_wires=report.get("diagram_wires", ()),
        system_bindings=system_bindings,
    )
    derive_certs = _merge_derive_steps(report, certificates)
    passed = (
        all(c.passed for c in certificates)
        and all(c.passed for c in conservation_certs)
        and all(c.passed for c in consistency_certs)
        and all(s.get("status") == "Proved" for s in derive_certs)
    )
    return Certification(passed, report, certificates, conservation_certs, consistency_certs, derive_certs)


def _certify_reports(
    reports: Sequence[dict[str, Any]],
    timeout: float,
    *,
    max_workers: int | None = None,
) -> list[Certification]:
    flat_requests: list[tuple[str, Mapping[str, Any]]] = []
    plan: list[
        tuple[
            list[Certificate | None],
            list[tuple[int, int]],
            list[Certificate | None],
            list[tuple[int, int]],
        ]
        | None
    ] = []
    for report in reports:
        if report["status"] == "Rejected":
            plan.append(None)
            continue
        ob_slots, deferred_obs = _prepare_obligations(report["obligations"])
        ob_positions: list[tuple[int, int]] = []
        for slot_idx, ob in deferred_obs:
            ob_positions.append((slot_idx, len(flat_requests)))
            flat_requests.append(("obligation", ob))
        eq_slots, deferred_eqs = _prepare_consistency(report.get("system_equations", ()))
        eq_positions: list[tuple[int, int]] = []
        for slot_idx, sys_eq in deferred_eqs:
            eq_positions.append((slot_idx, len(flat_requests)))
            flat_requests.append(("consistency", sys_eq))
        plan.append((ob_slots, ob_positions, eq_slots, eq_positions))

    all_certs = discharge_mixed_batch(flat_requests, timeout=timeout, max_workers=max_workers)
    results: list[Certification] = []
    for report, entry in zip(reports, plan):
        if entry is None:
            derive_certs = tuple(dict(s) for s in report.get("derive_steps", ()))
            results.append(Certification(False, report, (), (), (), derive_certs))
            continue
        ob_slots, ob_positions, eq_slots, eq_positions = entry
        for slot_idx, req_idx in ob_positions:
            ob_slots[slot_idx] = all_certs[req_idx]
        for slot_idx, req_idx in eq_positions:
            eq_slots[slot_idx] = all_certs[req_idx]
        certs = tuple(cert for cert in ob_slots if cert is not None)
        eq_certs = tuple(cert for cert in eq_slots if cert is not None)
        cons_certs = discharge_conservation(
            report["conservation"],
            diagram_wires=report.get("diagram_wires", ()),
        )
        derive_certs = _merge_derive_steps(report, certs)
        passed = (
            all(c.passed for c in certs)
            and all(c.passed for c in cons_certs)
            and all(c.passed for c in eq_certs)
            and all(s.get("status") == "Proved" for s in derive_certs)
        )
        results.append(Certification(passed, report, certs, cons_certs, eq_certs, derive_certs))
    return results


def certify(
    source: str,
    timeout: float = 5.0,
    *,
    max_workers: int | None = None,
    system_bindings: Mapping[str, Any] | None = None,
    search_paths: SearchPaths = None,
) -> Certification:
    """Verifies `source` and discharges regime, conservation, and equation-consistency obligations."""
    _validate_args(timeout, max_workers)
    report = verify(source, search_paths=search_paths)
    return _certify_report(report, timeout, max_workers=max_workers, system_bindings=system_bindings)


def certify_batch(
    sources: Sequence[str],
    timeout: float = 5.0,
    max_workers: int | None = None,
    *,
    search_paths: SearchPaths = None,
) -> list[Certification]:
    """Verifies a batch of `.arc` sources in Rust, then discharges all accepted obligations concurrently."""
    _validate_args(timeout, max_workers)
    if not sources:
        return []
    reports = verify_batch(list(sources), search_paths=search_paths)
    return _certify_reports(reports, timeout, max_workers=max_workers)


def certify_against_spec(
    spec_src: str,
    candidate_src: str,
    timeout: float = 5.0,
    *,
    max_workers: int | None = None,
    system_bindings: Mapping[str, Any] | None = None,
    search_paths: SearchPaths = None,
) -> Certification:
    """Verifies `candidate_src` against immutable `spec_src` and discharges all resulting oracle obligations."""
    _validate_args(timeout, max_workers)
    report = verify_against_spec(spec_src, candidate_src, search_paths=search_paths)
    return _certify_report(report, timeout, max_workers=max_workers, system_bindings=system_bindings)


def certify_against_spec_batch(
    spec_src: str,
    candidates: Sequence[str],
    timeout: float = 5.0,
    max_workers: int | None = None,
    *,
    search_paths: SearchPaths = None,
) -> list[Certification]:
    """Verifies a batch of candidates against immutable `spec_src`, then discharges obligations concurrently."""
    _validate_args(timeout, max_workers)
    if not candidates:
        return []
    reports = verify_against_spec_batch(spec_src, list(candidates), search_paths=search_paths)
    return _certify_reports(reports, timeout, max_workers=max_workers)
