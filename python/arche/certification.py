"""Verification of `.arc` sources combining static checking with parallel SymPy, conservation, and SciPy oracles.
Inputs: source `str` or sequence of `str`s, timeout `float`, optional `max_workers`; outputs: `Certification`s."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche._native import verify, verify_batch
from arche.oracles.conservation_oracle import discharge_conservation
from arche.oracles.scipy_oracle import check_numerical_consistency
from arche.oracles.sympy_oracle import Certificate, discharge_batch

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


def certify(
    source: str,
    timeout: float = 5.0,
    *,
    max_workers: int | None = None,
    system_bindings: Mapping[str, Any] | None = None,
    search_paths: SearchPaths = None,
) -> Certification:
    """Verifies `source` and discharges regime, conservation, and equation-consistency obligations."""
    report = verify(source, search_paths=search_paths)
    if report["status"] == "Rejected":
        return Certification(False, report, (), (), ())
    certificates = discharge_batch(report["obligations"], timeout=timeout, max_workers=max_workers)
    conservation_certs = discharge_conservation(
        report["conservation"], source=source, system_bindings=system_bindings
    )
    consistency_certs = tuple(
        check_numerical_consistency(sys_eq) for sys_eq in report.get("system_equations", ())
    )
    passed = (
        all(c.passed for c in certificates)
        and all(c.passed for c in conservation_certs)
        and all(c.passed for c in consistency_certs)
    )
    return Certification(passed, report, certificates, conservation_certs, consistency_certs)


def certify_batch(
    sources: Sequence[str],
    timeout: float = 5.0,
    max_workers: int | None = None,
    *,
    search_paths: SearchPaths = None,
) -> list[Certification]:
    """Verifies a batch of `.arc` sources in Rust, then discharges all accepted obligations concurrently."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, found {max_workers}")
    if not sources:
        return []

    source_list = list(sources)
    reports = verify_batch(source_list, search_paths=search_paths)
    flat_obligations: list[dict[str, Any]] = []
    slices: list[tuple[int, int] | None] = []
    for report in reports:
        if report["status"] == "Rejected":
            slices.append(None)
            continue
        start = len(flat_obligations)
        flat_obligations.extend(report["obligations"])
        slices.append((start, len(flat_obligations)))

    all_certs = discharge_batch(flat_obligations, timeout=timeout, max_workers=max_workers)
    results: list[Certification] = []
    for src, report, span_slice in zip(source_list, reports, slices):
        if span_slice is None:
            results.append(Certification(False, report, (), (), ()))
            continue
        start, end = span_slice
        certs = all_certs[start:end]
        cons_certs = discharge_conservation(report["conservation"], source=src)
        eq_certs = tuple(
            check_numerical_consistency(sys_eq) for sys_eq in report.get("system_equations", ())
        )
        passed = (
            all(c.passed for c in certs)
            and all(c.passed for c in cons_certs)
            and all(c.passed for c in eq_certs)
        )
        results.append(Certification(passed, report, certs, cons_certs, eq_certs))
    return results
