"""Verification of `.arc` source including the obligations that static checking leaves to oracles.
Inputs: source `str`, timeout `float` in seconds per obligation; output: `Certification`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arche._native import verify
from arche.oracles.sympy_oracle import Certificate, discharge


@dataclass(frozen=True)
class Certification:
    """The combined verdict of the static checker and the oracles."""

    passed: bool
    report: dict[str, Any]
    # One per entry of `report["obligations"]`, in order; empty if the source is rejected.
    certificates: tuple[Certificate, ...]


def certify(source: str, timeout: float = 5.0) -> Certification:
    """Verifies `source` and tries to prove each obligation within `timeout` seconds.

    Passes only if nothing is left open. No oracle can discharge conservation claims of diagrams yet, so
    sources that make any never pass.

    A pass is about dimensions, regimes, and wiring. Equations serve as assumptions of the obligations, so a
    contradiction among them goes unnoticed in a system whose regimes are all decided statically.
    """
    report = verify(source)
    if report["status"] == "Rejected":
        return Certification(False, report, ())
    certificates = tuple(discharge(obligation, timeout) for obligation in report["obligations"])
    proven = all(certificate.passed for certificate in certificates)
    return Certification(proven and not report["conservation"], report, certificates)
