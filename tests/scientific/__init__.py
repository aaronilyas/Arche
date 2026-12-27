"""Scientific verification test suite package: declarative case schema, manifest loader, and execution harness.
Inputs: JSON case manifests under `tests/scientific/cases/`; outputs: `ScientificCase` objects and verification verdicts."""

from tests.scientific.loader import load_all_cases, load_domain_cases
from tests.scientific.schema import (
    EXPECTED_SCOPE,
    VALID_AXES,
    VALID_CHECK_MODES,
    VALID_DIAGNOSTICS,
    VALID_FORMALISMS,
    VALID_PRIMITIVES,
    VALID_STATUSES,
    VALID_TIERS,
    VALID_VERDICTS,
    ScientificCase,
)

__all__ = [
    "EXPECTED_SCOPE",
    "ScientificCase",
    "VALID_AXES",
    "VALID_CHECK_MODES",
    "VALID_DIAGNOSTICS",
    "VALID_FORMALISMS",
    "VALID_PRIMITIVES",
    "VALID_STATUSES",
    "VALID_TIERS",
    "VALID_VERDICTS",
    "load_all_cases",
    "load_domain_cases",
]
