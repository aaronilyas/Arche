"""Meta-tests enforcing Declarative Invariants A, B, C, D and schema compliance across all 19 subdomains.
Inputs: all JSON case manifests in `tests/scientific/cases/`; outputs: assertions on cardinality, axes, and file caps."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tests.scientific.loader import CASES_DIR, load_all_cases, load_subdomain_cases
from tests.scientific.schema import EXPECTED_SCOPE, VALID_AXES, validate_case_schema

SCIENTIFIC_DIR = Path(__file__).parent


@pytest.mark.tier0_instant
def test_scope_cardinality_and_five_axis_coverage() -> None:
    """Invariants A & B: every configured subdomain has 4-6 cases covering all 4 axes + exact REJECT diagnostics."""
    for domain, subdomains in EXPECTED_SCOPE.items():
        for subdomain in subdomains:
            cases = load_subdomain_cases(domain, subdomain)
            assert 4 <= len(cases) <= 6, (
                f"{domain}.{subdomain}: expected 4..6 cases (Invariant A), found {len(cases)}"
            )
            axes = {c.axis for c in cases}
            missing_axes = VALID_AXES - axes
            assert not missing_axes, f"{domain}.{subdomain}: missing axes {sorted(missing_axes)}"
            reject_cases = [c for c in cases if c.expected_verdict == "REJECT"]
            assert len(reject_cases) >= 2, f"{domain}.{subdomain}: expected >=2 REJECT cases"
            assert all(c.expected_diagnostic is not None for c in reject_cases)


@pytest.mark.tier0_instant
def test_case_schema_uniqueness_and_tier_assignment() -> None:
    """Section 6 & Invariant D: unique IDs, valid metadata, honest active/frontier split, valid tier assignments."""
    all_cases = load_all_cases()
    assert len(all_cases) >= 76, f"expected >= 76 cases across 19 subdomains, found {len(all_cases)}"

    ids = [c.id for c in all_cases]
    dupes = [cid for cid, count in Counter(ids).items() if count > 1]
    assert not dupes, f"duplicate case IDs: {dupes}"

    violations: list[str] = []
    for case in all_cases:
        violations.extend(validate_case_schema(case))
    assert not violations, "Schema violations:\n" + "\n".join(violations)

    tiers = {c.tier for c in all_cases}
    assert {"tier0_instant", "tier1_core", "tier2_deep"} <= tiers, f"all 3 tiers must be populated, got {tiers}"


@pytest.mark.tier0_instant
def test_no_orphan_manifests_and_file_size_cap() -> None:
    """Verifies only configured subdomains exist and every Python module under tests/scientific/ is <= 300 lines."""
    expected_paths = {
        CASES_DIR / domain / f"{subdomain}.json"
        for domain, subdomains in EXPECTED_SCOPE.items()
        for subdomain in subdomains
    }
    actual_paths = set(CASES_DIR.glob("*/*.json"))
    assert actual_paths == expected_paths, (
        f"manifest mismatch: extra={actual_paths - expected_paths}, missing={expected_paths - actual_paths}"
    )

    for py_file in SCIENTIFIC_DIR.glob("*.py"):
        lines = py_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 300, f"{py_file.name} exceeds 300-line cap ({len(lines)} lines)"
