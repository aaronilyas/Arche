"""Parametrized pytest runner for all scientific verification cases with tier, domain, subdomain, and status filtering.
Inputs: manifests loaded via `load_all_cases()` and pytest CLI filters; outputs: pass/xfail/skip verdicts per case."""

from __future__ import annotations

import pytest

from tests.scientific.loader import load_all_cases
from tests.scientific.runner import assert_active_case
from tests.scientific.schema import ScientificCase


def _parse_csv(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    parts = {item.strip() for item in raw.split(",") if item.strip()}
    return None if "all" in parts else parts


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "case" not in metafunc.fixturenames:
        return
    cfg = metafunc.config
    allowed_tiers = _parse_csv(cfg.getoption("--tier"))
    tier_raw = cfg.getoption("--tier")
    allowed_domains = _parse_csv(cfg.getoption("--domain"))
    allowed_subdomains = _parse_csv(cfg.getoption("--subdomain"))
    allowed_statuses = _parse_csv(cfg.getoption("--status"))

    params = []
    for case in load_all_cases():
        if allowed_domains is not None and case.domain not in allowed_domains:
            continue
        if allowed_subdomains is not None and case.subdomain not in allowed_subdomains:
            continue
        if allowed_statuses is not None and case.status not in allowed_statuses:
            continue
        if tier_raw is not None and allowed_tiers is not None and case.tier not in allowed_tiers:
            continue

        marks: list[pytest.MarkDecorator] = [getattr(pytest.mark, case.tier)]
        if case.status == "frontier":
            marks.append(pytest.mark.frontier)
        if tier_raw is None and case.tier == "tier2_deep":
            marks.append(pytest.mark.skip(reason="tier2_deep is opt-in (pass --tier tier2_deep or --tier all)"))
        elif case.status == "frontier":
            marks.append(pytest.mark.xfail(reason=f"frontier: requires {', '.join(case.requires)}", run=False))
        params.append(pytest.param(case, id=case.id, marks=marks))

    metafunc.parametrize("case", params)


def test_scientific_case(case: ScientificCase) -> None:
    assert_active_case(case)
