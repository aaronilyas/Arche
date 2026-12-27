"""Pytest CLI options and markers for filtering the Arche scientific verification suite.
Inputs: pytest `Parser` and `Config`; outputs: registered `--tier`, `--domain`, `--subdomain`, `--status` options."""

from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("arche-scientific", "Arche scientific verification suite filters")
    group.addoption(
        "--tier",
        action="store",
        default=None,
        help="Comma-separated latency tiers: tier0_instant, tier1_core, tier2_deep, or all (default: tier0_instant,tier1_core).",
    )
    group.addoption(
        "--domain",
        action="store",
        default=None,
        help="Comma-separated scientific domains: physics, chemistry, biology, engineering.",
    )
    group.addoption(
        "--subdomain",
        action="store",
        default=None,
        help="Comma-separated subdomains (e.g. classical_mechanics, enzyme_kinetics).",
    )
    group.addoption(
        "--status",
        action="store",
        default=None,
        help="Case capability status filter: active, frontier, or all (default: all).",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "tier0_instant: static/structural verification (<2s full suite)")
    config.addinivalue_line("markers", "tier1_core: symbolic/CAS verification (<15s full suite)")
    config.addinivalue_line("markers", "tier2_deep: numerical/simulator/coupled verification (<60s, opt-in)")
    config.addinivalue_line("markers", "frontier: specification awaiting unimplemented engine primitives")
