"""Manifest loader for declarative JSON scientific verification test cases under `tests/scientific/cases/`.
Inputs: optional domain/subdomain filters and base `Path`; outputs: ordered `tuple[ScientificCase, ...]`."""

from __future__ import annotations

import json
from pathlib import Path

from tests.scientific.schema import EXPECTED_SCOPE, ScientificCase

CASES_DIR = Path(__file__).parent / "cases"


def load_subdomain_cases(domain: str, subdomain: str, *, cases_dir: Path = CASES_DIR) -> tuple[ScientificCase, ...]:
    """Loads all test cases from `<cases_dir>/<domain>/<subdomain>.json`."""
    path = cases_dir / domain / f"{subdomain}.json"
    if not path.is_file():
        return ()
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw["cases"] if isinstance(raw, dict) else raw
    return tuple(ScientificCase.from_dict(entry, domain=domain, subdomain=subdomain) for entry in entries)


def load_domain_cases(domain: str, *, cases_dir: Path = CASES_DIR) -> tuple[ScientificCase, ...]:
    """Loads all test cases across every configured subdomain of `domain`."""
    out: list[ScientificCase] = []
    for subdomain in EXPECTED_SCOPE.get(domain, ()):
        out.extend(load_subdomain_cases(domain, subdomain, cases_dir=cases_dir))
    return tuple(out)


def load_all_cases(*, cases_dir: Path = CASES_DIR) -> tuple[ScientificCase, ...]:
    """Loads all test cases across the entire configured scope in deterministic order."""
    out: list[ScientificCase] = []
    for domain, subdomains in EXPECTED_SCOPE.items():
        for subdomain in subdomains:
            out.extend(load_subdomain_cases(domain, subdomain, cases_dir=cases_dir))
    return tuple(out)
