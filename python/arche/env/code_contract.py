"""AST-backed task-contract extraction and anti-hack checking for `.arc` code-repair candidates.
Inputs: initial task `.arc` `str`, optional locked `spec_source`, and candidate `.arc` `str`; outputs: `TaskContract`, `E0017` diagnostics, violations, `ErrorSignal`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche._native import check_contract, extract_contract_ir, verify_against_spec
from arche.certification import SearchPaths
from arche.scoring import ErrorSignal

__all__ = [
    "TaskContract",
    "apply_contract_penalty",
    "check_task_contract",
    "check_task_contract_diagnostics",
    "extract_task_contract",
    "format_contract_violations",
]

_CONTRACT_MIN_ERROR = 0.85
_CONTRACT_MAX_REWARD = -0.8
_EMPTY_CONTRACT_IR: dict[str, Any] = {
    "fields": [],
    "systems": [],
    "diagrams": [],
    "functions": [],
    "networks": [],
}


@dataclass(frozen=True)
class TaskContract:
    """AST-extracted structural `ContractIR` or locked `spec_source` a candidate repair must preserve."""

    contract_ir: dict[str, Any]
    target_system: str | None = None
    spec_source: str | None = None
    strict_names: bool = False

    @property
    def require_field(self) -> bool:
        return bool(self.contract_ir.get("fields"))

    @property
    def require_system(self) -> bool:
        return bool(self.contract_ir.get("systems")) or self.target_system is not None

    @property
    def require_diagram(self) -> bool:
        return bool(self.contract_ir.get("diagrams"))

    @property
    def require_fn(self) -> bool:
        return bool(self.contract_ir.get("functions"))

    @property
    def min_regimes(self) -> int:
        return len(self.contract_ir.get("regimes", ()))

    @property
    def min_assumptions(self) -> int:
        return len(self.contract_ir.get("assumptions", ()))

    @property
    def min_equations(self) -> int:
        return len(self.contract_ir.get("equations", ()))

    @property
    def min_params(self) -> int:
        return int(self.contract_ir.get("min_params", 0))


def extract_task_contract(
    source: str,
    *,
    target_system: str | None = None,
    spec_source: str | None = None,
    strict_names: bool = False,
) -> TaskContract:
    """Builds an AST-backed `TaskContract` from the initial `.arc` source and optional locked `spec_source`."""
    ir = dict(_EMPTY_CONTRACT_IR) if spec_source is not None else extract_contract_ir(source, target_system)
    return TaskContract(
        contract_ir=ir,
        target_system=target_system,
        spec_source=spec_source,
        strict_names=strict_names,
    )


def _is_contract_diagnostic(diag: Mapping[str, Any]) -> bool:
    error = diag.get("error", {})
    if not isinstance(error, Mapping):
        return False
    return error.get("code") == "E0017" or error.get("kind") == "SpecContractViolated"


def format_contract_violations(diagnostics: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Converts `E0017` (`SpecContractViolated`) diagnostics into `task_contract_violated:` strings."""
    violations: list[str] = []
    for diag in diagnostics:
        if not _is_contract_diagnostic(diag):
            continue
        error = diag.get("error", {})
        details = error.get("details", {}) if isinstance(error, Mapping) else {}
        reason = details.get("reason") if isinstance(details, Mapping) else None
        text = str(reason or (error.get("message") if isinstance(error, Mapping) else None) or "spec contract violated")
        violations.append(f"task_contract_violated: {text}")
    return tuple(violations)


def check_task_contract_diagnostics(
    contract: TaskContract | None,
    candidate: str,
    *,
    search_paths: SearchPaths = None,
) -> list[dict[str, Any]]:
    """Returns raw `E0017` `DiagnosticDict`s for any structural or locked-spec contract violations."""
    if contract is None:
        return list(check_contract(_EMPTY_CONTRACT_IR, candidate, False))
    if contract.spec_source is not None:
        report = verify_against_spec(contract.spec_source, candidate, search_paths=search_paths)
        return [dict(d) for d in report.get("diagnostics", ()) if _is_contract_diagnostic(d)]
    return list(check_contract(contract.contract_ir, candidate, contract.strict_names))


def check_task_contract(
    contract: TaskContract | None,
    candidate: str,
    *,
    search_paths: SearchPaths = None,
) -> tuple[str, ...]:
    """Returns `task_contract_violated:` consequence strings for any stripped or altered contract elements."""
    return format_contract_violations(
        check_task_contract_diagnostics(contract, candidate, search_paths=search_paths)
    )


def apply_contract_penalty(
    signal: ErrorSignal,
    violations: tuple[str, ...],
    *,
    threshold: float,
) -> ErrorSignal:
    """Applies a strong non-solvable penalty when a candidate violates its structural or locked `TaskContract`."""
    if not violations:
        return signal
    total_error = max(signal.total_error, _CONTRACT_MIN_ERROR)
    reward = min(signal.reward, _CONTRACT_MAX_REWARD)
    should_update = total_error >= threshold
    return ErrorSignal(
        total_error=total_error,
        reward=reward,
        breakdown=dict(signal.breakdown),
        span_penalties=signal.span_penalties,
        should_update=should_update,
        update_scale=total_error if should_update else 0.0,
    )
