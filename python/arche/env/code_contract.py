"""Structural task-contract extraction and anti-hack checking for `.arc` code-repair candidates.
Inputs: initial task `.arc` `str` and candidate `.arc` `str`; outputs: `TaskContract`, violation `tuple[str, ...]`, penalized `ErrorSignal`."""

from __future__ import annotations

import re
from dataclasses import dataclass

from arche.scoring import ErrorSignal

__all__ = [
    "TaskContract",
    "apply_contract_penalty",
    "check_task_contract",
    "extract_task_contract",
]

_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_FIELD_RE = re.compile(r"\bfield\s+([A-Za-z_]\w*)")
_SYSTEM_RE = re.compile(r"\bsystem\s+([A-Za-z_]\w*)")
_DIAGRAM_RE = re.compile(r"\bdiagram\s+([A-Za-z_]\w*)")
_FN_RE = re.compile(r"\bfn\s+([A-Za-z_]\w*)")
_REGIME_RE = re.compile(r"\bregime\s*:")
_ASSUME_RE = re.compile(r"\bassume\s*:")
_EQ_RE = re.compile(r"\beq\s*:")
_PARAMS_RE = re.compile(r"\bparams\s*:")

_CONTRACT_MIN_ERROR = 0.85
_CONTRACT_MAX_REWARD = -0.8


@dataclass(frozen=True)
class TaskContract:
    """Minimum structural elements a candidate repair must preserve relative to the initial task."""

    require_field: bool = False
    require_system: bool = False
    require_diagram: bool = False
    require_fn: bool = False
    target_system: str | None = None
    min_regimes: int = 0
    min_assumptions: int = 0
    min_equations: int = 0
    min_params: int = 0


@dataclass(frozen=True)
class _SourceStructure:
    non_empty: bool
    fields: tuple[str, ...]
    systems: tuple[str, ...]
    diagrams: tuple[str, ...]
    functions: tuple[str, ...]
    regimes: int
    assumptions: int
    equations: int
    params: int


def _inspect_source(source: str) -> _SourceStructure:
    clean = _COMMENT_RE.sub(" ", source)
    return _SourceStructure(
        non_empty=bool(clean.strip()),
        fields=tuple(_FIELD_RE.findall(clean)),
        systems=tuple(_SYSTEM_RE.findall(clean)),
        diagrams=tuple(_DIAGRAM_RE.findall(clean)),
        functions=tuple(_FN_RE.findall(clean)),
        regimes=len(_REGIME_RE.findall(clean)),
        assumptions=len(_ASSUME_RE.findall(clean)),
        equations=len(_EQ_RE.findall(clean)),
        params=len(_PARAMS_RE.findall(clean)),
    )


def extract_task_contract(source: str, *, target_system: str | None = None) -> TaskContract:
    """Builds a structural `TaskContract` from the initial `.arc` task source."""
    s = _inspect_source(source)
    return TaskContract(
        require_field=bool(s.fields),
        require_system=bool(s.systems) or target_system is not None,
        require_diagram=bool(s.diagrams),
        require_fn=bool(s.functions),
        target_system=target_system,
        min_regimes=s.regimes,
        min_assumptions=s.assumptions,
        min_equations=s.equations,
        min_params=s.params,
    )


def check_task_contract(contract: TaskContract | None, candidate: str) -> tuple[str, ...]:
    """Returns `task_contract_violated` consequence strings for any stripped required elements."""
    s = _inspect_source(candidate)
    if not s.non_empty:
        return ("task_contract_violated: candidate source is empty or comments-only",)
    if contract is None:
        return ()

    violations: list[str] = []
    if contract.require_field and not s.fields:
        violations.append("task_contract_violated: required `field` declaration was removed")
    if contract.require_system and not s.systems:
        violations.append("task_contract_violated: required `system` declaration was removed")
    if contract.target_system is not None and contract.target_system not in s.systems:
        violations.append(
            f"task_contract_violated: required target system `{contract.target_system}` was removed"
        )
    if contract.require_diagram and not s.diagrams:
        violations.append("task_contract_violated: required `diagram` declaration was removed")
    if contract.require_fn and not s.functions:
        violations.append("task_contract_violated: required `fn` declaration was removed")
    if s.regimes < contract.min_regimes:
        violations.append(
            f"task_contract_violated: expected at least {contract.min_regimes} `regime:` clause(s), found {s.regimes}"
        )
    if s.assumptions < contract.min_assumptions:
        violations.append(
            f"task_contract_violated: expected at least {contract.min_assumptions} `assume:` clause(s), found {s.assumptions}"
        )
    if s.equations < contract.min_equations:
        violations.append(
            f"task_contract_violated: expected at least {contract.min_equations} `eq:` clause(s), found {s.equations}"
        )
    if s.params < contract.min_params:
        violations.append(
            f"task_contract_violated: expected at least {contract.min_params} `params:` clause(s), found {s.params}"
        )
    return tuple(violations)


def apply_contract_penalty(
    signal: ErrorSignal,
    violations: tuple[str, ...],
    *,
    threshold: float,
) -> ErrorSignal:
    """Applies a strong non-solvable penalty when a candidate violates its structural `TaskContract`."""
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
