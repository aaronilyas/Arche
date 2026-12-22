"""Types of the Rust extension module (`arche._native`).
Inputs: `.arc` source `str`s; outputs: version `str`, serialised `VerificationReportDict`s."""

from typing import Any, Literal, TypedDict

class PositionDict(TypedDict):
    offset: int
    line: int
    column: int

class SpanDict(TypedDict):
    start: PositionDict
    end: PositionDict

class ErrorPayloadDict(TypedDict):
    schema_version: str
    code: str
    kind: str
    message: str
    details: dict[str, Any]

class DiagnosticDict(TypedDict):
    error: ErrorPayloadDict
    span: SpanDict
    related: SpanDict | None
    severity: float

class CategoryMetricDict(TypedDict):
    count: int
    severity: float

class ErrorMetricsDict(TypedDict):
    total_severity: float
    syntax: CategoryMetricDict
    dimension: CategoryMetricDict
    regime: CategoryMetricDict
    idealization: CategoryMetricDict
    diagram: CategoryMetricDict
    name: CategoryMetricDict
    expression: CategoryMetricDict

class VerificationReportDict(TypedDict):
    status: Literal["Verified", "Conditional", "Rejected"]
    diagnostics: list[DiagnosticDict]
    metrics: ErrorMetricsDict
    obligations: list[dict[str, Any]]
    conservation: list[dict[str, Any]]
    system_equations: list[dict[str, Any]]

def version() -> str: ...
def verify(source: str) -> VerificationReportDict: ...
def verify_batch(sources: list[str]) -> list[VerificationReportDict]: ...
