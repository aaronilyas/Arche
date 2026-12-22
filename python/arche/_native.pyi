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

class QuantityDict(TypedDict):
    value: float
    dimension: list[int]

class RelationDict(TypedDict):
    lhs: list[str | dict[str, Any]]
    op: Literal["Lt", "Le", "Gt", "Ge", "Eq", "Ne"]
    rhs: list[str | dict[str, Any]]

class SystemConstraintDict(TypedDict):
    text: str
    kind: Literal["Regime", "Assumption"]
    relation: RelationDict
    span: SpanDict

class ParamDefinitionDict(TypedDict):
    name: str
    text: str
    relation: RelationDict

class SystemEquationsDict(TypedDict):
    system: str
    field: str
    bindings: dict[str, QuantityDict]
    symbolic: dict[str, list[int] | None]
    equations: list[str]
    relations: list[RelationDict]
    equation_spans: list[SpanDict]
    constraints: list[SystemConstraintDict]
    definitions: list[ParamDefinitionDict]
    span: SpanDict

class VerificationReportDict(TypedDict):
    status: Literal["Verified", "Conditional", "Rejected"]
    diagnostics: list[DiagnosticDict]
    metrics: ErrorMetricsDict
    obligations: list[dict[str, Any]]
    conservation: list[dict[str, Any]]
    system_equations: list[SystemEquationsDict]

def version() -> str: ...
def verify(source: str) -> VerificationReportDict: ...
def verify_batch(sources: list[str]) -> list[VerificationReportDict]: ...
