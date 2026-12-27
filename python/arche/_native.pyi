"""Types of the Rust extension module (`arche._native`).
Inputs: `.arc` source `str`s, search paths, and run inputs; outputs: version `str`, `VerificationReportDict`s, `RunOutcomeDict`s."""

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict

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

class OriginDict(TypedDict):
    module: str
    span: SpanDict

class DiagnosticDict(TypedDict):
    error: ErrorPayloadDict
    span: SpanDict
    related: SpanDict | None
    severity: float
    # Where in an imported module the error is; `span` is then that of the import.
    origin: NotRequired[OriginDict]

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
    stoichiometry: CategoryMetricDict

class QuantityDict(TypedDict):
    value: float
    dimension: list[int]

class RelationDict(TypedDict):
    lhs: list[str | dict[str, Any]]
    op: Literal["Lt", "Le", "Gt", "Ge", "Eq", "Ne"]
    rhs: list[str | dict[str, Any]]

ConstraintKind = Literal["Regime", "Assumption", "DetailedBalance", "StoichiometryUnknown"]

class SystemConstraintDict(TypedDict):
    text: str
    kind: ConstraintKind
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

class DiagramWireDict(TypedDict):
    diagram: str
    sources: list[str]
    targets: list[str]
    span: SpanDict

class SpeciesIRDict(TypedDict):
    name: str
    formula: dict[str, int] | None
    charge: int | None

class ReactionIRDict(TypedDict):
    name: str
    is_exchange: bool
    reversible: bool
    span: SpanDict

class ReactionNetworkIRDict(TypedDict):
    name: str
    species: list[SpeciesIRDict]
    reactions: list[ReactionIRDict]
    stoichiometry_matrix: list[list[list[int]]]
    internal_cycle_basis: list[list[int]] | None
    span: SpanDict

class VerificationReportDict(TypedDict):
    status: Literal["Verified", "Conditional", "Rejected"]
    diagnostics: list[DiagnosticDict]
    metrics: ErrorMetricsDict
    obligations: list[dict[str, Any]]
    conservation: list[dict[str, Any]]
    diagram_wires: list[DiagramWireDict]
    system_equations: list[SystemEquationsDict]
    reaction_networks: list[ReactionNetworkIRDict]

class RuntimeValueDict(TypedDict):
    kind: Literal["Scalar", "Vector", "Matrix", "Bool"]
    # In SI base units; a matrix is a list of rows.
    value: float | list[float] | list[list[float]] | bool
    # SI exponents in the order m, kg, s, A, K, mol, cd; `None` for a bool.
    dimension: list[int] | None

class RunOutcomeDict(TypedDict):
    # `None` if and only if there are diagnostics.
    value: RuntimeValueDict | None
    diagnostics: list[DiagnosticDict]

# The bundled standard library is always searched after `search_paths`.
SearchPaths = Sequence[str | os.PathLike[str]] | None

def version() -> str: ...
def verify(source: str, search_paths: SearchPaths = None) -> VerificationReportDict: ...
def verify_batch(sources: list[str], search_paths: SearchPaths = None) -> list[VerificationReportDict]: ...
def run(
    source: str,
    entry: str,
    inputs: Mapping[str, Any] | None = None,
    search_paths: SearchPaths = None,
) -> RunOutcomeDict: ...
