"""Types of the Rust extension module (`arche._native`).
Inputs: `.arc` source `str`s, search paths, and run inputs; outputs: version `str`, `VerificationReportDict`s, `RunOutcomeDict`s."""

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal, NotRequired, TypedDict

# Integer SI exponent `n`, or reduced rational exponent `[num, den]` when fractional.
DimExp = int | list[int]
Dimension = list[DimExp]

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
    spec_contract: CategoryMetricDict
    derive: CategoryMetricDict

class QuantityDict(TypedDict):
    value: float
    dimension: Dimension

class RelationDict(TypedDict):
    lhs: list[str | dict[str, Any]]
    op: Literal["Lt", "Le", "Gt", "Ge", "Eq", "Ne"]
    rhs: list[str | dict[str, Any]]

ConstraintKind = Literal[
    "Regime",
    "Precondition",
    "Assumption",
    "Ensures",
    "Invariant",
    "DeriveStep",
    "DetailedBalance",
    "StoichiometryUnknown",
]

class OracleObligationDict(TypedDict):
    system: str
    field: str
    regime: str
    unknowns: list[str]
    bindings: dict[str, QuantityDict]
    equations: list[str]
    goal: RelationDict
    assumptions: list[RelationDict]
    kind: ConstraintKind
    span: SpanDict
    regime_span: SpanDict
    function: NotRequired[str]
    derive_step: NotRequired[int]
    body_definitions: NotRequired[list[str]]
    diff_vars: NotRequired[dict[str, str]]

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
    symbolic: dict[str, Dimension | None]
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

class SpecDomainIRDict(TypedDict):
    name: str
    lower_si: float
    upper_si: float
    dimension: Dimension
    lower_text: str
    upper_text: str
    span: SpanDict

class SpecPropertyIRDict(TypedDict):
    spec: str
    domains: list[SpecDomainIRDict]
    assertion: NotRequired[str]
    span: SpanDict

StepStatus = Literal["Proved", "Refuted", "Undecided"]

class CounterexampleDict(TypedDict):
    inputs: dict[str, float]
    clause: str
    actual: NotRequired[float]
    expected: NotRequired[float]
    residual: NotRequired[float]
    reason: str
    span: SpanDict

class DeriveStepReportDict(TypedDict):
    derive_name: str
    step_index: int
    label: str
    text: str
    justification: str
    tier: str
    status: StepStatus
    reason: NotRequired[str]
    counterexample: NotRequired[CounterexampleDict]
    obligation_index: NotRequired[int]
    depends_on: NotRequired[list[int]]
    span: SpanDict

class VerificationReportDict(TypedDict):
    status: Literal["Verified", "Conditional", "Rejected"]
    diagnostics: list[DiagnosticDict]
    metrics: ErrorMetricsDict
    obligations: list[OracleObligationDict]
    conservation: list[dict[str, Any]]
    diagram_wires: list[DiagramWireDict]
    system_equations: list[SystemEquationsDict]
    reaction_networks: list[ReactionNetworkIRDict]
    spec_properties: list[SpecPropertyIRDict]
    derive_steps: list[DeriveStepReportDict]
    counterexamples: list[CounterexampleDict]

class ComplexValueDict(TypedDict):
    re: float
    im: float

RuntimeValueKind = Literal[
    "Scalar", "Vector", "Matrix", "Bool", "Int", "Rat", "Complex", "Tuple", "List", "Struct", "Enum"
]

class RuntimeValueDict(TypedDict):
    kind: RuntimeValueKind
    value: (
        float
        | int
        | bool
        | list[Any]
        | ComplexValueDict
        | dict[str, "RuntimeValueDict"]
    )
    # SI exponents in order m, kg, s, A, K, mol, cd; `None` for non-dimensioned/composite kinds.
    dimension: Dimension | None
    # Present for `Struct` and `Enum` values.
    type: NotRequired[str]
    # Present for `Enum` values.
    variant: NotRequired[str]

class RunOutcomeDict(TypedDict):
    value: RuntimeValueDict | None
    diagnostics: list[DiagnosticDict]

SearchPaths = Sequence[str | os.PathLike[str]] | None

def version() -> str: ...
def verify(source: str, search_paths: SearchPaths = None) -> VerificationReportDict: ...
def verify_batch(sources: list[str], search_paths: SearchPaths = None) -> list[VerificationReportDict]: ...
def verify_against_spec(
    spec_src: str, candidate_src: str, search_paths: SearchPaths = None
) -> VerificationReportDict: ...
def verify_against_spec_batch(
    spec_src: str, candidates: list[str], search_paths: SearchPaths = None
) -> list[VerificationReportDict]: ...
def extract_contract_ir(source: str, target_system: str | None = None) -> dict[str, Any]: ...
def check_contract(
    contract: Mapping[str, Any], candidate_src: str, strict_names: bool = False
) -> list[DiagnosticDict]: ...
def run(
    source: str,
    entry: str,
    inputs: Mapping[str, Any] | None = None,
    search_paths: SearchPaths = None,
    max_steps: int | None = None,
) -> RunOutcomeDict: ...
