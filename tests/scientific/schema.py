"""Declarative schema, controlled vocabularies, and structural validation for scientific verification cases.
Inputs: raw JSON `dict` payloads; outputs: validated `ScientificCase` instances and invariant violation lists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

EXPECTED_SCOPE: dict[str, tuple[str, ...]] = {
    "physics": (
        "classical_mechanics",
        "electromagnetism_optics",
        "thermodynamics_kinetics",
        "fluid_continuum",
        "quantum_mechanics",
        "relativity",
        "statistical_mechanics",
    ),
    "chemistry": (
        "chemical_thermodynamics",
        "kinetics_reaction_networks",
        "quantum_computational_chem",
        "electrochemistry_analytical",
        "organic_graph_stoichiometry",
    ),
    "biology": (
        "biophysics_neurophysiology",
        "biochemistry_enzyme_kinetics",
        "systems_metabolic_flux",
        "population_genetics",
        "epidemiology_ecology",
        "molecular_regulatory_states",
    ),
    "engineering": (
        "circuits_lumped_systems",
    ),
}

VALID_AXES = frozenset({
    "VALID_CORE",
    "BOUNDARY_REGIME",
    "ADVERSARIAL_UNSOUND",
    "EQUIVALENCE_INVARIANCE",
})
VALID_TIERS = frozenset({"tier0_instant", "tier1_core", "tier2_deep"})
VALID_STATUSES = frozenset({"active", "frontier"})
VALID_VERDICTS = frozenset({"ACCEPT", "REJECT"})
VALID_CHECK_MODES = frozenset({"static", "certify", "runtime", "simulate"})

VALID_FORMALISMS = frozenset({
    "algebraic_ode",
    "pde_continuum",
    "operator_hilbert",
    "tensor_geometry",
    "reaction_graph",
    "stochastic_discrete",
    "constraint_lp",
    "state_machine",
})

VALID_DIAGNOSTICS = frozenset({
    "unit_mismatch",
    "regime_violation",
    "idealization_violation",
    "conservation_violation",
    "unsatisfiable_assumptions",
    "unsound_inference",
    "domain_singularity",
    "vacuous_proof",
    "stoichiometry_violation",
    "symmetry_or_operator_violation",
    "flux_infeasibility",
    "regulatory_reachability_violation",
})

VALID_PRIMITIVES = frozenset({
    "hilbert_space_operators",
    "tensor_calculus",
    "symbolic_calculus_pde",
    "nonlinear_smt_prover",
    "reaction_stoichiometry",
    "lp_flux_balance",
    "stochastic_probabilistic",
    "process_calculus_model_checking",
})


@dataclass(frozen=True)
class ScientificCase:
    """One canonical verification case conforming to Section 6 of the specification."""

    id: str
    domain: str
    subdomain: str
    axis: str
    tier: str
    status: str
    requires: tuple[str, ...]
    formalism: str
    premises: tuple[str, ...]
    argument_or_model: str
    expected_verdict: str
    expected_diagnostic: str | None
    non_vacuity_note: str
    # Active execution metadata
    check_mode: str = "static"
    system_bindings: dict[str, float] | None = None
    equivalent_variant: str | None = None
    equivalent_bindings: dict[str, float] | None = None
    non_vacuity_perturbation: str | None = None
    perturbation_bindings: dict[str, float] | None = None
    runtime_call: dict[str, Any] | None = None
    equivalent_runtime_call: dict[str, Any] | None = None
    perturbation_runtime_call: dict[str, Any] | None = None
    sim_config: dict[str, Any] | None = None
    perturbation_sim_config: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, domain: str, subdomain: str) -> ScientificCase:
        return cls(
            id=str(data["id"]),
            domain=domain,
            subdomain=subdomain,
            axis=str(data["axis"]),
            tier=str(data["tier"]),
            status=str(data["status"]),
            requires=tuple(str(r) for r in data.get("requires", ())),
            formalism=str(data["formalism"]),
            premises=tuple(str(p) for p in data.get("premises", ())),
            argument_or_model=str(data["argument_or_model"]),
            expected_verdict=str(data["expected_verdict"]),
            expected_diagnostic=None if data.get("expected_diagnostic") is None else str(data["expected_diagnostic"]),
            non_vacuity_note=str(data["non_vacuity_note"]),
            check_mode=str(data.get("check_mode", "static")),
            system_bindings=data.get("system_bindings"),
            equivalent_variant=data.get("equivalent_variant"),
            equivalent_bindings=data.get("equivalent_bindings"),
            non_vacuity_perturbation=data.get("non_vacuity_perturbation"),
            perturbation_bindings=data.get("perturbation_bindings"),
            runtime_call=data.get("runtime_call"),
            equivalent_runtime_call=data.get("equivalent_runtime_call"),
            perturbation_runtime_call=data.get("perturbation_runtime_call"),
            sim_config=data.get("sim_config"),
            perturbation_sim_config=data.get("perturbation_sim_config"),
        )


def validate_case_schema(case: ScientificCase) -> list[str]:
    """Returns a list of schema/invariant violation messages for a single case (empty iff valid)."""
    errors: list[str] = []
    prefix = f"{case.domain}.{case.subdomain}."
    if not case.id.startswith(prefix) or len(case.id) <= len(prefix):
        errors.append(f"{case.id}: id must start with `{prefix}<slug>`")
    if case.axis not in VALID_AXES:
        errors.append(f"{case.id}: invalid axis `{case.axis}`")
    if case.tier not in VALID_TIERS:
        errors.append(f"{case.id}: invalid tier `{case.tier}`")
    if case.status not in VALID_STATUSES:
        errors.append(f"{case.id}: invalid status `{case.status}`")
    if case.formalism not in VALID_FORMALISMS:
        errors.append(f"{case.id}: invalid formalism `{case.formalism}`")
    if case.expected_verdict not in VALID_VERDICTS:
        errors.append(f"{case.id}: invalid expected_verdict `{case.expected_verdict}`")
    if case.status == "active" and case.requires:
        errors.append(f"{case.id}: active case must have empty `requires`")
    if case.status == "frontier" and not case.requires:
        errors.append(f"{case.id}: frontier case must declare non-empty `requires`")
    for prim in case.requires:
        if prim not in VALID_PRIMITIVES:
            errors.append(f"{case.id}: unknown primitive `{prim}` in `requires`")
    if not case.premises:
        errors.append(f"{case.id}: `premises` must be non-empty")
    if not case.argument_or_model.strip():
        errors.append(f"{case.id}: `argument_or_model` must be non-empty")
    if not case.non_vacuity_note.strip():
        errors.append(f"{case.id}: `non_vacuity_note` must be non-empty")
    if case.expected_verdict == "REJECT":
        if case.expected_diagnostic not in VALID_DIAGNOSTICS:
            errors.append(f"{case.id}: REJECT case requires valid `expected_diagnostic`, got `{case.expected_diagnostic}`")
    elif case.expected_diagnostic is not None:
        errors.append(f"{case.id}: ACCEPT case must have `expected_diagnostic: null`")
    if case.axis in ("BOUNDARY_REGIME", "ADVERSARIAL_UNSOUND") and case.expected_verdict != "REJECT":
        errors.append(f"{case.id}: {case.axis} case must expect REJECT")
    if case.axis in ("VALID_CORE", "EQUIVALENCE_INVARIANCE") and case.expected_verdict != "ACCEPT":
        errors.append(f"{case.id}: {case.axis} case must expect ACCEPT")
    if case.status == "active":
        if case.check_mode not in VALID_CHECK_MODES:
            errors.append(f"{case.id}: invalid check_mode `{case.check_mode}`")
        if case.axis == "VALID_CORE" and not any((
            case.non_vacuity_perturbation,
            case.perturbation_bindings is not None,
            case.perturbation_runtime_call is not None,
            case.perturbation_sim_config is not None,
        )):
            errors.append(
                f"{case.id}: active VALID_CORE must provide a non-vacuity perturbation"
            )
        if case.axis == "EQUIVALENCE_INVARIANCE" and not case.equivalent_variant:
            errors.append(f"{case.id}: active EQUIVALENCE_INVARIANCE must provide `equivalent_variant`")
        if case.tier == "tier0_instant" and case.check_mode not in ("static", "runtime"):
            errors.append(f"{case.id}: tier0_instant must use check_mode `static` or `runtime`")
        if case.tier == "tier1_core" and case.check_mode != "certify":
            errors.append(f"{case.id}: tier1_core active case must use check_mode `certify`")
        if case.tier == "tier2_deep" and case.check_mode not in ("simulate", "certify"):
            errors.append(f"{case.id}: tier2_deep must use check_mode `simulate` or `certify`")
        if case.check_mode == "runtime" and case.runtime_call is None:
            errors.append(f"{case.id}: check_mode `runtime` requires `runtime_call`")
        if case.check_mode == "simulate" and case.sim_config is None:
            errors.append(f"{case.id}: check_mode `simulate` requires `sim_config`")
    return errors
