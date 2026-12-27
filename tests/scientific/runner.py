"""Execution engine for active scientific verification cases with exact diagnostic localization and non-vacuity checks.
Inputs: `ScientificCase`; outputs: `ExecutionResult` and assertion helpers enforcing Invariants B, C, and D."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import arche
from arche.oracles.conservation_oracle import discharge_conservation
from arche.oracles.scipy_oracle import fast_check_consistency
from tests.scientific.schema import ScientificCase

_ACCIDENTAL_CODES = frozenset({"E0001", "E0007", "E0008", "E0012"})
_UNIT_TYPE_CODES = frozenset({"E0002", "E0005", "E0013"})
_NON_REFUTATION_CATS = frozenset({"timeout", "undecided", "undetermined", "missing_observable", "value_mismatch"})


@dataclass(frozen=True)
class ExecutionResult:
    """Structured outcome of executing one `.arc` source under a case's `check_mode`."""

    accepted: bool
    engine_rejected: bool
    categories: frozenset[str]
    error_codes: frozenset[str]
    summary: str
    observable: float | None = None
    dimension: tuple[int, ...] | None = None


def _classify_static_code(code: str) -> str | None:
    if code in _UNIT_TYPE_CODES:
        return "unit_mismatch"
    return {
        "E0004": "regime_violation",
        "E0011": "idealization_violation",
        "E0009": "domain_singularity",
        "E0014": "domain_singularity",
        "E0015": "stoichiometry_violation",
        "E0016": "unsound_inference",
    }.get(code)


def _format_diags(diagnostics: list[dict[str, Any]]) -> str:
    return "; ".join(f"[{d['error']['code']}] {d['error']['message']}" for d in diagnostics)


def _run_static(source: str, bindings: dict[str, float] | None) -> ExecutionResult:
    report = arche.verify(source)
    codes = {d["error"]["code"] for d in report["diagnostics"]}
    cats = {c for code in codes if (c := _classify_static_code(code)) is not None}
    if report["status"] == "Rejected":
        return ExecutionResult(False, True, frozenset(cats), frozenset(codes), _format_diags(report["diagnostics"]))

    if report["conservation"]:
        certs = discharge_conservation(
            report["conservation"],
            diagram_wires=report.get("diagram_wires", ()),
            system_bindings=bindings,
        )
        failed = [c for c in certs if not c.passed]
        if failed:
            cats.add("conservation_violation")
            return ExecutionResult(False, True, frozenset(cats), frozenset(codes), "; ".join(c.message for c in failed))

    for sys_eq in report.get("system_equations", ()):
        fast = fast_check_consistency(sys_eq)
        if fast is not None and not fast.passed:
            cats.add("domain_singularity" if "undefined" in fast.message else "unsatisfiable_assumptions")
            return ExecutionResult(False, True, frozenset(cats), frozenset(codes), fast.message)

    if report["obligations"]:
        return ExecutionResult(
            False,
            False,
            frozenset({"undecided"}),
            frozenset(codes),
            f"{len(report['obligations'])} symbolic obligation(s) require tier1_core `certify`",
        )

    return ExecutionResult(True, False, frozenset(), frozenset(codes), f"static={report['status']}")


def _run_certify(source: str, bindings: dict[str, float] | None, *, timeout: float = 5.0) -> ExecutionResult:
    cert = arche.certify(source, timeout=timeout, system_bindings=bindings)
    report = cert.report
    codes = {d["error"]["code"] for d in report["diagnostics"]}
    cats: set[str] = set()
    messages: list[str] = []

    for diag in report["diagnostics"]:
        code = diag["error"]["code"]
        messages.append(f"[{code}] {diag['error']['message']}")
        if (cat := _classify_static_code(code)) is not None:
            cats.add(cat)

    for ob, c in zip(report.get("obligations", ()), cert.certificates):
        if c.passed:
            continue
        messages.append(c.message)
        if c.message.startswith("inconsistent assumptions"):
            cats.update(("vacuous_proof", "unsatisfiable_assumptions"))
        elif c.message.startswith("timeout:"):
            cats.add("timeout")
        elif c.message.startswith(("undecided:", "crashed:")):
            cats.add("undecided")
        elif c.message.startswith("refuted:"):
            if "fails for" in c.message or ob.get("kind") == "DetailedBalance":
                cats.add("unsound_inference")
            else:
                cats.add("idealization_violation" if ob.get("kind") == "Assumption" else "regime_violation")

    for c in cert.conservation_certificates:
        if not c.passed:
            messages.append(c.message)
            cats.add("conservation_violation")

    for c in cert.consistency_certificates:
        if not c.passed:
            messages.append(c.message)
            if c.message.startswith("timeout:"):
                cats.add("timeout")
            elif c.message.startswith(("undecided:", "crashed:")):
                cats.add("undecided")
            elif c.message.startswith("refuted:"):
                if "undefined" in c.message or "division by zero" in c.message:
                    cats.add("domain_singularity")
                cats.add("unsatisfiable_assumptions")

    engine_rejected = not cert.passed and not (cats <= _NON_REFUTATION_CATS)
    return ExecutionResult(cert.passed, engine_rejected, frozenset(cats), frozenset(codes), "; ".join(messages) or "certified")


def _run_runtime(source: str, runtime_call: dict[str, Any]) -> ExecutionResult:
    outcome = arche.run(source, str(runtime_call["entry"]), runtime_call.get("inputs", {}))
    codes = {d["error"]["code"] for d in outcome["diagnostics"]}
    cats = {c for code in codes if (c := _classify_static_code(code)) is not None}
    if outcome["value"] is None or outcome["diagnostics"]:
        return ExecutionResult(False, True, frozenset(cats), frozenset(codes), _format_diags(outcome["diagnostics"]))

    val = outcome["value"]
    raw_val = val["value"]
    observable = float(raw_val) if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) else None
    dim = tuple(val["dimension"]) if val["dimension"] is not None else None
    expected = runtime_call.get("expected_value")
    if expected is not None:
        if observable is None:
            return ExecutionResult(False, False, frozenset({"missing_observable"}), frozenset(codes), "non-scalar runtime return")
        rtol, atol = float(runtime_call.get("rtol", 1e-6)), float(runtime_call.get("atol", 1e-9))
        if not math.isclose(observable, float(expected), rel_tol=rtol, abs_tol=atol):
            return ExecutionResult(False, False, frozenset({"value_mismatch"}), frozenset(codes), f"runtime value {observable} != expected {expected}", observable, dim)
    return ExecutionResult(True, False, frozenset(), frozenset(codes), f"value={observable}", observable, dim)


_CONSEQUENCE_MAP = {
    "regime_violated": "regime_violation",
    "assumption_violated": "idealization_violation",
    "conservation_violated": "conservation_violation",
    "equation_violated": "unsound_inference",
    "non_finite": "domain_singularity",
    "step_inaccurate": "domain_singularity",
}


def _run_simulate(source: str, sim_config: dict[str, Any]) -> ExecutionResult:
    report = arche.verify(source)
    codes = {d["error"]["code"] for d in report["diagnostics"]}
    if codes & (_ACCIDENTAL_CODES | _UNIT_TYPE_CODES | {"E0009", "E0014"}):
        cats = {c for code in codes if (c := _classify_static_code(code)) is not None}
        return ExecutionResult(False, True, frozenset(cats), frozenset(codes), _format_diags(report["diagnostics"]))

    sim = arche.SystemSimulator.from_source(source, system=sim_config.get("system"))
    results = sim.rollout(
        dict(sim_config.get("state", {})), int(sim_config.get("steps", 1)),
        dt=float(sim_config.get("dt", 0.1)), controls_seq=sim_config.get("controls"), method=str(sim_config.get("method", "rk4")),
    )
    cats: set[str] = set()
    consequences: list[str] = []
    for res in results:
        for item in res.consequences:
            consequences.append(item)
            prefix = item.split(":", 1)[0]
            if prefix in _CONSEQUENCE_MAP:
                cats.add(_CONSEQUENCE_MAP[prefix])
            elif prefix.endswith("_undetermined"):
                cats.add("undetermined")

    engine_rejected = (not all(r.valid for r in results)) or bool(cats - _NON_REFUTATION_CATS)
    last, target_key = results[-1], sim_config.get("observable_key")
    observable = None if target_key is None else last.next_state.get(target_key, last.derived.get(target_key))
    expected = sim_config.get("expected_value")
    if expected is not None:
        if observable is None:
            cats.add("missing_observable")
            consequences.append(f"observable `{target_key}` missing from simulation output")
        elif not math.isclose(float(observable), float(expected), rel_tol=float(sim_config.get("rtol", 1e-3)), abs_tol=float(sim_config.get("atol", 1e-6))):
            cats.add("value_mismatch")
            consequences.append(f"observable {target_key}={observable} != expected {expected}")

    accepted = (not engine_rejected) and not cats
    return ExecutionResult(accepted, engine_rejected, frozenset(cats), frozenset(codes), "; ".join(consequences) or "simulated", observable=observable)


def _execute_one(
    case: ScientificCase,
    source: str,
    bindings: dict[str, float] | None,
    *,
    runtime_call: dict[str, Any] | None = None,
    sim_config: dict[str, Any] | None = None,
) -> ExecutionResult:
    if case.check_mode == "static":
        return _run_static(source, bindings)
    if case.check_mode == "certify":
        return _run_certify(source, bindings)
    if case.check_mode == "runtime":
        call = runtime_call if runtime_call is not None else case.runtime_call
        assert call is not None, f"{case.id}: runtime check_mode requires runtime_call"
        return _run_runtime(source, call)
    if case.check_mode == "simulate":
        cfg = sim_config if sim_config is not None else case.sim_config
        assert cfg is not None, f"{case.id}: simulate check_mode requires sim_config"
        return _run_simulate(source, cfg)
    raise ValueError(f"unsupported check_mode: {case.check_mode}")


def assert_active_case(case: ScientificCase) -> None:
    """Executes an active case and asserts verdict, failure fidelity, equivalence, and non-vacuity."""
    primary = _execute_one(case, case.argument_or_model, case.system_bindings)

    if case.expected_verdict == "ACCEPT":
        assert primary.accepted, f"{case.id}: expected ACCEPT, got REJECT ({primary.summary})"
        if case.axis == "VALID_CORE":
            pert_src = case.non_vacuity_perturbation or case.argument_or_model
            pert_bind = case.perturbation_bindings if case.perturbation_bindings is not None else case.system_bindings
            pert = _execute_one(
                case,
                pert_src,
                pert_bind,
                runtime_call=case.perturbation_runtime_call,
                sim_config=case.perturbation_sim_config,
            )
            assert not pert.accepted and pert.engine_rejected, (
                f"{case.id}: non-vacuity perturbation must be rejected by Arche itself, got ({pert.summary})"
            )
            assert not (pert.error_codes & (_ACCIDENTAL_CODES | _UNIT_TYPE_CODES)), (
                f"{case.id}: perturbation failed due to accidental syntax/unit error {pert.error_codes}: {pert.summary}"
            )
            assert not (pert.categories & {"timeout", "undecided", "undetermined"}), (
                f"{case.id}: perturbation timed out or was undecided ({pert.summary})"
            )
        if case.axis == "EQUIVALENCE_INVARIANCE":
            assert case.equivalent_variant is not None
            eq_bind = case.equivalent_bindings if case.equivalent_bindings is not None else case.system_bindings
            if case.check_mode == "static" and case.equivalent_bindings is not None and eq_bind != case.system_bindings:
                raise AssertionError(f"{case.id}: static diagram rescaling with raw bindings is vacuous; use runtime/certify")
            variant = _execute_one(
                case,
                case.equivalent_variant,
                eq_bind,
                runtime_call=case.equivalent_runtime_call,
            )
            assert variant.accepted, f"{case.id}: equivalent variant unexpectedly REJECTED ({variant.summary})"
            if primary.observable is not None and variant.observable is not None:
                assert math.isclose(primary.observable, variant.observable, rel_tol=1e-5, abs_tol=1e-9), (
                    f"{case.id}: equivalent variant value {variant.observable} != primary {primary.observable}"
                )
            if primary.dimension is not None and variant.dimension is not None:
                assert primary.dimension == variant.dimension, (
                    f"{case.id}: equivalent variant dimension {variant.dimension} != primary {primary.dimension}"
                )
        return

    assert not primary.accepted and primary.engine_rejected, (
        f"{case.id}: expected REJECT ({case.expected_diagnostic}), got ({primary.summary})"
    )
    assert not (primary.error_codes & _ACCIDENTAL_CODES), (
        f"{case.id}: REJECT failed for accidental syntax/name error {primary.error_codes}: {primary.summary}"
    )
    if case.axis == "ADVERSARIAL_UNSOUND":
        assert not (primary.error_codes & _UNIT_TYPE_CODES), (
            f"{case.id}: ADVERSARIAL_UNSOUND must be dimensionally consistent, got {primary.error_codes}: {primary.summary}"
        )
    assert case.expected_diagnostic in primary.categories, (
        f"{case.id}: expected diagnostic `{case.expected_diagnostic}`, got {sorted(primary.categories)} ({primary.summary})"
    )
