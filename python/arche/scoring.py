"""Deterministic error-scoring and tiered RL rewards for Arche static and oracle verification reports.
Inputs: verification report `dict` and regime/conservation/consistency `Certificate`s; outputs: `ErrorSignal`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche.oracles.sympy_oracle import Certificate
from arche.scoring_spans import (
    SpanPenalty,
    byte_spans_to_char_spans,
    extract_offsets,
    project_spans_to_tokens,
)

__all__ = [
    "CATEGORIES",
    "DEFAULT_WEIGHTS",
    "ErrorSignal",
    "SpanPenalty",
    "byte_spans_to_char_spans",
    "project_spans_to_tokens",
    "score_verification",
]

CATEGORIES: tuple[str, ...] = (
    "spec_contract",
    "syntax",
    "units",
    "derive",
    "regime",
    "idealization",
    "diagram",
    "oracle",
    "conservation",
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "spec_contract": 1.0,
    "syntax": 1.0,
    "units": 0.85,
    "diagram": 0.80,
    "derive": 0.75,
    "regime": 0.65,
    "idealization": 0.30,
    "oracle": 0.50,
    "conservation": 0.40,
}

# Mapping of Arche compiler error codes E0001-E0018 to tiered scoring categories.
_CATEGORY_BY_CODE_OR_KIND: dict[str, str] = {
    "E0001": "syntax", "SyntaxError": "syntax", "E0002": "units", "UnitMismatch": "units",
    "E0003": "units", "TraitMissing": "units", "E0004": "regime", "RegimeViolated": "regime",
    "E0005": "diagram", "DiagramPortMismatch": "diagram", "E0006": "oracle", "OracleFailed": "oracle",
    "E0007": "units", "UnresolvedName": "units", "E0008": "units", "DuplicateDefinition": "units",
    "E0009": "units", "InvalidExpression": "units", "E0010": "diagram", "DiagramPortDangling": "diagram",
    "E0011": "idealization", "IdealizationViolated": "idealization", "E0012": "units", "ImportFailed": "units",
    "E0013": "units", "TypeMismatch": "units", "E0014": "units", "RuntimeFailed": "units",
    "E0015": "conservation", "StoichiometryViolated": "conservation",
    "E0016": "regime", "DetailedBalanceViolated": "regime",
    "E0017": "spec_contract", "SpecContractViolated": "spec_contract",
    "E0018": "derive", "DeriveStepFailed": "derive",
}

_METRICS_CATEGORY_MAP: tuple[tuple[str, str], ...] = (
    ("spec_contract", "spec_contract"), ("syntax", "syntax"), ("dimension", "units"),
    ("name", "units"), ("expression", "units"), ("diagram", "diagram"),
    ("derive", "derive"), ("regime", "regime"), ("idealization", "idealization"),
    ("stoichiometry", "conservation"),
)


@dataclass(frozen=True)
class ErrorSignal:
    """Quantitative loss, tiered RL reward, per-category breakdown, and span-level credit assignment."""

    total_error: float
    reward: float
    breakdown: dict[str, float]
    span_penalties: tuple[SpanPenalty, ...]
    should_update: bool
    update_scale: float


def _saturate(value: float) -> float:
    if value <= 0.0:
        return 0.0
    return 1.0 if not math.isfinite(value) else value / (1.0 + value)


def _resolve_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    resolved = dict(DEFAULT_WEIGHTS)
    if weights is None:
        return resolved
    for key, value in weights.items():
        if key not in resolved:
            raise ValueError(f"unknown error category `{key}`; expected one of {CATEGORIES}")
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"weight for `{key}` must be finite and non-negative, got {value}")
        resolved[key] = float(value)
    return resolved


def _diagnostic_severity(diagnostic: Mapping[str, Any]) -> float:
    raw = diagnostic.get("severity")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and math.isfinite(raw) and raw > 0.0:
        return float(raw)
    error = diagnostic.get("error", {})
    details = error.get("details", {}) if isinstance(error, Mapping) else {}
    if isinstance(details, Mapping):
        for key in ("distance", "imbalance"):
            val = details.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val >= 0:
                return 1.0 + math.log1p(float(val))
        margin = details.get("margin")
        if isinstance(margin, (int, float)) and not isinstance(margin, bool) and math.isfinite(margin) and margin >= 0:
            scale = 0.5 if error.get("kind") == "IdealizationViolated" else 1.0
            return scale * (1.0 + math.log1p(float(margin)))
    return 1.0


def _has_equations(sys_eq: Mapping[str, Any]) -> bool:
    if "equations" not in sys_eq and "relations" not in sys_eq:
        return True
    return bool(sys_eq.get("equations") or sys_eq.get("relations"))


def _apply_metrics_fallback(metrics: Any, breakdown: dict[str, float], resolved_weights: Mapping[str, float]) -> None:
    if not isinstance(metrics, Mapping):
        return
    for metric_key, category in _METRICS_CATEGORY_MAP:
        entry = metrics.get(metric_key)
        sev = entry.get("severity") if isinstance(entry, Mapping) else None
        if isinstance(sev, (int, float)) and not isinstance(sev, bool) and math.isfinite(sev) and sev > 0.0:
            breakdown[category] += resolved_weights[category] * float(sev)


def _certificate_severity(certificate: Certificate | None, *, pending: float, scale: float = 1.0) -> float:
    if certificate is None:
        return pending * scale
    if certificate.passed:
        return 0.0
    base = 0.5 if certificate.message.startswith(("undecided", "timeout")) else 1.0
    residual = certificate.residual
    if residual is not None and math.isfinite(residual):
        return scale * base * (1.0 + math.log1p(abs(residual)))
    return scale * base


def _tiered_reward(breakdown: Mapping[str, float]) -> float:
    """Strictly tiered RL reward in `[-1.0, 1.0]`: spec -> syntax -> units -> derive (< 0) -> regimes -> oracle -> conservation."""
    spec_contract = breakdown["spec_contract"]
    syntax = breakdown["syntax"]
    units_diagram = breakdown["units"] + breakdown["diagram"]
    derive = breakdown["derive"]
    regimes = breakdown["regime"] + breakdown["idealization"]
    oracle = breakdown["oracle"]
    conservation = breakdown["conservation"]

    if spec_contract > 0.0:
        return -0.8 - 0.2 * _saturate(spec_contract + 0.1 * (syntax + units_diagram + derive + regimes + oracle + conservation))
    if syntax > 0.0:
        return -0.6 - 0.4 * _saturate(syntax + 0.1 * (units_diagram + derive + regimes + oracle + conservation))
    if units_diagram > 0.0:
        return -0.2 - 0.4 * _saturate(units_diagram + 0.1 * (derive + regimes + oracle + conservation))
    if derive > 0.0:
        return -0.10 - 0.45 * _saturate(derive + 0.1 * (regimes + oracle + conservation))
    if regimes > 0.0:
        return 0.25 - 0.45 * _saturate(regimes + 0.1 * (oracle + conservation))
    if oracle > 0.0:
        return 0.65 - 0.40 * _saturate(oracle + 0.1 * conservation)
    if conservation > 0.0:
        return 0.90 - 0.25 * _saturate(conservation)
    return 1.0


def score_verification(
    report: Mapping[str, Any],
    certificates: Sequence[Certificate] = (),
    *,
    conservation_certificates: Sequence[Certificate] = (),
    consistency_certificates: Sequence[Certificate] = (),
    require_consistency: bool = False,
    threshold: float = 0.1,
    weights: Mapping[str, float] | None = None,
) -> ErrorSignal:
    """Parses a verification report and oracle certificates into an `ErrorSignal`."""
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"threshold must be finite and non-negative, got {threshold}")
    resolved_weights = _resolve_weights(weights)
    breakdown: dict[str, float] = {category: 0.0 for category in CATEGORIES}
    raw_spans: list[tuple[int, int, float, str, str, str, float]] = []
    covered_derive_spans: set[tuple[int, int]] = set()

    def add_span(
        span: Mapping[str, Any] | None, weighted: float, code: str, kind: str, category: str, severity: float
    ) -> None:
        offsets = extract_offsets(span)
        if offsets is not None and weighted > 0.0:
            raw_spans.append((offsets[0], offsets[1], weighted, code, kind, category, severity))
            if category == "derive":
                covered_derive_spans.add(offsets)

    diagnostics = tuple(report.get("diagnostics", ()))
    for diag in diagnostics:
        error = diag.get("error", {})
        code, kind = str(error.get("code", "")), str(error.get("kind", ""))
        category = _CATEGORY_BY_CODE_OR_KIND.get(code) or _CATEGORY_BY_CODE_OR_KIND.get(kind) or "units"
        severity = _diagnostic_severity(diag)
        weighted = resolved_weights[category] * severity
        breakdown[category] += weighted
        add_span(diag.get("span"), weighted, code, kind, category, severity)
    if not diagnostics:
        _apply_metrics_fallback(report.get("metrics"), breakdown, resolved_weights)

    obligations = tuple(report.get("obligations", ()))
    for idx, obligation in enumerate(obligations):
        cert = certificates[idx] if idx < len(certificates) else None
        scale = 0.5 if obligation.get("kind") == "Assumption" else 1.0
        severity = _certificate_severity(cert, pending=0.25, scale=scale)
        if severity > 0.0:
            is_derive = obligation.get("kind") == "DeriveStep"
            category = "derive" if is_derive else "oracle"
            weighted = resolved_weights[category] * severity
            breakdown[category] += weighted
            code = "E0018" if is_derive else "E0006"
            kind = (
                ("DeriveStepPending" if cert is None else "DeriveStepFailed")
                if is_derive
                else ("OraclePending" if cert is None else "OracleFailed")
            )
            ob_span = (
                obligation.get("span")
                if obligation.get("kind") in ("Ensures", "Invariant", "DeriveStep")
                else obligation.get("regime_span")
            ) or obligation.get("span")
            add_span(ob_span, weighted, code, kind, category, severity)
    for extra in certificates[len(obligations) :]:
        if (severity := _certificate_severity(extra, pending=0.0)) > 0.0:
            breakdown["oracle"] += resolved_weights["oracle"] * severity

    for step in report.get("derive_steps", ()):
        status = step.get("status")
        if status == "Proved":
            continue
        offsets = extract_offsets(step.get("span"))
        ob_idx = step.get("obligation_index")
        if status == "Undecided" and isinstance(ob_idx, int) and 0 <= ob_idx < len(obligations):
            continue
        if offsets is not None and offsets in covered_derive_spans:
            continue
        severity = 1.0 if status == "Refuted" else 0.5
        kind = "DeriveStepFailed" if status == "Refuted" else "DeriveStepPending"
        weighted = resolved_weights["derive"] * severity
        breakdown["derive"] += weighted
        add_span(step.get("span"), weighted, "E0018", kind, "derive", severity)

    sys_eqs = tuple(report.get("system_equations", ()))
    consistency_pending = 0.25 if require_consistency else 0.0
    for idx, sys_eq in enumerate(sys_eqs):
        cert = consistency_certificates[idx] if idx < len(consistency_certificates) else None
        severity = _certificate_severity(cert, pending=consistency_pending if _has_equations(sys_eq) else 0.0)
        if severity > 0.0:
            weighted = resolved_weights["oracle"] * severity
            breakdown["oracle"] += weighted
            add_span(sys_eq.get("span"), weighted, "E0006", "ConsistencyPending" if cert is None else "EquationInconsistent", "oracle", severity)
    for extra in consistency_certificates[len(sys_eqs) :]:
        if (severity := _certificate_severity(extra, pending=0.0)) > 0.0:
            breakdown["oracle"] += resolved_weights["oracle"] * severity

    balances = tuple(report.get("conservation", ()))
    for idx, balance in enumerate(balances):
        cert = conservation_certificates[idx] if idx < len(conservation_certificates) else None
        if (severity := _certificate_severity(cert, pending=0.5)) > 0.0:
            weighted = resolved_weights["conservation"] * severity
            breakdown["conservation"] += weighted
            add_span(balance.get("span"), weighted, "CONS", "ConservationObligation" if cert is None else "ConservationViolated", "conservation", severity)
    for extra in conservation_certificates[len(balances) :]:
        if (severity := _certificate_severity(extra, pending=0.0)) > 0.0:
            breakdown["conservation"] += resolved_weights["conservation"] * severity

    total_span_weight = sum(entry[2] for entry in raw_spans)
    raw_spans.sort(key=lambda item: (item[0], item[1], item[3], item[4]))
    span_penalties = tuple(
        SpanPenalty(s, e, (raw_w / total_span_weight) if total_span_weight > 0.0 else 0.0, code, kind, cat, sev)
        for s, e, raw_w, code, kind, cat, sev in raw_spans
    )
    total_error = _saturate(sum(breakdown.values()))
    should_update = total_error >= threshold
    return ErrorSignal(total_error, _tiered_reward(breakdown), breakdown, span_penalties, should_update, total_error if should_update else 0.0)
