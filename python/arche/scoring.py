"""Deterministic error-scoring, tiered RL rewards, and token-span credit assignment for Arche reports.
Inputs: verification report `dict`, `Certificate` sequence, and token offset spans; outputs: `ErrorSignal`, `list[float]`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche.oracles.sympy_oracle import Certificate

CATEGORIES: tuple[str, ...] = (
    "syntax",
    "units",
    "regime",
    "idealization",
    "diagram",
    "oracle",
    "conservation",
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "syntax": 1.0,
    "units": 0.85,
    "diagram": 0.80,
    "regime": 0.65,
    "idealization": 0.30,
    "oracle": 0.50,
    "conservation": 0.40,
}

_CATEGORY_BY_CODE_OR_KIND: dict[str, str] = {
    "E0001": "syntax",
    "SyntaxError": "syntax",
    "E0002": "units",
    "UnitMismatch": "units",
    "E0003": "units",
    "TraitMissing": "units",
    "E0004": "regime",
    "RegimeViolated": "regime",
    "E0005": "diagram",
    "DiagramPortMismatch": "diagram",
    "E0006": "oracle",
    "OracleFailed": "oracle",
    "E0007": "units",
    "UnresolvedName": "units",
    "E0008": "units",
    "DuplicateDefinition": "units",
    "E0009": "units",
    "InvalidExpression": "units",
    "E0010": "diagram",
    "DiagramPortDangling": "diagram",
    "E0011": "idealization",
    "IdealizationViolated": "idealization",
}


@dataclass(frozen=True)
class SpanPenalty:
    """Byte/character source range paired with normalized credit-assignment weight and diagnostic tags."""

    start_offset: int
    end_offset: int
    weight: float
    code: str
    kind: str
    category: str
    severity: float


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


def _extract_offsets(span: Mapping[str, Any] | None) -> tuple[int, int] | None:
    if not isinstance(span, Mapping):
        return None
    start, end = span.get("start"), span.get("end")
    if not isinstance(start, Mapping) or not isinstance(end, Mapping):
        return None
    s_off, e_off = start.get("offset"), end.get("offset")
    if isinstance(s_off, int) and isinstance(e_off, int):
        return (s_off, max(s_off, e_off))
    return None


def _diagnostic_severity(diagnostic: Mapping[str, Any]) -> float:
    raw = diagnostic.get("severity")
    if isinstance(raw, (int, float)) and math.isfinite(raw) and raw > 0.0:
        return float(raw)
    error = diagnostic.get("error", {})
    details = error.get("details", {}) if isinstance(error, Mapping) else {}
    if isinstance(details, Mapping):
        distance = details.get("distance")
        if isinstance(distance, (int, float)) and math.isfinite(distance) and distance >= 0:
            return 1.0 + math.log1p(float(distance))
        margin = details.get("margin")
        if isinstance(margin, (int, float)) and math.isfinite(margin) and margin >= 0:
            scale = 0.5 if error.get("kind") == "IdealizationViolated" else 1.0
            return scale * (1.0 + math.log1p(float(margin)))
    return 1.0


def _oracle_severity(certificate: Certificate | None, is_assumption: bool) -> float:
    kind_scale = 0.5 if is_assumption else 1.0
    if certificate is None:
        return 0.25 * kind_scale
    if certificate.passed:
        return 0.0
    base = 0.5 if certificate.message.startswith(("undecided", "timeout")) else 1.0
    residual = certificate.residual
    if residual is not None and math.isfinite(residual):
        return kind_scale * base * (1.0 + math.log1p(abs(residual)))
    return kind_scale * base


def _tiered_reward(breakdown: Mapping[str, float]) -> float:
    """Strictly tiered RL reward in `[-1.0, 1.0]`: syntax -> units -> regimes -> oracle -> conservation."""
    syntax = breakdown["syntax"]
    units_diagram = breakdown["units"] + breakdown["diagram"]
    regimes = breakdown["regime"] + breakdown["idealization"]
    oracle = breakdown["oracle"]
    conservation = breakdown["conservation"]

    if syntax > 0.0:
        return -0.6 - 0.4 * _saturate(syntax + 0.1 * (units_diagram + regimes + oracle + conservation))
    if units_diagram > 0.0:
        return -0.2 - 0.4 * _saturate(units_diagram + 0.1 * (regimes + oracle + conservation))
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
    threshold: float = 0.1,
    weights: Mapping[str, float] | None = None,
) -> ErrorSignal:
    """Parses a verification report and oracle certificates into an `ErrorSignal`."""
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"threshold must be finite and non-negative, got {threshold}")
    resolved_weights = _resolve_weights(weights)
    breakdown: dict[str, float] = {category: 0.0 for category in CATEGORIES}
    raw_spans: list[tuple[int, int, float, str, str, str, float]] = []

    def add_span(
        span: Mapping[str, Any] | None,
        weighted: float,
        code: str,
        kind: str,
        category: str,
        severity: float,
    ) -> None:
        offsets = _extract_offsets(span)
        if offsets is not None and weighted > 0.0:
            raw_spans.append((offsets[0], offsets[1], weighted, code, kind, category, severity))

    for diag in report.get("diagnostics", ()):
        error = diag.get("error", {})
        code, kind = str(error.get("code", "")), str(error.get("kind", ""))
        category = _CATEGORY_BY_CODE_OR_KIND.get(code) or _CATEGORY_BY_CODE_OR_KIND.get(kind) or "units"
        severity = _diagnostic_severity(diag)
        weighted = resolved_weights[category] * severity
        breakdown[category] += weighted
        add_span(diag.get("span"), weighted, code, kind, category, severity)

    obligations = tuple(report.get("obligations", ()))
    for idx, obligation in enumerate(obligations):
        cert = certificates[idx] if idx < len(certificates) else None
        severity = _oracle_severity(cert, obligation.get("kind") == "Assumption")
        if severity <= 0.0:
            continue
        weighted = resolved_weights["oracle"] * severity
        breakdown["oracle"] += weighted
        kind = "OraclePending" if cert is None else "OracleFailed"
        add_span(obligation.get("regime_span") or obligation.get("span"), weighted, "E0006", kind, "oracle", severity)

    for extra_cert in certificates[len(obligations) :]:
        severity = _oracle_severity(extra_cert, is_assumption=False)
        if severity > 0.0:
            breakdown["oracle"] += resolved_weights["oracle"] * severity

    for balance in report.get("conservation", ()):
        severity = 0.5
        weighted = resolved_weights["conservation"] * severity
        breakdown["conservation"] += weighted
        add_span(balance.get("span"), weighted, "CONS", "ConservationObligation", "conservation", severity)

    total_span_weight = sum(entry[2] for entry in raw_spans)
    raw_spans.sort(key=lambda item: (item[0], item[1], item[3], item[4]))
    span_penalties = tuple(
        SpanPenalty(
            start_offset=start,
            end_offset=end,
            weight=(raw_w / total_span_weight) if total_span_weight > 0.0 else 0.0,
            code=code,
            kind=kind,
            category=category,
            severity=severity,
        )
        for start, end, raw_w, code, kind, category, severity in raw_spans
    )

    total_error = _saturate(sum(breakdown.values()))
    should_update = total_error >= threshold
    return ErrorSignal(
        total_error=total_error,
        reward=_tiered_reward(breakdown),
        breakdown=breakdown,
        span_penalties=span_penalties,
        should_update=should_update,
        update_scale=total_error if should_update else 0.0,
    )


def project_spans_to_tokens(
    span_penalties: Sequence[SpanPenalty],
    token_offsets: Sequence[tuple[int, int]],
) -> list[float]:
    """Projects normalized `SpanPenalty` weights onto token offset ranges `(start, end)`."""
    if not token_offsets:
        return []
    weights = [0.0] * len(token_offsets)
    non_empty = [i for i, (ts, te) in enumerate(token_offsets) if te > ts]

    for penalty in span_penalties:
        if penalty.weight <= 0.0 or not math.isfinite(penalty.weight):
            continue
        p_start, p_end = penalty.start_offset, penalty.end_offset
        if p_end > p_start:
            overlaps = [
                (idx, ov)
                for idx in non_empty
                if (ov := min(p_end, token_offsets[idx][1]) - max(p_start, token_offsets[idx][0])) > 0
            ]
            total_overlap = sum(ov for _, ov in overlaps)
            if total_overlap > 0:
                for idx, ov in overlaps:
                    weights[idx] += penalty.weight * (ov / total_overlap)
        elif non_empty:
            weights[_point_token(p_start, token_offsets, non_empty)] += penalty.weight
    return weights


def _point_token(offset: int, token_offsets: Sequence[tuple[int, int]], non_empty: Sequence[int]) -> int:
    for idx in non_empty:
        if token_offsets[idx][0] <= offset < token_offsets[idx][1]:
            return idx
    before = [idx for idx in non_empty if token_offsets[idx][1] <= offset]
    return before[-1] if before else non_empty[0]
