"""Span-level penalty dataclass and token-offset credit-assignment projection for Arche diagnostics.
Inputs: diagnostic span `Mapping`s, `SpanPenalty` sequences, token offset ranges; outputs: `SpanPenalty`, `list[float]`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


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


def extract_offsets(span: Mapping[str, Any] | None) -> tuple[int, int] | None:
    """Extracts `(start_offset, end_offset)` from a serialized Arche `Span` dict."""
    if not isinstance(span, Mapping):
        return None
    start, end = span.get("start"), span.get("end")
    if not isinstance(start, Mapping) or not isinstance(end, Mapping):
        return None
    s_off, e_off = start.get("offset"), end.get("offset")
    if isinstance(s_off, int) and isinstance(e_off, int):
        return (s_off, max(s_off, e_off))
    return None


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
