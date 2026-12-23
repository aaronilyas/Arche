"""Span-level penalty dataclass and token-offset credit-assignment projection for Arche diagnostics.
Inputs: diagnostic span `Mapping`s, `SpanPenalty` sequences, source `str`, token offset ranges; outputs: `SpanPenalty`, `list[float]`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SpanPenalty",
    "byte_spans_to_char_spans",
    "extract_offsets",
    "project_spans_to_tokens",
]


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


def _build_byte_to_char_map(source: str) -> list[int]:
    """Maps every UTF-8 byte index in `0..len(source.encode('utf-8'))` to its Unicode char index."""
    encoded_len = len(source.encode("utf-8"))
    mapping = [0] * (encoded_len + 1)
    byte_pos = 0
    for char_idx, ch in enumerate(source):
        n_bytes = len(ch.encode("utf-8"))
        for offset in range(n_bytes):
            mapping[byte_pos + offset] = char_idx
        byte_pos += n_bytes
    mapping[byte_pos] = len(source)
    return mapping


def _byte_to_char(byte_offset: int, mapping: list[int], text_len: int, *, round_up: bool = False) -> int:
    if byte_offset <= 0:
        return 0
    if byte_offset >= len(mapping) - 1:
        return text_len
    char_idx = mapping[byte_offset]
    if round_up and byte_offset > 0 and mapping[byte_offset - 1] == char_idx:
        return min(text_len, char_idx + 1)
    return char_idx


def byte_spans_to_char_spans(
    source: str,
    span_penalties: Sequence[SpanPenalty],
) -> tuple[SpanPenalty, ...]:
    """Converts UTF-8 byte offsets emitted by `arche-core` into Python Unicode character offsets."""
    if not span_penalties:
        return ()
    text_len = len(source)
    if source.isascii():
        return tuple(
            SpanPenalty(
                start_offset=(c_start := min(max(0, p.start_offset), text_len)),
                end_offset=max(c_start, min(max(0, p.end_offset), text_len)),
                weight=p.weight,
                code=p.code,
                kind=p.kind,
                category=p.category,
                severity=p.severity,
            )
            for p in span_penalties
        )

    mapping = _build_byte_to_char_map(source)
    converted: list[SpanPenalty] = []
    for p in span_penalties:
        c_start = _byte_to_char(p.start_offset, mapping, text_len, round_up=False)
        if p.end_offset <= p.start_offset:
            c_end = c_start
        else:
            c_end = max(c_start, _byte_to_char(p.end_offset, mapping, text_len, round_up=True))
        converted.append(
            SpanPenalty(
                start_offset=c_start,
                end_offset=c_end,
                weight=p.weight,
                code=p.code,
                kind=p.kind,
                category=p.category,
                severity=p.severity,
            )
        )
    return tuple(converted)


def project_spans_to_tokens(
    span_penalties: Sequence[SpanPenalty],
    token_offsets: Sequence[tuple[int, int]],
    *,
    source: str | None = None,
) -> list[float]:
    """Projects normalized `SpanPenalty` weights onto token offset ranges `(start, end)`.

    When `source` is provided, UTF-8 byte offsets in `span_penalties` are converted to Unicode
    character offsets before intersecting with `token_offsets`."""
    if not token_offsets:
        return []
    penalties = byte_spans_to_char_spans(source, span_penalties) if source is not None else span_penalties
    weights = [0.0] * len(token_offsets)
    non_empty = [i for i, (ts, te) in enumerate(token_offsets) if te > ts]

    for penalty in penalties:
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
                midpoint = p_start + (p_end - p_start) // 2
                weights[_point_token(midpoint, token_offsets, non_empty)] += penalty.weight
        elif non_empty:
            weights[_point_token(p_start, token_offsets, non_empty)] += penalty.weight
    return weights


def _point_token(offset: int, token_offsets: Sequence[tuple[int, int]], non_empty: Sequence[int]) -> int:
    for idx in non_empty:
        if token_offsets[idx][0] <= offset < token_offsets[idx][1]:
            return idx
    before = [idx for idx in non_empty if token_offsets[idx][1] <= offset]
    after = [idx for idx in non_empty if token_offsets[idx][0] > offset]
    if before and after:
        prev_idx, next_idx = before[-1], after[0]
        if (token_offsets[next_idx][0] - offset) < (offset - token_offsets[prev_idx][1]):
            return next_idx
        return prev_idx
    return before[-1] if before else non_empty[0]
