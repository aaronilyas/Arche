"""High-signal tests for quantitative Python scoring, tiered RL rewards, and token-span projection.
Inputs: `.arc` programs, `Certificate`s, and synthetic token offset maps; outputs: assertions on `ErrorSignal`."""

from __future__ import annotations

import math
import re

import pytest

import arche
from arche import (
    Certificate,
    ErrorSignal,
    SpanPenalty,
    byte_spans_to_char_spans,
    project_spans_to_tokens,
    score_verification,
)


def _whitespace_token_offsets(source: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", source)]


def test_tiered_reward_ordering_across_all_verification_stages() -> None:
    syntax_src = "field F { L: m; regime: L >; }"
    unit_src = "field F { L: m; t: s; } system S : F { params: L = 1 m, t = 1 s; eq: L = t; }"
    regime_src = "field F { L: m; regime: L > 10 m; } system S : F { params: L = 1 m; }"
    symbolic_src = "field F { L: m; regime: L > 10 m; } system S : F { params: L: m; }"
    conservation_src = (
        "trait Conserves { I: A; }\n"
        "diagram D { node a (out: A); node j : Conserves (in i: A, out o: A); node b (in: A); "
        "wire a.out -> j.i; wire j.o -> b.in; }"
    )
    verified_src = "field F { L: m; regime: L > 10 m; } system S : F { params: L = 20 m; }"

    sig_syntax = score_verification(arche.verify(syntax_src))
    sig_unit = score_verification(arche.verify(unit_src))
    sig_regime = score_verification(arche.verify(regime_src))
    sig_oracle_fail = score_verification(
        arche.verify(symbolic_src),
        certificates=(Certificate(False, -5.0, "refuted: counterexample"),),
    )
    sig_oracle_pass = score_verification(
        arche.verify(symbolic_src),
        certificates=(Certificate(True, 0.0, "proved"),),
    )
    sig_conservation = score_verification(arche.verify(conservation_src))
    sig_verified = score_verification(arche.verify(verified_src))

    for sig in (
        sig_syntax,
        sig_unit,
        sig_regime,
        sig_oracle_fail,
        sig_oracle_pass,
        sig_conservation,
        sig_verified,
    ):
        assert isinstance(sig, ErrorSignal)
        assert -1.0 <= sig.reward <= 1.0
        assert 0.0 <= sig.total_error <= 1.0

    assert (
        sig_syntax.reward
        < sig_unit.reward
        < sig_regime.reward
        < sig_oracle_fail.reward
        < sig_conservation.reward
        < sig_verified.reward
        == 1.0
    )
    assert sig_oracle_pass.reward == 1.0
    assert sig_oracle_pass.total_error == 0.0
    assert not sig_oracle_pass.should_update and sig_oracle_pass.update_scale == 0.0


def test_quantitative_monotonicity_for_units_regimes_and_idealizations() -> None:
    # Larger dimensional L1 distance -> larger total_error & lower reward.
    small_dim = (
        "field F { v: m/s; L: m; } system S : F { params: v = 1 m/s, L = 1 m; eq: v = L; }"
    )
    large_dim = (
        "field F { f: N; T: K; } system S : F { params: f = 1 N, T = 1 K; eq: f = T; }"
    )
    sig_small_dim = score_verification(arche.verify(small_dim))
    sig_large_dim = score_verification(arche.verify(large_dim))
    assert sig_small_dim.total_error < sig_large_dim.total_error
    assert sig_small_dim.reward > sig_large_dim.reward

    # Larger regime violation margin -> larger total_error & lower reward.
    mild_regime = "field F { L: m; regime: L > 10 m; } system S : F { params: L = 9 m; }"
    severe_regime = "field F { L: m; regime: L > 10 m; } system S : F { params: L = 1 m; }"
    sig_mild = score_verification(arche.verify(mild_regime))
    sig_severe = score_verification(arche.verify(severe_regime))
    assert sig_mild.total_error < sig_severe.total_error
    assert sig_mild.reward > sig_severe.reward

    # Idealization breach (`assume:`) is softer than an identical hard `regime:` violation.
    idealization = "field F { L: m; assume: L > 10 m; } system S : F { params: L = 1 m; }"
    sig_ideal = score_verification(arche.verify(idealization))
    assert sig_ideal.breakdown["idealization"] > 0.0
    assert sig_ideal.breakdown["regime"] == 0.0
    assert sig_ideal.total_error < sig_severe.total_error
    assert sig_ideal.reward > sig_severe.reward


def test_threshold_gating_and_custom_weights() -> None:
    source = "field F { L: m; assume: L > 10 m; } system S : F { params: L = 9 m; }"
    report = arche.verify(source)

    low_thresh = score_verification(report, threshold=0.05)
    high_thresh = score_verification(report, threshold=0.95)
    assert low_thresh.should_update
    assert math.isclose(low_thresh.update_scale, low_thresh.total_error)
    assert not high_thresh.should_update
    assert high_thresh.update_scale == 0.0

    zero_weight = score_verification(report, weights={"idealization": 0.0})
    assert zero_weight.total_error == 0.0
    assert not zero_weight.should_update

    with pytest.raises(ValueError, match="unknown error category"):
        score_verification(report, weights={"nonexistent": 1.0})


def test_span_penalties_and_token_credit_projection() -> None:
    source = (
        "field F { x: m; t: s; regime: x > 10 m; }\n"
        "system S : F { params: x = 1 m, t = 2 s; eq: x = t; }"
    )
    report = arche.verify(source)
    signal = score_verification(report)
    assert len(signal.span_penalties) == 2
    assert math.isclose(sum(p.weight for p in signal.span_penalties), 1.0, rel_tol=1e-9)

    tokens = [(0, 0), *_whitespace_token_offsets(source), (0, 0)]
    projected = project_spans_to_tokens(signal.span_penalties, tokens)
    assert len(projected) == len(tokens)
    # Special (0, 0) tokens never get error credit.
    assert projected[0] == 0.0 and projected[-1] == 0.0
    assert math.isclose(sum(projected), 1.0, rel_tol=1e-9)

    # Offending token `t;` on the RHS of `eq: x = t;` receives non-zero credit, whereas `field` gets 0.
    token_texts = [source[s:e] for s, e in tokens]
    assert projected[token_texts.index("field")] == 0.0
    assert projected[token_texts.index("t;")] > 0.0

    # Point spans (e.g., EOF syntax error) project cleanly onto the nearest preceding token.
    eof_penalty = (SpanPenalty(len(source), len(source), 1.0, "E0001", "SyntaxError", "syntax", 1.0),)
    eof_weights = project_spans_to_tokens(eof_penalty, tokens)
    assert math.isclose(sum(eof_weights), 1.0)
    assert eof_weights[-2] == 1.0
    assert project_spans_to_tokens(signal.span_penalties, []) == []


def test_utf8_byte_spans_and_whitespace_span_projection() -> None:
    # Multi-byte `µ` shifts UTF-8 byte offsets by +1 relative to Python char offsets.
    src = "field F { L: m; x: m; t: s; } system S : F { params: L = 100 µm, x = 2 m, t = 1 s; eq: x = t; }"
    signal = score_verification(arche.verify(src))
    assert len(signal.span_penalties) == 1

    char_spans = byte_spans_to_char_spans(src, signal.span_penalties)
    assert src[char_spans[0].start_offset : char_spans[0].end_offset] == "t"

    # Fine-grained tokens separating `t` and `;`: credit lands on `t`, NOT shifted onto `;`.
    fine_tokens = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z_]\w*|\d+|\S", src)]
    fine_texts = [src[s:e] for s, e in fine_tokens]
    weights = project_spans_to_tokens(signal.span_penalties, fine_tokens, source=src)
    assert math.isclose(sum(weights), 1.0, rel_tol=1e-9)
    t_idx = len(fine_texts) - 1 - fine_texts[::-1].index("t")
    assert weights[t_idx] == pytest.approx(1.0)
    assert weights[t_idx + 1] == 0.0  # `;` gets zero weight

    # Whitespace-tokenized projection lands on `t;` and sums to 1.0.
    ws_tokens = _whitespace_token_offsets(src)
    ws_texts = [src[s:e] for s, e in ws_tokens]
    ws_weights = project_spans_to_tokens(signal.span_penalties, ws_tokens, source=src)
    assert math.isclose(sum(ws_weights), 1.0, rel_tol=1e-9)
    assert ws_weights[ws_texts.index("t;")] == pytest.approx(1.0)

    # Non-empty span falling strictly in whitespace between tokens snaps rather than dropping weight.
    gap_tokens = [(0, 5), (10, 15)]
    gap_penalty = (SpanPenalty(6, 9, 1.0, "E0001", "SyntaxError", "syntax", 1.0),)
    gap_weights = project_spans_to_tokens(gap_penalty, gap_tokens)
    assert math.isclose(sum(gap_weights), 1.0, rel_tol=1e-9)


def test_require_consistency_and_metrics_fallback() -> None:
    contradictory = "field F { x: m; } system S : F { params: x: m; eq: x = 1 m; eq: x = 2 m; }"
    report = arche.verify(contradictory)

    # Default keeps backwards-compatible behavior; `require_consistency=True` blocks uncertified reward=1.0.
    relaxed = score_verification(report)
    strict = score_verification(report, require_consistency=True)
    assert relaxed.reward == 1.0
    assert strict.breakdown["oracle"] > 0.0
    assert strict.reward < 0.65 and strict.total_error > 0.0 and strict.should_update

    # Parameter-only systems without equations are not penalized by `require_consistency=True`.
    no_eq = arche.verify("field F { L: m; } system S : F { params: L = 1 m; }")
    assert score_verification(no_eq, require_consistency=True).reward == 1.0

    # Summary report with stripped diagnostics still preserves `metrics` severity.
    summary_report = {"status": "Rejected", "diagnostics": [], "metrics": {"regime": {"count": 1, "severity": 1.5}}}
    sig_metrics = score_verification(summary_report)
    assert sig_metrics.breakdown["regime"] > 0.0 and sig_metrics.reward < 0.25
