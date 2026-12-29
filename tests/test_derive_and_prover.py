"""High-signal end-to-end tests for first-class `derive`, 3-tier verification, ODE residuals, counterexamples, and localized RL scoring.
Inputs: `.arc` sources and locked specs; outputs: assertions on `verify`, `certify`, `run`, `score_verification`, and `project_spans_to_tokens`."""

from __future__ import annotations

import math
import time

import pytest

from arche import (
    certify,
    certify_against_spec,
    project_spans_to_tokens,
    run,
    score_verification,
    verify,
    verify_against_spec,
)
from arche.oracles import z3_oracle


def test_pendulum_derive_certify_run_and_spec_implements() -> None:
    src = """
derive period(l: m, g: m/s^2) -> s
  requires: l > 0 m, g > 0 m/s^2
  ensures: result == 2 * pi * sqrt(l / g)
{
  step omega = sqrt(g / l)          by: definition;
  step T     = 2 * pi / omega       by: algebra;
  step       = 2 * pi * sqrt(l / g) by: algebra;
  conclude T
}
"""
    rep = verify(src)
    assert rep["diagnostics"] == []
    assert len(rep["derive_steps"]) == 3
    assert all(step["status"] == "Proved" for step in rep["derive_steps"])
    assert rep["derive_steps"][2]["tier"] == "tier1_algebra"
    assert all(ob["kind"] == "Precondition" for ob in rep["obligations"])

    cert = certify(src)
    assert cert.passed is True
    assert len(cert.derive_certificates) == 3
    assert all(s["status"] == "Proved" for s in cert.derive_certificates)

    sig = score_verification(cert.report, cert.certificates)
    assert sig.reward == pytest.approx(1.0)
    assert sig.total_error == pytest.approx(0.0)
    assert sig.span_penalties == ()

    out = run(src, "period", {"l": {"value": 1.0, "unit": "m"}, "g": {"value": 9.81, "unit": "m/s^2"}})
    assert out["diagnostics"] == []
    assert out["value"] is not None
    assert out["value"]["value"] == pytest.approx(2.0 * math.pi * math.sqrt(1.0 / 9.81), rel=1e-9)

    spec = """
spec PendulumSpec {
  derive period(l: m, g: m/s^2) -> s
    requires: l > 0 m, g > 0 m/s^2
    ensures: result == 2 * pi * sqrt(l / g);
}
"""
    cand = "implements PendulumSpec;\n" + src
    spec_cert = certify_against_spec(spec, cand)
    assert spec_cert.passed is True
    assert score_verification(spec_cert.report, spec_cert.certificates).reward == pytest.approx(1.0)


def test_ode_solution_derive_certifies_and_wrong_ode_refutes_with_span() -> None:
    good_ode = """
derive decay(y0: m, k: Hz, t: s) -> m
  requires: y0 > 0 m, k > 0 Hz
{
  step y = y0 * exp(-k * t) by: definition;
  step ddt(y) == -k * y     by: calculus;
  conclude y
}
"""
    rep = verify(good_ode)
    assert rep["status"] == "Conditional", rep["diagnostics"]
    assert rep["derive_steps"][1]["status"] == "Undecided"

    cert = certify(good_ode)
    assert cert.passed is True, cert.certificates
    assert cert.derive_certificates[1]["status"] == "Proved"
    assert cert.derive_certificates[1]["tier"] == "tier2_sympy"
    assert score_verification(cert.report, cert.certificates).reward == pytest.approx(1.0)

    out = run(
        good_ode,
        "decay",
        {"y0": {"value": 2.0, "unit": "m"}, "k": {"value": 0.5, "unit": "Hz"}, "t": {"value": 4.0, "unit": "s"}},
    )
    assert out["diagnostics"] == []
    assert out["value"] is not None
    assert out["value"]["value"] == pytest.approx(2.0 * math.exp(-2.0), rel=1e-9)

    bad_line = "  step ddt(y) == -k * y     by: calculus;"
    bad_ode = f"""
derive decay(y0: m, k: Hz, t: s) -> m
  requires: y0 > 0 m, k > 0 Hz
{{
  step y = y0 * exp(k * t)  by: definition;
{bad_line}
  conclude y
}}
"""
    bad_cert = certify(bad_ode)
    assert bad_cert.passed is False
    assert bad_cert.derive_certificates[1]["status"] == "Refuted"
    bad_sig = score_verification(bad_cert.report, bad_cert.certificates)
    assert -0.60 < bad_sig.reward < -0.10
    assert len(bad_sig.span_penalties) == 1
    pen = bad_sig.span_penalties[0]
    assert pen.code == "E0018"
    assert bad_ode.encode("utf-8")[pen.start_offset : pen.end_offset].decode("utf-8").strip() == bad_line.strip().rstrip(";")


def test_bad_algebra_step_span_penalty_and_token_projection() -> None:
    bad_line = "  step       = 4 * pi * sqrt(l / g) by: algebra;"
    src = f"""
derive period(l: m, g: m/s^2) -> s
  requires: l > 0 m, g > 0 m/s^2
{{
  step omega = sqrt(g / l)            by: definition;
  step T     = 2 * pi / omega         by: algebra;
{bad_line}
  conclude T
}}
"""
    t0 = time.perf_counter()
    rep = verify(src)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert rep["status"] == "Rejected"
    assert elapsed_ms < 25.0
    assert rep["derive_steps"][2]["status"] == "Refuted"
    assert rep["derive_steps"][2]["tier"] == "tier1_prop"
    assert rep["derive_steps"][2]["counterexample"] is not None
    assert len(rep["counterexamples"]) >= 1

    sig = score_verification(rep)
    assert -0.60 < sig.reward < -0.10
    e0018 = [p for p in sig.span_penalties if p.code == "E0018"]
    assert len(e0018) == 1
    pen = e0018[0]
    assert pen.kind == "DeriveStepFailed"
    assert src.encode("utf-8")[pen.start_offset : pen.end_offset].decode("utf-8").strip() == bad_line.strip().rstrip(";")

    # Token projection puts the dominant penalty weight directly onto the failing step line.
    line_offsets: list[tuple[int, int]] = []
    pos = 0
    for line in src.splitlines(keepends=True):
        line_offsets.append((pos, pos + len(line)))
        pos += len(line)
    tok_weights = project_spans_to_tokens(sig.span_penalties, line_offsets, source=src)
    bad_idx = next(i for i, line in enumerate(src.splitlines()) if "4 * pi" in line)
    assert tok_weights[bad_idx] > 0.7
    assert all(tok_weights[bad_idx] > w for i, w in enumerate(tok_weights) if i != bad_idx)


def test_wrong_formula_fast_tier1_counterexample_and_embedded_derive() -> None:
    spec = """
spec Kinematics {
  fn distance(v: m/s, t: s) -> m
    requires: v > 0 m/s, t > 0 s
    ensures: result == v * t;
}
"""
    wrong = "implements Kinematics;\nfn distance(v: m/s, t: s) -> m { 2 * v * t }"
    # Warm up once then measure pure Tier-1 latency.
    _ = verify_against_spec(spec, wrong)
    t0 = time.perf_counter()
    rep = verify_against_spec(spec, wrong)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert rep["status"] == "Rejected"
    assert elapsed_ms < 5.0, f"Tier-1 refutation took {elapsed_ms:.2f} ms (expected < 5 ms)"
    assert len(rep["counterexamples"]) == 1
    assert set(rep["counterexamples"][0]["inputs"]) == {"v", "t"}

    spec_drv = """
spec SquareSpec {
  derive diff_sq(a: 1, b: 1) -> 1
    ensures: result == a^2 - b^2;
}
"""
    embedded_cand = """
implements SquareSpec;
fn diff_sq(a: 1, b: 1) -> 1 {
  derive {
    step p = (a + b) * (a - b) by: definition;
    step   = a^2 - b^2         by: algebra;
    conclude p
  }
}
"""
    cert = certify_against_spec(spec_drv, embedded_cand)
    assert cert.passed is True, cert.report["diagnostics"]
    assert score_verification(cert.report, cert.certificates).reward == pytest.approx(1.0)
    out = run(embedded_cand.replace("implements SquareSpec;\n", ""), "diff_sq", {"a": 5.0, "b": 3.0})
    assert out["value"] is not None and out["value"]["value"] == pytest.approx(16.0)


def test_tier2_soundness_guards_and_z3_optional_fallback() -> None:
    # Contradictory preconditions in a `derive` must never let a false step verify ex falso.
    contra = """
derive vacuous(x: 1) -> 1
  requires: x > 2, x < 1
{
  step a = x     by: definition;
  step   = x + 1 by: algebra;
  conclude a
}
"""
    cert = certify(contra)
    assert cert.passed is False

    # Optional Z3 backend never crashes when z3-solver is absent.
    if not z3_oracle.is_available():
        dummy_goal = {"lhs": [{"Quantity": "x"}], "op": "Ge", "rhs": [{"Number": 0.0}]}
        assert z3_oracle.try_prove_smt(dummy_goal, [], {}) is None
