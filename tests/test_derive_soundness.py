"""End-to-end adversarial soundness regression tests for `derive`, Tier-2 ODE/Z3/SymPy oracles, RL scoring, and imports.
Inputs: adversarial and valid `.arc` sources and synthetic reports; outputs: assertions on `certify`, `run`, `score_verification`, and oracles."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from arche import Certificate, certify, run, score_verification
from arche.certification import _merge_derive_steps
from arche.oracles import derive_oracle, z3_oracle


def test_zero_precondition_bind_domain_guard_cheats_rejected() -> None:
    cheat_neq = """
derive cheat_neq(x: 1) -> 1 {
  step bad = 1 / (x - 7.123456) by: definition;
  step x != 7.123456 by: algebra;
  conclude x
}
"""
    assert certify(cheat_neq).passed is False

    cheat_ge = """
derive cheat_ge(x: 1) -> 1 {
  step bad = sqrt(x - 1000) + 0 * ddt(x) * 1 s by: definition;
  step x >= 1000 by: algebra;
  conclude x
}
"""
    assert certify(cheat_ge).passed is False

    # Direct Tier-2 oracle & Z3 defense-in-depth: `bad` tagged as body_definition never injects `x != 7.123456`.
    assumptions = [
        {
            "lhs": [{"Quantity": "bad"}],
            "op": "Eq",
            "rhs": [{"Number": 1.0}, {"Quantity": "x"}, {"Number": 7.123456}, "Sub", "Div"],
        }
    ]
    goal = {"lhs": [{"Quantity": "x"}], "op": "Ne", "rhs": [{"Number": 7.123456}]}
    req = {
        "goal": goal,
        "assumptions": assumptions,
        "bindings": {},
        "unknowns": ["x"],
        "body_definitions": ["bad"],
        "derive_step": 1,
    }
    outcome = derive_oracle.prove_obligation_tier2(req)
    assert outcome.passed is False
    if z3_oracle.is_available():
        z3_res = z3_oracle.try_prove_smt(goal, assumptions, {}, body_definitions=["bad"])
        assert z3_res is not None and z3_res[0] is False


def test_ode_differentiation_soundness_singularities_multistep_and_diff_var_inference() -> None:
    # Fix 4a: opaque parameter `u` aliased via `step f = u` MUST NOT differentiate to 0.
    fake_pde = """
derive fake_pde(u: m, x: m, t: s) -> m {
  step f = u by: definition;
  step ddt(f) == 0 m/s by: calculus;
  conclude f
}
"""
    assert certify(fake_pde).passed is False

    # Fix 4b: post-`diff()` singularity guard rejects `ddt(sqrt(t)) * sqrt(t) == 0.5` at `t = 0` under `t >= 0 s`.
    sing_bad = """
derive root_sing(t: s) -> 1 requires: t >= 0 s {
  step y = sqrt(t) by: definition;
  step ddt(y) * sqrt(t) == 0.5 by: calculus;
  conclude 1
}
"""
    assert certify(sing_bad).passed is False

    sing_good = sing_bad.replace("t >= 0 s", "t > 0 s")
    assert certify(sing_good).passed is True

    # Fix 4c: multi-step ODE dispatch (derivatives in assumptions, goal has no `ddt`).
    sho = """
derive harmonic(A: m, w: 1/s, t: s) -> m requires: A > 0 m, w > 0 Hz {
  step x = A * cos(w * t) by: definition;
  step v = ddt(x) by: calculus;
  step a = ddt(v) by: calculus;
  step a == -w^2 * x by: calculus;
  conclude x
}
"""
    sho_cert = certify(sho)
    assert sho_cert.passed is True, sho_cert.derive_certificates

    # Fix 4d: unique time parameter `tau: s` inferred automatically for `ddt`.
    tau_ode = """
derive decay_tau(y0: m, k: Hz, tau: s) -> m requires: y0 > 0 m, k > 0 Hz {
  step y = y0 * exp(-k * tau) by: definition;
  step ddt(y) == -k * y by: calculus;
  conclude y
}
"""
    assert certify(tau_ode).passed is True


def test_derive_negative_reward_tier_completeness_and_tier2_failure_propagation() -> None:
    # Fix 5a: Tier-1 E0018 and `metrics.derive` summary fallback both land strictly below 0.0.
    bad_src = """
derive bad(x: 1) -> 1 {
  step a = x + 1 by: definition;
  step   = x + 2 by: algebra;
  conclude a
}
"""
    cert_bad = certify(bad_src)
    sig_bad = score_verification(cert_bad.report, cert_bad.certificates)
    assert sig_bad.reward < 0.0
    assert sig_bad.breakdown["derive"] > 0.0

    summary_only = {"status": "Rejected", "diagnostics": [], "metrics": {"derive": {"count": 1, "severity": 1.25}}}
    sig_sum = score_verification(summary_only)
    assert sig_sum.reward < 0.0 and sig_sum.breakdown["derive"] > 0.0

    # Fix 5b: Undecided step with `obligation_index: None` or un-covered Refuted step never gets reward == 1.0.
    orphan_step = {
        "status": "Conditional",
        "diagnostics": [],
        "obligations": [],
        "derive_steps": [
            {"derive_name": "d", "step_index": 0, "status": "Undecided", "obligation_index": None, "span": {"start": {"offset": 0}, "end": {"offset": 5}}}
        ],
    }
    sig_orphan = score_verification(orphan_step)
    assert sig_orphan.reward < 0.0 and sig_orphan.total_error > 0.0

    # Fix 8: Tier-2 refuted step invalidates downstream dependent steps in `_merge_derive_steps`.
    synthetic_report = {
        "obligations": [
            {"kind": "DeriveStep", "system": "d", "derive_step": 0},
            {"kind": "DeriveStep", "system": "d", "derive_step": 1},
        ],
        "derive_steps": [
            {"derive_name": "d", "step_index": 0, "status": "Undecided", "obligation_index": 0, "depends_on": []},
            {"derive_name": "d", "step_index": 1, "status": "Undecided", "obligation_index": 1, "depends_on": [0]},
        ],
    }
    merged = _merge_derive_steps(
        synthetic_report,
        (Certificate(False, None, "refuted: fails for x = 0"), Certificate(True, 0.0, "proved")),
    )
    assert merged[0]["status"] == "Refuted"
    assert merged[1]["status"] == "Refuted"


def test_transitive_derivative_binding_and_imported_tier2_derive_certify(tmp_path: Path) -> None:
    ode_mod = """
derive decay_ratio(y0: m, k: Hz, t: s) -> m requires: y0 > 0 m, k > 0 Hz {
  step y = y0 * exp(-k * t) by: definition;
  step dy = ddt(y) by: calculus;
  step r = dy / y by: algebra;
  step r == -k by: calculus;
  conclude y
}
"""
    cert = certify(ode_mod)
    assert cert.passed is True, cert.derive_certificates
    out = run(
        ode_mod,
        "decay_ratio",
        {"y0": {"value": 3.0, "unit": "m"}, "k": {"value": 0.5, "unit": "Hz"}, "t": {"value": 2.0, "unit": "s"}},
    )
    assert out["diagnostics"] == []
    assert out["value"] is not None and out["value"]["value"] == pytest.approx(3.0 * math.exp(-1.0), rel=1e-9)

    (tmp_path / "ode_mod.arc").write_text(ode_mod, encoding="utf-8")
    caller = "import ode_mod;\nfn sample(t: s) -> m { decay_ratio(3 m, 0.5 Hz, t) }\n"
    imp_cert = certify(caller, search_paths=[tmp_path])
    assert imp_cert.passed is True, imp_cert.report
    assert score_verification(imp_cert.report, imp_cert.certificates).reward == pytest.approx(1.0)
