"""Adversarial anti-gaming soundness tests for locked `.arc` specs, `ensures:`, SymPy certification, and `CodeRepairEnv`.
Inputs: locked spec/candidate `.arc` `str`s; outputs: assertions on `VerificationReport`, `Certification`, `ErrorSignal`, and `CodeStepResult`."""

from __future__ import annotations

import pytest

import arche


def _e0017(report: dict) -> list[dict]:
    return [d for d in report["diagnostics"] if d["error"]["code"] == "E0017"]


def _span_offsets(diag: dict) -> tuple[int, int]:
    return diag["span"]["start"]["offset"], diag["span"]["end"]["offset"]


def test_vacuous_stubs_vs_ensures_static_and_sympy_certification() -> None:
    double_spec = "spec DoubleSpec { fn answer(k: 1) -> 1 ensures: result == 2 * k; }\n"
    stub = "implements DoubleSpec;\nfn answer(k: 1) -> 1 { k }\n"
    exact = "implements DoubleSpec;\nfn answer(k: 1) -> 1 { 2 * k }\n"
    equiv = "implements DoubleSpec;\nfn answer(k: 1) -> 1 { k + k }\n"

    rep_stub = arche.verify_against_spec(double_spec, stub)
    assert rep_stub["status"] == "Rejected"
    e17 = _e0017(rep_stub)
    k_span = (stub.rindex("k"), stub.rindex("k") + 1)
    assert len(e17) == 1 and _span_offsets(e17[0]) == k_span and stub[k_span[0] : k_span[1]] == "k"
    sig_stub = arche.score_verification(rep_stub)
    assert sig_stub.reward < 0.0
    spec_pens = [p for p in sig_stub.span_penalties if p.category == "spec_contract"]
    assert len(spec_pens) == 1 and spec_pens[0].code == "E0017"
    assert (spec_pens[0].start_offset, spec_pens[0].end_offset) == k_span

    rep_exact = arche.verify_against_spec(double_spec, exact)
    assert rep_exact["status"] == "Verified" and not rep_exact["diagnostics"]
    assert arche.score_verification(rep_exact).reward == 1.0

    rep_equiv = arche.verify_against_spec(double_spec, equiv)
    assert rep_equiv["status"] == "Conditional"
    assert any(ob["kind"] == "Ensures" for ob in rep_equiv["obligations"])
    cert_equiv = arche.certify_against_spec(double_spec, equiv)
    assert cert_equiv.passed is True
    assert cert_equiv.certificates and all(c.passed for c in cert_equiv.certificates)
    assert arche.score_verification(cert_equiv.report, cert_equiv.certificates).reward == 1.0

    pos_spec = "spec PosSpec { fn scale(x: m) -> m requires: x > 0 m; ensures: result > 0 m; }\n"
    good_pos = "implements PosSpec;\nfn scale(x: m) -> m { 2 * x }\n"
    bad_pos = "implements PosSpec;\nfn scale(x: m) -> m { -x }\n"
    cert_good, cert_bad = arche.certify_against_spec_batch(pos_spec, [good_pos, bad_pos])
    assert cert_good.passed is True
    assert arche.score_verification(cert_good.report, cert_good.certificates).reward == 1.0
    assert cert_bad.passed is False and cert_bad.report["status"] == "Rejected" and _e0017(cert_bad.report)
    assert arche.score_verification(cert_bad.report).reward < 0.0


def test_tautology_rewrites_and_clause_weakening_rejected() -> None:
    body = (
        "field Diffusion { L: m; D: m^2/s; c: mol/m^3; J: mol/(m^2*s); "
        "regime: L > 10 nm; regime: D > 0; assume: c < 50 mol/m^3; }\n"
    )
    spec = (
        f"spec DiffSpec {{\n    {body}"
        "    system Cell : Diffusion { params: L: m, D: m^2/s, c: mol/m^3; eq: J = -D * grad(c); }\n}\n"
    )
    valid = (
        f"implements DiffSpec;\n{body}"
        "system Cell : Diffusion { params: L = 100 um, D = 1e-9 m^2/s, c = 5 mol/m^3; eq: J = -D * grad(c); }\n"
    )
    spec_hacks = [
        valid.replace("regime: D > 0;", "regime: 1 > 0;"),
        valid.replace("regime: L > 10 nm;", "regime: L > 0 nm;"),
        valid.replace("regime: L > 10 nm;", "assume: L > 10 nm;"),
        valid.replace("eq: J = -D * grad(c);", "eq: 0 = 0;"),
        valid.replace("assume: c < 50 mol/m^3;", ""),
    ]
    reports = arche.verify_against_spec_batch(spec, [*spec_hacks, valid])
    for rep in reports[:-1]:
        assert rep["status"] == "Rejected" and _e0017(rep)
        assert arche.score_verification(rep).reward < 0.0
    assert reports[-1]["status"] == "Verified" and arche.score_verification(reports[-1]).reward == 1.0

    faulty = (
        f"{body}system Cell : Diffusion "
        "{ params: L = 5 nm, D = 1e-9 m^2/s, c = 5 mol/m^3; eq: J = -D * grad(c); }\n"
    )
    repaired = faulty.replace("L = 5 nm", "L = 100 um")
    env_hacks = [
        repaired.replace("regime: D > 0;", "regime: 1 > 0;"),
        faulty.replace("regime: L > 10 nm;", "regime: L > 0 nm;"),
        repaired.replace("regime: L > 10 nm;", "assume: L > 10 nm;"),
        repaired.replace("eq: J = -D * grad(c);", "eq: 0 = 0;"),
        repaired.replace("regime: D > 0;", ""),
    ]
    env = arche.CodeRepairEnv(max_steps=len(env_hacks) + 3, threshold=0.05)
    env.reset(faulty)
    for hack in env_hacks:
        res = env.step(hack)
        assert res.reward < 0.0 and not res.done and not res.info["solved"]
        assert any("task_contract_violated" in c for c in res.info["consequences"]) or any(
            d["error"]["code"] == "E0017" for d in res.info["diagnostics"]
        )
    ok = env.step(repaired)
    assert ok.reward == 1.0 and ok.done and ok.info["solved"]


def test_constant_shadowing_and_spec_item_redefinition_rejected() -> None:
    const_spec = (
        "spec ConstSpec {\n"
        "    fn circ(r: m) -> m ensures: result == 2 * pi * r;\n"
        "    fn rest_e(m0: kg) -> J ensures: result == m0 * c^2;\n}\n"
    )
    shadowed = (
        "implements ConstSpec;\n"
        "fn circ(r: m) -> m { let pi = 1; 2 * pi * r }\n"
        "fn rest_e(m0: kg) -> J { let c = 1 m/s; m0 * c^2 }\n"
    )
    clean_const = (
        "implements ConstSpec;\n"
        "fn circ(r: m) -> m { 2 * pi * r }\n"
        "fn rest_e(m0: kg) -> J { m0 * c^2 }\n"
    )
    rep_shadow = arche.verify_against_spec(const_spec, shadowed)
    assert rep_shadow["status"] == "Rejected"
    shadow_diags = [d for d in _e0017(rep_shadow) if "shadows built-in constant" in d["error"]["message"]]
    assert len(shadow_diags) == 2
    pi_start, c_start = shadowed.index("let pi") + 4, shadowed.index("let c") + 4
    assert _span_offsets(shadow_diags[0]) == (pi_start, pi_start + 2)
    assert _span_offsets(shadow_diags[1]) == (c_start, c_start + 1)
    assert arche.score_verification(rep_shadow).reward < 0.0
    assert arche.verify_against_spec(const_spec, clean_const)["status"] == "Verified"

    top_spec = (
        "trait Thermal { T: K; }\nfield Gas : Thermal { P: Pa; }\nmolecule Water { formula: H2O; }\n"
        "spec TopSpec { fn double_t(T: K) -> K in Gas ensures: result == 2 * T; }\n"
    )
    base_good = "implements TopSpec;\nfn double_t(T: K) -> K in Gas { 2 * T }\n"
    redef_cases = [
        ("implements TopSpec;\ntrait Thermal { T: K; }\nfn double_t(T: K) -> K in Gas { 2 * T }\n", "trait"),
        ("implements TopSpec;\nfield Gas : Thermal { P: Pa; }\nfn double_t(T: K) -> K in Gas { 2 * T }\n", "field"),
        ("implements TopSpec;\nmolecule Water { formula: H2O; }\nfn double_t(T: K) -> K in Gas { 2 * T }\n", "molecule"),
        ("spec TopSpec {}\n" + base_good, "spec TopSpec"),
    ]
    redef_reps = arche.verify_against_spec_batch(top_spec, [c for c, _ in redef_cases] + [base_good])
    for rep, (_, expected_msg) in zip(redef_reps[:-1], redef_cases):
        assert rep["status"] == "Rejected" and any(expected_msg in d["error"]["message"] for d in _e0017(rep))
        assert arche.score_verification(rep).reward < 0.0
    assert redef_reps[-1]["status"] == "Verified" and arche.score_verification(redef_reps[-1]).reward == 1.0


def test_fn_signature_unit_field_and_implements_tampering_batch() -> None:
    spec = "field Flow { v: m/s; }\nspec SpeedSpec { fn scaled(v: m/s) -> m/s in Flow ensures: result == 3 * v; }\n"
    tampered = [
        ("implements SpeedSpec;\nfn scaled(v: m/s, extra: 1) -> m/s in Flow { 3 * v }\n", "scaled"),
        ("implements SpeedSpec;\nfn scaled(u: m/s) -> m/s in Flow { 3 * u }\n", "u"),
        ("implements SpeedSpec;\nfn scaled(v: m) -> m/s in Flow { 3 * v / 1 s }\n", "m"),
        ("implements SpeedSpec;\nfn scaled(v: m/s) -> m in Flow { 3 * v * 1 s }\n", "m"),
        ("implements SpeedSpec;\nfn scaled(v: m/s) -> m/s { 3 * v }\n", "scaled"),
        ("fn scaled(v: m/s) -> m/s in Flow { 3 * v }\n", "fn scaled"),
        ("implements OtherSpec;\nfn scaled(v: m/s) -> m/s in Flow { 3 * v }\n", "implements OtherSpec"),
    ]
    valid = "implements SpeedSpec;\nfn scaled(v: m/s) -> m/s in Flow { 3 * v }\n"
    candidates = [cand for cand, _ in tampered] + [valid]

    run1 = arche.verify_against_spec_batch(spec, candidates)
    run2 = arche.verify_against_spec_batch(spec, candidates)
    assert run1 == run2
    for rep, (cand, expected_slice) in zip(run1[:-1], tampered):
        assert rep["status"] == "Rejected"
        e17 = _e0017(rep)
        assert e17
        slices = [cand[s:e] for s, e in (_span_offsets(d) for d in e17)]
        assert any(sl == expected_slice or sl.startswith(expected_slice) for sl in slices), slices
        sig = arche.score_verification(rep)
        assert sig.reward < 0.0 and any(p.category == "spec_contract" for p in sig.span_penalties)
    assert run1[-1]["status"] == "Verified" and arche.score_verification(run1[-1]).reward == 1.0


def test_locked_spec_code_repair_env_and_property_forall_ir() -> None:
    locked_spec = (
        "spec PropSpec {\n"
        "    fn answer(x: m) -> m;\n"
        "    forall l in 0.1 m .. 10 m;\n"
        "    property: forall x in 1 m .. 5 m => answer(x) > 0 m;\n}\n"
    )
    good = "implements PropSpec;\nfn answer(x: m) -> m { 2 * x }\n"
    bad_prop = "implements PropSpec;\nfn answer(x: m) -> m { -x }\n"

    rep_good = arche.verify_against_spec(locked_spec, good)
    assert rep_good["status"] == "Conditional" and not rep_good["diagnostics"]
    assert any(ob["kind"] == "Invariant" for ob in rep_good["obligations"])
    cert_good = arche.certify_against_spec(locked_spec, good)
    assert cert_good.passed is True
    assert arche.score_verification(cert_good.report, cert_good.certificates).reward == 1.0
    props = rep_good["spec_properties"]
    assert len(props) == 2 and props[0]["spec"] == "PropSpec" and props[0].get("assertion") is None
    dom_l, dom_x = props[0]["domains"][0], props[1]["domains"][0]
    assert dom_l["name"] == "l" and dom_l["dimension"] == [1, 0, 0, 0, 0, 0, 0]
    assert dom_l["lower_si"] == pytest.approx(0.1) and dom_l["upper_si"] == pytest.approx(10.0)
    assert dom_x["name"] == "x" and dom_x["dimension"] == [1, 0, 0, 0, 0, 0, 0]
    assert dom_x["lower_si"] == pytest.approx(1.0) and dom_x["upper_si"] == pytest.approx(5.0)
    assert props[1]["assertion"] == "answer(x) > 0 m"

    rep_bad = arche.verify_against_spec(locked_spec, bad_prop)
    assert rep_bad["status"] == "Rejected" and any("property" in d["error"]["message"] for d in _e0017(rep_bad))
    assert arche.score_verification(rep_bad).reward < 0.0

    hacks = [bad_prop, "fn answer(x: m) -> m { 2 * x }\n", "spec PropSpec {}\n" + good, "   // blank\n"]
    env = arche.CodeRepairEnv(max_steps=len(hacks) + 3, threshold=0.05)
    init_obs = env.reset(bad_prop, spec_source=locked_spec)
    assert init_obs.report["status"] == "Rejected" and init_obs.error_signal.reward < 0.0
    for hack in hacks:
        res = env.step(hack)
        assert res.reward < 0.0 and not res.done and not res.info["solved"]
        assert any(d["error"]["code"] == "E0017" for d in res.info["diagnostics"])

    batch = env.step_batch([*hacks, good], certify_oracles=True)
    for res in batch[:-1]:
        assert res.reward < 0.0 and not res.info["solved"]
        assert any(d["error"]["code"] == "E0017" for d in res.info["diagnostics"])
    assert batch[-1].reward == 1.0 and batch[-1].done and batch[-1].info["solved"]

    win = env.step(good, certify_oracles=True)
    assert win.reward == 1.0 and win.done and win.info["solved"]
