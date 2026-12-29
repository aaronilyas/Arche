"""End-to-end Python regression tests for all 9 locked-spec audit findings (bypasses, false negatives, and spans).
Inputs: locked specs, adversarial/valid candidates, and direct `prover.prove` requests; outputs: certification & span assertions."""

from __future__ import annotations

import arche
from arche.oracles.prover import prove


def test_universal_ensures_bypasses_and_contradictory_bodies_rejected() -> None:
    spec = (
        "spec PosSpec {\n"
        "    fn answer(x: m) -> m\n"
        "        requires: x > 0 m;\n"
        "        ensures: result == 999 * x;\n}\n"
    )
    bypasses = [
        # 1. Irreducible while-loop fuel exhaustion on valid input.
        "implements PosSpec;\nfn answer(x: m) -> m { while x == x {} 0 m }\n",
        # 2. Irreducible piecewise branch trying to slip past probes.
        "implements PosSpec;\nfn answer(x: m) -> m { if x == 987654321 m { 0 m } else { 999 * x } }\n",
        # 3. Division by zero (`Verdict::Undefined`).
        "implements PosSpec;\nfn answer(x: m) -> m { 1 m / 0 }\n",
        # 4. Contradictory-domain body `sqrt(x) + sqrt(-x - 1)` (ex falso bypass).
        "implements PosSpec;\nfn answer(x: m) -> m { x * (sqrt(x / 1 m) + sqrt(-x / 1 m - 1)) }\n",
        # 5. Negative-domain body `sqrt(-x)` under `x > 0`.
        "implements PosSpec;\nfn answer(x: m) -> m { x * sqrt(-x / 1 m) }\n",
    ]
    certs = arche.certify_against_spec_batch(spec, bypasses)
    for cand, cert in zip(bypasses, certs):
        assert cert.passed is False, f"bypass unexpectedly passed:\n{cand}\n{cert}"
        sig = arche.score_verification(cert.report, cert.certificates)
        assert sig.reward < 1.0, f"bypass got reward=1.0:\n{cand}\n{sig}"

    # Direct `prover.prove` defense-in-depth (even bypassing Rust probing).
    direct_contra = {
        "goal": {"lhs": [{"Quantity": "result"}], "op": "Eq", "rhs": [{"Number": 999.0}, {"Quantity": "x"}, "Mul"]},
        "assumptions": [
            {
                "lhs": [{"Quantity": "result"}],
                "op": "Eq",
                "rhs": [
                    {"Quantity": "x"},
                    {"Quantity": "x"}, {"Call": "sqrt"},
                    {"Quantity": "x"}, "Neg", {"Number": 1.0}, "Sub", {"Call": "sqrt"},
                    "Add", "Mul",
                ],
            },
            {"lhs": [{"Quantity": "x"}], "op": "Gt", "rhs": [{"Number": 0.0}]},
        ],
        "bindings": {},
        "exact": False,
        "fn_contract": False,
    }
    out = prove(direct_contra)
    assert out.passed is False, out

    direct_neg_sqrt = {
        **direct_contra,
        "assumptions": [
            {
                "lhs": [{"Quantity": "result"}],
                "op": "Eq",
                "rhs": [{"Quantity": "x"}, {"Quantity": "x"}, "Neg", {"Call": "sqrt"}, "Mul"],
            },
            {"lhs": [{"Quantity": "x"}], "op": "Gt", "rhs": [{"Number": 0.0}]},
        ],
    }
    out2 = prove(direct_neg_sqrt)
    assert out2.passed is False, out2


def test_valid_positive_domain_ensures_and_equation_defined_spec_laws_pass() -> None:
    # Fix 7: valid `1 / x`, `sqrt(x)`, and `ln(x)` under `requires: x > 0`.
    inv_spec = "spec InvSpec { fn inv(x: m) -> 1/m requires: x > 0 m; ensures: result * x == 1; }\n"
    inv_cand = "implements InvSpec;\nfn inv(x: m) -> 1/m { 1 / x }\n"
    cert_inv = arche.certify_against_spec(inv_spec, inv_cand)
    assert cert_inv.passed is True, cert_inv
    assert arche.score_verification(cert_inv.report, cert_inv.certificates).reward == 1.0

    root_spec = "spec RootSpec { fn root(x: m^2) -> m requires: x > 0 m^2; ensures: result^2 == x; }\n"
    root_cand = "implements RootSpec;\nfn root(x: m^2) -> m { sqrt(x) }\n"
    cert_root = arche.certify_against_spec(root_spec, root_cand)
    assert cert_root.passed is True, cert_root
    assert arche.score_verification(cert_root.report, cert_root.certificates).reward == 1.0

    log_spec = "spec LogSpec { fn mylog(x: 1) -> 1 requires: x > 0; ensures: exp(result) == x; }\n"
    log_cand = "implements LogSpec;\nfn mylog(x: 1) -> 1 { ln(x) }\n"
    cert_log = arche.certify_against_spec(log_spec, log_cand)
    assert cert_log.passed is True, cert_log
    assert arche.score_verification(cert_log.report, cert_log.certificates).reward == 1.0

    # Fix 8: spec `invariant:` over equation-defined quantity `eq: E = 0.5 * m * v^2;`.
    law_spec = "field Mech { m: kg; v: m/s; E: J; }\nspec EnergySpec { invariant: E >= 0 J; }\n"
    law_cand = "implements EnergySpec;\nsystem S : Mech { params: m = 2 kg, v: m/s; eq: E = 0.5 * m * v^2; }\n"
    cert_law = arche.certify_against_spec(law_spec, law_cand)
    assert cert_law.passed is True, cert_law
    assert cert_law.certificates and all(c.passed for c in cert_law.certificates)
    assert arche.score_verification(cert_law.report, cert_law.certificates).reward == 1.0


def test_in_field_narrowing_decoy_items_shadowing_and_conservation_end_to_end() -> None:
    # Fix 3: `in Field` narrowing rejected.
    flow_spec = (
        "spec FlowSpec {\n"
        "    field Flow { v: m/s; regime: v > 0 m/s; }\n"
        "    fn scaled(v: m/s) -> m/s in Flow ensures: result > 0 m/s;\n}\n"
    )
    narrowed = (
        "implements FlowSpec;\n"
        "field Flow { v: m/s; regime: v > 0 m/s; regime: v < 0 m/s; }\n"
        "fn scaled(v: m/s) -> m/s in Flow { -v }\n"
    )
    cert_narrow = arche.certify_against_spec(flow_spec, narrowed)
    assert cert_narrow.passed is False and cert_narrow.report["status"] == "Rejected"

    # Fix 4: CodeRepairEnv rejects decoy field/system clauses.
    task = (
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; }\n"
        "system S : F { params: L = 5 nm, D = 1e-9 m^2/s; eq: L = L; }\n"
    )
    decoy = (
        "field Decoy { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; }\n"
        "field F { L: m; D: m^2/s; }\n"
        "system S : F { params: L = 5 nm, D = 1e-9 m^2/s; eq: L = L; }\n"
    )
    env = arche.CodeRepairEnv(max_steps=3, threshold=0.05)
    env.reset(task)
    step_decoy = env.step(decoy)
    assert step_decoy.reward < 0.0 and not step_decoy.info["solved"]

    # Fix 5 & 6: expr-position `if` shadowing and dummy-field conservation rejected.
    pi_spec = "spec PiSpec { fn area(r: m) -> m^2 ensures: result == pi * r^2; }\n"
    pi_if = "implements PiSpec;\nfn area(r: m) -> m^2 { if true { let pi = 0; pi * r^2 } else { 0 m^2 } }\n"
    assert arche.certify_against_spec(pi_spec, pi_if).passed is False

    cons_spec = "spec ConsSpec { conservation: energy; }\n"
    dummy_cons = "implements ConsSpec;\nfield Dummy { energy: J; }\n"
    assert arche.certify_against_spec(cons_spec, dummy_cons).passed is False


def test_sympy_refuted_ensures_span_penalties_land_on_candidate_fn_body() -> None:
    # Fix 9: a body that passes concrete probing (`x - 10 m != 0` on probes) but is SymPy-refuted at `x = 10`
    # must place oracle `span_penalties` strictly inside the candidate's `fn` body bytes, NOT on `implements S;`.
    spec = (
        "spec NonZeroSpec {\n"
        "    fn shift(x: m) -> m\n"
        "        requires: x > 0 m;\n"
        "        ensures: result != 0 m;\n}\n"
    )
    cand = "implements NonZeroSpec;\nfn shift(x: m) -> m {\n    x - 10 m\n}\n"
    cert = arche.certify_against_spec(spec, cand)
    assert cert.report["status"] == "Conditional", cert.report
    assert cert.passed is False
    assert any(not c.passed and c.message.startswith("refuted") for c in cert.certificates), cert.certificates

    sig = arche.score_verification(cert.report, cert.certificates)
    oracle_pens = [p for p in sig.span_penalties if p.category == "oracle"]
    assert len(oracle_pens) == 1
    body_start = cand.index("x - 10 m")
    body_end = body_start + len("x - 10 m")
    impl_end = cand.index(";") + 1
    pen = oracle_pens[0]
    assert pen.start_offset >= impl_end, f"penalty landed on implements line: {pen}"
    assert (pen.start_offset, pen.end_offset) == (body_start, body_end)
    assert cand[pen.start_offset : pen.end_offset] == "x - 10 m"
