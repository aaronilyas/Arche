"""End-to-end Python integration tests for fn contracts, first-class system/network queries, and numerical solvers.
Inputs: `.arc` programs via `arche.verify`, `arche.certify`, `arche.run`, and `score_verification`; outputs: pytest assertions."""

from __future__ import annotations

import math

import pytest

import arche
from arche.scoring import score_verification


def test_fn_contracts_verify_certify_score_and_run() -> None:
    src = """
import physics::fluids;

fn checked_drag(rho: kg/m^3, mu_visc: Pa*s, L: m, v_mean: m/s, D_pipe: m, Re: 1) -> N
    in ViscousPipeFlow
    requires: Re * mu_visc == rho * v_mean * D_pipe;
{
    pipe_wall_drag(rho, mu_visc, L, v_mean, D_pipe, Re)
}
"""
    rep = arche.verify(src)
    assert rep["status"] == "Conditional", rep["diagnostics"]
    assert rep["diagnostics"] == []
    fn_obs = [ob for ob in rep["obligations"] if ob.get("function") == "checked_drag"]
    assert len(fn_obs) >= 5
    assert any(ob["kind"] == "Precondition" for ob in fn_obs)
    assert any(ob["kind"] == "Regime" for ob in fn_obs)
    assert any(ob["kind"] == "Assumption" for ob in fn_obs)

    cert = arche.certify(src)
    assert cert.passed, cert.certificates

    # Unsatisfiable contract is refuted by SymPy certification and penalized by scoring.
    unsat = "fn impossible(x: m) -> m requires: x^2 < 0 m^2; { x }"
    cert_unsat = arche.certify(unsat)
    assert not cert_unsat.passed
    assert cert_unsat.certificates[0].message.startswith("refuted:")
    sig = score_verification(cert_unsat.report, cert_unsat.certificates)
    assert sig.breakdown["oracle"] > 0.0

    # Runtime checks on valid vs out-of-regime inputs.
    good_inputs = {
        "rho": {"value": 998.0, "unit": "kg/m^3"},
        "mu_visc": {"value": 1e-3, "unit": "Pa*s"},
        "L": {"value": 1.0, "unit": "m"},
        "v_mean": {"value": 0.25, "unit": "m/s"},
        "D_pipe": {"value": 4.0, "unit": "mm"},
        "Re": 998.0,
    }
    ok = arche.run(src, "checked_drag", good_inputs)
    assert ok["diagnostics"] == []
    assert ok["value"]["dimension"] == [1, 1, -2, 0, 0, 0, 0]

    bad_vel = {**good_inputs, "v_mean": {"value": -0.25, "unit": "m/s"}, "Re": -998.0}
    res_reg = arche.run(src, "checked_drag", bad_vel)
    assert res_reg["value"] is None
    assert res_reg["diagnostics"][0]["error"]["kind"] == "RegimeViolated"

    turbulent = {**good_inputs, "v_mean": {"value": 1.0, "unit": "m/s"}, "Re": 3992.0}
    res_ideal = arche.run(src, "checked_drag", turbulent)
    assert res_ideal["value"] is None
    assert res_ideal["diagnostics"][0]["error"]["kind"] == "IdealizationViolated"


def test_fn_system_simulation_and_methane_combustion_stoichiometry() -> None:
    src = """
import engineering::circuits;
import chemistry::stoichiometry;

network MethaneCombustion {
    species CH4: Methane, O2: Dioxygen, CO2: CarbonDioxide, H2O: Water;
    rxn burn: CH4 + 2 O2 -> CO2 + 2 H2O;
    require: element_balance, charge_balance;
}

fn rc_decay(v0: V, dt: s, steps: int) -> (V, W) {
    let sys = RCDischarge { V_cap: v0 };
    let stepped = simulate(sys, dt, steps);
    (stepped.V_cap, stepped.P_diss)
}

fn combustion_summary() -> (List<List<rat>>, List<kg/mol>, List<List<rat>>, bool) {
    (
        MethaneCombustion.stoichiometry,
        MethaneCombustion.molar_masses,
        MethaneCombustion.conservation_laws,
        MethaneCombustion.is_balanced,
    )
}
"""
    rep = arche.verify(src)
    assert rep["diagnostics"] == [], rep["diagnostics"]

    rc = arche.run(src, "rc_decay", {"v0": {"value": 5.0, "unit": "V"}, "dt": {"value": 0.5, "unit": "ms"}, "steps": 20})
    assert rc["diagnostics"] == []
    v_val, p_val = rc["value"]["value"]
    expected_v = 5.0 * math.exp(-1.0)
    assert v_val["value"] == pytest.approx(expected_v, rel=1e-6)
    assert p_val["value"] == pytest.approx(expected_v**2 / 1000.0, rel=1e-6)

    comb = arche.run(src, "combustion_summary")
    assert comb["diagnostics"] == []
    stoich, masses, laws, balanced = comb["value"]["value"]
    assert [[c["value"] for c in row["value"]] for row in stoich["value"]] == [
        [[-1, 1]],
        [[-2, 1]],
        [[1, 1]],
        [[2, 1]],
    ]
    assert [m["value"] for m in masses["value"]] == pytest.approx([0.016043, 0.031998, 0.044009, 0.018015], rel=1e-4)
    assert len(laws["value"]) == 3
    assert balanced["value"] is True


def test_numerical_solvers_units_accuracy_and_fuel_cap() -> None:
    src = """
fn work_done(F0: N, L: m) -> J {
    integrate(|x: m| -> N { F0 * (1.0 - x / L) }, 0 m, L, 4)
}

fn find_sqrt(area: m^2) -> m {
    solve_root(|x: m| x^2 - area, 0 m, 100 m, 1e-12 m)
}

fn circuit_currents(R: mat2<Ohm>, V: vec2<V>) -> vec2<A> {
    linear_solve(R, V)
}

fn decay_ode(y0: mol/m^3, k: 1/s, dt: s, steps: int) -> mol/m^3 {
    ode_step(|t: s, y: mol/m^3| -> mol/(m^3*s) { -k * y }, y0, 0 s, dt, steps)
}
"""
    assert arche.verify(src)["status"] == "Verified"

    work = arche.run(src, "work_done", {"F0": {"value": 10.0, "unit": "N"}, "L": {"value": 4.0, "unit": "m"}})
    assert work["diagnostics"] == []
    assert work["value"]["value"] == pytest.approx(20.0, rel=1e-12)
    assert work["value"]["dimension"] == [2, 1, -2, 0, 0, 0, 0]

    root = arche.run(src, "find_sqrt", {"area": {"value": 16.0, "unit": "m^2"}})
    assert root["diagnostics"] == []
    assert root["value"]["value"] == pytest.approx(4.0, rel=1e-11)

    curr = arche.run(
        src,
        "circuit_currents",
        {"R": {"value": [[4.0, 1.0], [1.0, 2.0]], "unit": "Ohm"}, "V": {"value": [9.0, 4.0], "unit": "V"}},
    )
    assert curr["diagnostics"] == []
    assert curr["value"]["value"] == pytest.approx([2.0, 1.0], rel=1e-12)
    assert curr["value"]["dimension"] == [0, 0, 0, 1, 0, 0, 0]

    ode = arche.run(
        src,
        "decay_ode",
        {"y0": {"value": 3.0, "unit": "mol/m^3"}, "k": {"value": 0.5, "unit": "s^-1"}, "dt": {"value": 0.05, "unit": "s"}, "steps": 40},
    )
    assert ode["diagnostics"] == []
    assert ode["value"]["value"] == pytest.approx(3.0 * math.exp(-1.0), rel=1e-8)

    # Tight fuel cap cleanly halts excessive ODE steps.
    exhausted = arche.run(
        src,
        "decay_ode",
        {"y0": {"value": 3.0, "unit": "mol/m^3"}, "k": {"value": 0.5, "unit": "s^-1"}, "dt": {"value": 0.01, "unit": "s"}, "steps": 5000},
        max_steps=40,
    )
    assert exhausted["value"] is None
    assert exhausted["diagnostics"][0]["error"]["kind"] == "RuntimeFailed"

    # Compile-time unit error in ode_step derivative dimension is caught statically.
    bad_ode = "fn bad() -> m { ode_step(|t: s, y: m| -> m/s^2 { 1 m/s^2 }, 1 m, 0 s, 0.1 s, 5) }"
    bad_rep = arche.verify(bad_ode)
    assert bad_rep["status"] == "Rejected"
    assert bad_rep["diagnostics"][0]["error"]["code"] == "E0002"


def test_contradictory_fn_contracts_refuted_and_fluids_import_preserves_verified() -> None:
    # Fix #8: contradictory multi-clause preconditions and unsatisfiable rational contracts are refuted.
    contradictions = [
        "fn f(x: m) -> m requires: x == 1 m; requires: x == 2 m; { x }",
        "fn f(x: m) -> m requires: x > 10 m && x < 5 m; { x }",
        "fn f(x: m) -> m requires: x > 10 m; requires: x < 5 m; { x }",
        "fn f(x: m) -> m requires: 1 / x == 0 m^-1; { x }",
        "fn f(x: m) -> m requires: x == 0 m; requires: 1 / x > 0 m^-1; { x }",
        "fn f(x: m, y: m) -> m requires: x > 0 m; requires: y > x; requires: y < 0 m; { x }",
    ]
    for src in contradictions:
        cert = arche.certify(src)
        assert not cert.passed, f"contradictory contract should be refuted: {src}"
        assert any(
            c.message.startswith(("refuted:", "inconsistent")) for c in cert.certificates
        ), f"{src}: {cert.certificates}"

    # Satisfiable rational precondition still passes certification.
    sat = "fn g(x: m) -> m requires: x > 0 m; requires: 1 / x > 0 m^-1; { x }"
    assert arche.certify(sat).passed

    # Fix #9: importing `physics::fluids` in a clean program remains `Verified` with 0 obligations and score == 1.0.
    clean_import = """
import physics::fluids;

fn flow_area(D_pipe: m) -> m^2 {
    0.25 * pi * D_pipe^2
}
"""
    rep = arche.verify(clean_import)
    assert rep["status"] == "Verified", rep
    assert rep["obligations"] == []
    sig = score_verification(rep)
    assert sig.reward == pytest.approx(1.0)
    assert sig.total_error == 0.0
