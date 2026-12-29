"""PyO3 end-to-end tests for STEM types, rational dimensions, affine temperatures, constants, and while fuel limits.
Inputs: `.arc` source `str`s and Python/JSON inputs; outputs: assertions on `arche.run` / `arche.verify` dicts."""

from fractions import Fraction
import math

import pytest

import arche

STEM_PROGRAM = """
struct Particle {
    mass: kg,
    speed: m/s,
}

enum State {
    Rest,
    Moving(m/s),
}

fn add_rat(a: rat, b: rat) -> rat { a + b }

fn complex_mul(z1: complex<V>, z2: complex<A>) -> complex<W> { z1 * conj(z2) }

fn complex_unitless(z: complex<1>) -> complex<1> { z * z + 1 }

fn particle_ke(p: Particle, st: State) -> (J, int) {
    let v = match st {
        State::Rest => 0 m/s,
        State::Moving(s) => s,
    };
    (0.5 * p.mass * v^2, 1)
}

fn push_sum(xs: List<int>, extra: int) -> List<int> {
    let mut out = xs;
    out.push(extra);
    out
}

fn kepler_scale(a: m) -> m^(3/2) { a^(3/2) }

fn temp_delta(t_hi: K, t_lo: K) -> K { t_hi - t_lo }

fn spin_forever() -> int {
    let mut k: int = 0;
    while true {
        k += 1;
    }
    k
}
"""


def test_pyo3_roundtrip_int_rat_complex_and_native_python_types() -> None:
    assert arche.verify(STEM_PROGRAM)["status"] == "Verified"

    # Native Python `Fraction` and tagged `Rat` dict round-trip losslessly.
    out = arche.run(STEM_PROGRAM, "add_rat", {"a": Fraction(1, 3), "b": {"kind": "Rat", "value": [1, 6]}})
    assert out["diagnostics"] == []
    assert out["value"] == {"kind": "Rat", "value": [1, 2], "dimension": None}
    # Round-trip output back as input: 1/2 + 1/2 = 1/1; large >i64 Fraction also round-trips losslessly.
    twice = arche.run(STEM_PROGRAM, "add_rat", {"a": out["value"], "b": out["value"]})
    assert twice["value"] == {"kind": "Rat", "value": [1, 1], "dimension": None}
    big = Fraction(10**24 + 1, 3)
    big_res = arche.run(STEM_PROGRAM, "add_rat", {"a": big, "b": Fraction(2, 3)})
    assert big_res["value"] == {"kind": "Rat", "value": [str(10**24 + 3), "3"] if (10**24 + 3) % 3 else [str((10**24 + 3) // 3), "1"], "dimension": None}
    big_int = arche.run("fn id_int(n: int) -> int { n }", "id_int", {"n": (1 << 62) + 7})
    assert big_int["value"] == {"kind": "Int", "value": (1 << 62) + 7, "dimension": None}

    # Complex with SI units + native Python `complex`.
    z_v = {"kind": "Complex", "value": {"re": 10.0, "im": 0.0}, "unit": "V"}
    z_i = {"kind": "Complex", "value": {"re": 2.0, "im": -3.0}, "unit": "A"}
    power = arche.run(STEM_PROGRAM, "complex_mul", {"z1": z_v, "z2": z_i})
    assert power["diagnostics"] == []
    assert power["value"]["kind"] == "Complex"
    assert power["value"]["value"] == {"re": 20.0, "im": 30.0}
    assert power["value"]["dimension"] == [2, 1, -3, 0, 0, 0, 0]

    native_c = arche.run(STEM_PROGRAM, "complex_unitless", {"z": complex(0.0, 2.0)})
    assert native_c["diagnostics"] == []
    assert native_c["value"] == {
        "kind": "Complex",
        "value": {"re": -3.0, "im": 0.0},
        "dimension": [0, 0, 0, 0, 0, 0, 0],
    }


def test_pyo3_roundtrip_tuples_structs_enums_and_lists() -> None:
    particle = {
        "kind": "Struct",
        "type": "Particle",
        "value": {
            "mass": {"value": 2.0, "unit": "kg"},
            "speed": {"value": 3.0, "unit": "m/s"},
        },
    }
    moving = {
        "kind": "Enum",
        "type": "State",
        "variant": "Moving",
        "value": [{"value": 4.0, "unit": "m/s"}],
    }
    res = arche.run(STEM_PROGRAM, "particle_ke", {"p": particle, "st": moving})
    assert res["diagnostics"] == []
    assert res["value"] == {
        "kind": "Tuple",
        "value": [
            {"kind": "Scalar", "value": 16.0, "dimension": [2, 1, -2, 0, 0, 0, 0]},
            {"kind": "Int", "value": 1, "dimension": None},
        ],
        "dimension": None,
    }

    # Dynamic List<int> with plain Python list input and round-trip.
    pushed = arche.run(STEM_PROGRAM, "push_sum", {"xs": [10, 20], "extra": 30})
    assert pushed["diagnostics"] == []
    assert pushed["value"] == {
        "kind": "List",
        "value": [
            {"kind": "Int", "value": 10, "dimension": None},
            {"kind": "Int", "value": 20, "dimension": None},
            {"kind": "Int", "value": 30, "dimension": None},
        ],
        "dimension": None,
    }
    again = arche.run(STEM_PROGRAM, "push_sum", {"xs": pushed["value"], "extra": 40})
    assert len(again["value"]["value"]) == 4


def test_pyo3_rational_dimensions_constants_and_affine_temperatures() -> None:
    kep = arche.run(STEM_PROGRAM, "kepler_scale", {"a": {"value": 4.0, "unit": "m"}})
    assert kep["diagnostics"] == []
    assert kep["value"]["value"] == pytest.approx(8.0)
    assert kep["value"]["dimension"] == [[3, 2], 0, 0, 0, 0, 0, 0]

    # Affine temperature inputs (`100 degC` - `32 degF` == `100 K`).
    dt = arche.run(
        STEM_PROGRAM,
        "temp_delta",
        {"t_hi": {"value": 100.0, "unit": "degC"}, "t_lo": {"value": 32.0, "unit": "degF"}},
    )
    assert dt["diagnostics"] == []
    assert dt["value"]["value"] == pytest.approx(100.0)
    assert dt["value"]["dimension"] == [0, 0, 0, 0, 1, 0, 0]

    # Built-in constants and new trig/angle units work end-to-end.
    trig = arche.run("fn f() -> 1 { sin(90 deg) + ln(e) }", "f")
    assert trig["value"]["value"] == pytest.approx(2.0)
    assert math.isclose(
        arche.run("fn c_em() -> m/s { 1 / sqrt(eps_0 * mu_0) }", "c_em")["value"]["value"],
        299_792_458.0,
        rel_tol=1e-12,
    )


def test_pyo3_while_fuel_limit_and_boundary_errors() -> None:
    halted = arche.run(STEM_PROGRAM, "spin_forever", max_steps=1000)
    assert halted["value"] is None
    assert halted["diagnostics"][0]["error"]["code"] == "E0014"
    assert "steps" in halted["diagnostics"][0]["error"]["message"]

    # Affine unit rejected in complex input.
    bad_complex = arche.run(
        STEM_PROGRAM,
        "complex_unitless",
        {"z": {"kind": "Complex", "value": {"re": 1.0, "im": 2.0}, "unit": "degC"}},
    )
    assert bad_complex["value"] is None
    assert bad_complex["diagnostics"][0]["error"]["code"] == "E0014"


def test_soundness_round_parity_codata_chem_and_nested_json_inputs() -> None:
    # Exact >2^53 i64 in plain list and rectangular/ragged List<List<int>> via PyO3.
    nested_src = """
fn first_big(xs: List<int>) -> int { xs[0] }
fn sum_nested(xss: List<List<int>>) -> int {
    let mut s: int = 0;
    for row in xss { s += sum(row); }
    s
}
fn trace2(m: mat2<1>) -> 1 { m[0][0] + m[1][1] }
"""
    big = (1 << 62) + 7
    assert arche.run(nested_src, "first_big", {"xs": [big]})["value"] == {
        "kind": "Int",
        "value": big,
        "dimension": None,
    }
    assert arche.run(nested_src, "sum_nested", {"xss": [[1, 2], [3, 4]]})["value"]["value"] == 10
    assert arche.run(nested_src, "sum_nested", {"xss": [[1, 2], [3]]})["value"]["value"] == 6
    assert arche.run(nested_src, "trace2", {"m": [[1, 2], [3, 4]]})["value"]["value"] == pytest.approx(5.0)

    # Round-half-away-from-zero agrees across Rust, SciPy oracle, SystemSimulator, and DifferentiableSystem.
    round_src = """
field F { x: 1; y: 1; }
system S : F { eq: y = round(x); eq: x = 2.5; eq: y = 3; }
system Neg : F { eq: y = round(x); eq: x = -2.5; eq: y = -3; }
fn r_fn(x: 1) -> 1 { round(x) }
"""
    assert arche.run(round_src, "r_fn", {"x": 2.5})["value"]["value"] == 3.0
    assert arche.run(round_src, "r_fn", {"x": -2.5})["value"]["value"] == -3.0
    cert = arche.certify(round_src, timeout=30.0)
    assert cert.passed, cert
    sim_pos = arche.SystemSimulator.from_source(round_src, "S").step({"x": 2.5}, dt=0.1)
    assert sim_pos.valid and sim_pos.derived["y"] == pytest.approx(3.0)
    assert sim_pos.equation_residuals["y = 3"] == pytest.approx(0.0)
    sim_neg = arche.SystemSimulator.from_source(round_src, "Neg").step({"x": -2.5}, dt=0.1)
    assert sim_neg.valid and sim_neg.derived["y"] == pytest.approx(-3.0)
    assert sim_neg.equation_residuals["y = -3"] == pytest.approx(0.0)
    torch = pytest.importorskip("torch")
    diff = arche.DifferentiableSystem.from_source(round_src, "S")
    out_t = diff({"x": torch.tensor(2.5, dtype=torch.float64)}, dt=0.1)
    assert float(out_t.derived["y"]) == pytest.approx(3.0)
    assert float(out_t.equation_loss) == pytest.approx(0.0)

    # Chemistry CODATA constants + `deg` unit scale certify cleanly through SymPy.
    chem_src = """
network Eyring {
    params: T: K = 300 K;
    species A, B;
    rxn r1: A <-> B [kf = k_B * T / h, kr = k_B * T / h];
    rxn r2: B <-> A [kf = pi * 1 s^-1, kr = pi * 1 s^-1];
    require: detailed_balance;
}
"""
    chem_cert = arche.certify(chem_src, timeout=30.0)
    assert chem_cert.passed, chem_cert

