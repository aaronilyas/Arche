"""Tests of imports and of running `.arc` functions through the Python API.
Inputs: `.arc` source `str`s, temporary modules, and Python inputs; outputs: assertions on reports and run outcomes."""

from pathlib import Path

import pytest

import arche

MECHANICS = """
fn kinetic_energy(m: kg, v: vec3<m/s>) -> J {
    let speed = norm(v);
    0.5 * m * speed^2
}

fn rotate(m: mat2<1>, v: vec2<m>) -> vec2<m> { m * v }

fn is_slow(v: m/s) -> bool { v < 0.01 * 3e8 m/s }

// Explicit Euler for dx/dt = -k * x.
fn decay(x0: mol/m^3, k: 1/s, dt: s, steps: 1) -> mol/m^3 {
    let mut x = x0;
    for i in 0..steps { x = x - k * x * dt; }
    x
}
"""


def test_imports_resolve_against_the_stdlib_and_given_paths(tmp_path: Path) -> None:
    source = """import core::traits;
field Leaky : Conserves + HasDiffusion { regime: D > 0; }
system Slab : Leaky { params: D = 1e-9 m^2/s; eq: J = -D * grad(c); }
"""
    report = arche.verify(source)
    assert report["status"] == "Verified", report["diagnostics"]
    assert arche.verify(source, search_paths=[]) == report
    assert arche.certify("import physics::diffusion;", timeout=30.0).passed

    # The caller's modules come before those of the standard library, and errors in them point to the import.
    (tmp_path / "core").mkdir()
    (tmp_path / "core/traits.arc").write_text("\ntrait Conserves { J: furlong; }\n")
    [shadowed, original] = arche.verify_batch([source, "fn f() -> 1 { 1 }"], search_paths=[tmp_path])
    assert original["status"] == "Verified"
    unknown_unit = shadowed["diagnostics"][0]
    assert unknown_unit["error"]["kind"] == "UnresolvedName"
    assert unknown_unit["span"]["start"]["line"] == 1
    assert unknown_unit["origin"]["module"] == "core::traits"
    assert unknown_unit["origin"]["span"]["start"] == {"offset": 22, "line": 2, "column": 22}


def test_run_converts_values_and_units_both_ways() -> None:
    velocity = {"value": [3, 4, 0], "unit": "km/s"}
    outcome = arche.run(MECHANICS, "kinetic_energy", {"m": {"value": 2, "unit": "g"}, "v": velocity})
    assert outcome["diagnostics"] == []
    assert outcome["value"]["kind"] == "Scalar"
    assert outcome["value"]["value"] == pytest.approx(25e3)
    assert outcome["value"]["dimension"] == [2, 1, -2, 0, 0, 0, 0]

    point = {"value": [1.0, 2.0], "unit": "m"}
    once = arche.run(MECHANICS, "rotate", {"m": [[0, -1], [1, 0]], "v": point})["value"]
    assert once == {"kind": "Vector", "value": [-2.0, 1.0], "dimension": [1, 0, 0, 0, 0, 0, 0]}
    # Outcomes can be passed on.
    twice = arche.run(MECHANICS, "rotate", {"m": [[0, -1], [1, 0]], "v": once})["value"]
    assert twice["value"] == [-1.0, -2.0]

    slow = arche.run(MECHANICS, "is_slow", {"v": {"value": 3, "unit": "km/s"}})["value"]
    assert slow == {"kind": "Bool", "value": True, "dimension": None}


def test_run_steps_in_time_and_reports_errors() -> None:
    inputs = {
        "x0": {"value": 5, "unit": "mol/m^3"},
        "k": {"value": 2, "unit": "1/s"},
        "dt": {"value": 1, "unit": "ms"},
        "steps": 500,
    }
    outcome = arche.run(MECHANICS, "decay", inputs)
    assert outcome["value"]["value"] == pytest.approx(5 * (1 - 2e-3) ** 500, rel=1e-12)

    def kinds(**changes: object) -> list[str]:
        outcome = arche.run(MECHANICS, "decay", {**inputs, **changes})
        assert outcome["value"] is None
        return [d["error"]["kind"] for d in outcome["diagnostics"]]

    assert kinds(k=2) == ["UnitMismatch"]
    assert kinds(dt=[1, 2]) == ["TypeMismatch"]
    assert kinds(dt={"value": 1, "unit": "furlong"}) == ["RuntimeFailed"]
    assert kinds(steps=1e12) == ["RuntimeFailed"]
    assert kinds(steps=float("nan")) == ["RuntimeFailed"]
    assert kinds(steps=float("inf")) == ["RuntimeFailed"]
    assert kinds(steps=object()) == ["RuntimeFailed"]
    assert arche.run("import core::nothing;", "f")["diagnostics"][0]["error"]["kind"] == "ImportFailed"
