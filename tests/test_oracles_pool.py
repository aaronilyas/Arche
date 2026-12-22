"""High-signal tests for the parallel worker pool, conservation oracle, SciPy consistency oracle, and scoring.
Inputs: `.arc` programs, stdlib files, and bindings; outputs: assertions on `Certification` and `ErrorSignal`."""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

import arche
from arche import Certificate, certify, certify_batch, score_verification
from arche.oracles import discharge_conservation, sympy_oracle

STDLIB = Path(__file__).parents[1] / "stdlib"


def _diffusion() -> str:
    return arche.load(STDLIB / "physics/diffusion.arc", STDLIB / "core/traits.arc")


def test_certify_batch_parallelism_fault_isolation_and_invalid_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid_sym = "field F { v: m/s; L: m; regime: L >= 0; } system S : F { params: v: m/s, L = v^2 * 3 s^2/m; }"
    valid_static = "field F { L: m; regime: L > 10 nm; } system S : F { params: L = 1 µm; }"
    invalid = "field F { L: m; regime: L > 10 nm; } system S : F { params: L = 2 nm; }"
    tower = (
        "field F { x: 1; y: 1; regime: y >= 0; } "
        "system S : F { params: x: 1, y = ((((x + 3)^99 + 1)^99 + 2)^99 + 3)^99; }"
    )

    # Warm the pool, then verify mixed batch with a timeout isolates the faulty worker cleanly.
    batch = [valid_sym, tower, valid_static, invalid, valid_sym]
    start = time.perf_counter()
    results = certify_batch(batch, timeout=0.6, max_workers=3)
    elapsed = time.perf_counter() - start

    assert [r.passed for r in results] == [True, False, True, False, True]
    assert results[1].certificates[0].message.startswith("timeout")
    assert results[3].certificates == () and results[3].report["status"] == "Rejected"
    assert elapsed < 4.0
    # Pool recovers completely after a worker timeout.
    assert certify(valid_sym, timeout=10.0).passed

    # Invalid-only batches must never touch any SymPy worker.
    def unreachable(*_: object, **__: object) -> bytes:
        raise AssertionError("oracle worker should not be invoked for rejected programs")

    monkeypatch.setattr(sympy_oracle._worker, "request", unreachable)
    monkeypatch.setattr(sympy_oracle._pool, "request", unreachable)
    rejected = certify_batch([invalid, invalid], max_workers=2)
    assert all(not r.passed and r.certificates == () for r in rejected)


def test_conservation_oracle_balanced_unilateral_and_bound_flux() -> None:
    balanced = """
    trait Conserves { I: A; }
    diagram Circuit {
        node supply (out: A);
        node junction : Conserves (in i: A, out a: A, out b: A);
        node load (in a: A, in b: A);
        wire supply.out -> junction.i;
        wire junction.a -> load.a;
        wire junction.b -> load.b;
    }
    """
    res = certify(balanced)
    assert res.passed
    assert len(res.conservation_certificates) == 1
    assert res.conservation_certificates[0].passed
    assert res.conservation_certificates[0].residual == 0.0

    # Numeric bindings propagated across 1-to-1 wires: balanced passes, imbalanced gives exact residual.
    ok_bound = certify(balanced, system_bindings={"supply.out": 5.0, "load.a": 2.0, "load.b": 3.0})
    assert ok_bound.passed and ok_bound.conservation_certificates[0].residual == 0.0
    bad_bound = certify(balanced, system_bindings={"supply.out": 5.0, "load.a": 2.0, "load.b": 1.0})
    assert not bad_bound.passed
    assert bad_bound.conservation_certificates[0].residual == pytest.approx(2.0)

    # Unilateral source and unilateral sink claiming `Conserves` must fail with non-zero residual.
    unilateral_source = """
    trait Conserves { I: A; }
    diagram BadSource {
        node src : Conserves (out o: A);
        node sink (in i: A);
        wire src.o -> sink.i;
    }
    """
    unilateral_sink = """
    trait Conserves { I: A; }
    diagram BadSink {
        node src (out a: A, out b: A);
        node snk : Conserves (in a: A, in b: A);
        wire src.a -> snk.a;
        wire src.b -> snk.b;
    }
    """
    src_cert = certify(unilateral_source)
    snk_cert = certify(unilateral_sink)
    assert not src_cert.passed and src_cert.conservation_certificates[0].message.startswith("refuted")
    assert src_cert.conservation_certificates[0].residual == pytest.approx(-1.0)
    assert not snk_cert.passed and snk_cert.conservation_certificates[0].message.startswith("refuted")
    assert snk_cert.conservation_certificates[0].residual == pytest.approx(2.0)

    # Direct call with empty list returns empty tuple.
    assert discharge_conservation([]) == ()


def test_scipy_oracle_catches_contradictory_static_regime_equations() -> None:
    # Free-scalar contradiction with statically satisfied regime (`obligations` is empty).
    contradictory_free = """
    field F { L: m; x: m; regime: L > 0 m; }
    system S : F {
        params: L = 1 m, x: m;
        eq: x = 1 m;
        eq: x = 2 m;
    }
    """
    res_free = certify(contradictory_free)
    assert res_free.report["obligations"] == []
    assert not res_free.passed
    assert len(res_free.consistency_certificates) == 1
    assert res_free.consistency_certificates[0].message.startswith("refuted")
    assert res_free.consistency_certificates[0].residual == pytest.approx(1.0)

    # Nano/micro SI-scale bound contradiction must not be masked by a 1.0 floor.
    bound_nano = """
    field F { D: m^2/s; regime: D > 0; }
    system S : F {
        params: D = 6.7e-10 m^2/s;
        eq: D = 1.0e-10 m^2/s;
    }
    """
    res_nano = certify(bound_nano)
    assert not res_nano.passed
    assert res_nano.consistency_certificates[0].residual == pytest.approx(5.7e-10)

    # Nonlinear impossible & asymptotic zero equations must be refuted.
    impossible = "field F { x: 1; } system S : F { params: x: 1; eq: x^2 + 1 = 0; }"
    asymptotic = "field F { x: 1; } system S : F { params: x: 1; eq: 1 / x = 0; }"
    assert not certify(impossible).passed
    assert not certify(asymptotic).passed

    # Valid coupled algebraic equations must pass with zero residual.
    consistent = """
    field F { x: m; y: m; }
    system S : F {
        params: x: m, y: m;
        eq: x + y = 3 m;
        eq: x - y = 1 m;
    }
    """
    res_ok = certify(consistent)
    assert res_ok.passed
    assert res_ok.consistency_certificates[0].residual == 0.0


def test_diffusion_pde_and_mixed_batch_certification() -> None:
    valid_pde = _diffusion()
    uphill_pde = valid_pde.replace("J = -D *", "J = D *")
    contradictory_pde = valid_pde.replace("eq: sigma = -J * grad(mu) / T;", "eq: sigma = -J * grad(mu) / T;\n    eq: L = 200 µm;")

    results = certify_batch([valid_pde, uphill_pde, contradictory_pde], timeout=30.0, max_workers=3)
    assert results[0].passed
    assert results[0].consistency_certificates[0].passed
    assert not results[1].passed and results[1].consistency_certificates[0].passed
    assert not results[2].passed and not results[2].consistency_certificates[0].passed
    assert abs(results[2].consistency_certificates[0].residual or 0.0) == pytest.approx(1e-4)


def test_scoring_integrates_conservation_and_consistency_certificates() -> None:
    conservation_src = (
        "trait Conserves { I: A; }\n"
        "diagram D { node a (out: A); node j : Conserves (in i: A, out o: A); node b (in: A); "
        "wire a.out -> j.i; wire j.o -> b.in; }"
    )
    cons_report = arche.verify(conservation_src)

    # Proved conservation clears conservation error completely -> reward == 1.0.
    passed_sig = score_verification(
        cons_report, conservation_certificates=(Certificate(True, 0.0, "proved: balanced"),)
    )
    assert passed_sig.breakdown["conservation"] == 0.0
    assert passed_sig.total_error == 0.0 and passed_sig.reward == 1.0

    # Refuted conservation scales monotonically with flux residual.
    mild_fail = score_verification(
        cons_report, conservation_certificates=(Certificate(False, 1.0, "refuted: imbalance"),)
    )
    severe_fail = score_verification(
        cons_report, conservation_certificates=(Certificate(False, 50.0, "refuted: imbalance"),)
    )
    assert 0.0 < mild_fail.breakdown["conservation"] < severe_fail.breakdown["conservation"]
    assert mild_fail.reward > severe_fail.reward
    assert any(p.kind == "ConservationViolated" for p in mild_fail.span_penalties)

    # Failed consistency certificate penalizes the oracle category with span attribution.
    eq_src = "field F { x: m; } system S : F { params: x: m; eq: x = 1 m; eq: x = 2 m; }"
    eq_cert = certify(eq_src)
    eq_sig = score_verification(eq_cert.report, consistency_certificates=eq_cert.consistency_certificates)
    assert eq_sig.breakdown["oracle"] > 0.0
    assert eq_sig.reward < 0.65
    assert math.isclose(sum(p.weight for p in eq_sig.span_penalties), 1.0)
    assert eq_sig.span_penalties[0].kind == "EquationInconsistent"
