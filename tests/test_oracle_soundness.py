"""Regression tests for oracle soundness, worker-pool isolation/lifecycle, and Rust-owned diagram topology.
Inputs: `.arc` programs, stdlib imports, bindings, and `WorkerPool` instances; outputs: assertions on verdicts and pool invariants."""

from __future__ import annotations

import gc
import os
import threading
import time

import pytest

import arche
from arche import certify
from arche.oracles import WorkerPool, discharge_conservation, sympy_oracle
from arche.oracles import worker_process as wp_mod


def test_consistency_oracle_soundness_and_verdicts() -> None:
    # Domain-undefined equations must NEVER falsely return passed=True.
    bad_ln = certify("field F { x: 1; } system S : F { params: x: 1; eq: ln(-1 - x^2) = 0; }")
    bad_sqrt = certify("field F { x: 1; } system S : F { params: x: 1; eq: sqrt(-1 - x^2) = 0; }")
    assert not bad_ln.passed and bad_ln.consistency_certificates[0].message.startswith("refuted")
    assert not bad_sqrt.passed and bad_sqrt.consistency_certificates[0].message.startswith("refuted")

    # Contradictory algebraic equations alongside a derivative must be caught and rejected.
    deriv_ln = certify(
        "field F { c: mol/m^3; x: 1; } "
        "system S : F { params: c: mol/m^3, x: 1; eq: ddt(c) = 0 mol/m^3/s; eq: ln(x) = 1; eq: x = -1; }"
    )
    deriv_trig = certify(
        "field F { c: mol/m^3; x: 1; y: 1; } "
        "system S : F { params: c: mol/m^3, x: 1, y: 1; eq: ddt(c) = 0 mol/m^3/s; eq: sin(x) + cos(y) = 3; }"
    )
    assert not deriv_ln.passed and deriv_ln.consistency_certificates[0].message.startswith("refuted")
    assert not deriv_trig.passed and deriv_trig.consistency_certificates[0].message.startswith("refuted")

    # Satisfiable nonlinear equation far from fixed seeds must return "undecided", NOT "refuted".
    far_root = certify("field F { x: 1; } system S : F { params: x: 1; eq: 1 / (1 + (x - 100)^4) = 1; }")
    assert not far_root.passed
    assert far_root.consistency_certificates[0].message.startswith("undecided")

    # Asymptotic zero 1 / x = 0 has a proved real-domain contradiction -> "refuted".
    asymp = certify("field F { x: 1; } system S : F { params: x: 1; eq: 1 / x = 0; }")
    assert not asymp.passed
    assert asymp.consistency_certificates[0].message.startswith("refuted")


def test_consistency_timeout_enforced_in_worker_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    hard = "field F { x: 1; } system S : F { params: x: 1; eq: exp(-((x - 50)^2)) = 1; }"
    start = time.perf_counter()
    res = certify(hard, timeout=0.5)
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"hard consistency check hung for {elapsed:.2f}s"
    assert not res.passed
    msg = res.consistency_certificates[0].message
    assert msg.startswith(("timeout", "undecided")), msg

    # Pool recovers cleanly after consistency timeout.
    ok = certify("field F { x: 1; y: 1; } system S : F { params: x: 1, y: 1; eq: x + y = 2; eq: x - y = 0; }")
    assert ok.passed

    # Rejected programs must still never touch any worker.
    def unreachable(*_: object, **__: object) -> bytes:
        raise AssertionError("worker should not be invoked for rejected program")

    monkeypatch.setattr(sympy_oracle._worker, "request", unreachable)
    monkeypatch.setattr(sympy_oracle._pool, "request", unreachable)
    bad = certify("field F { L: m; regime: L > 10 nm; } system S : F { params: L = 1 nm; }")
    assert not bad.passed and bad.consistency_certificates == ()


def test_conservation_imported_hyperedge_nanoscale_and_unbound() -> None:
    # 1. Imported diagram wires come from arche-core: imbalance caught with exact residual 3.0.
    imp_bad = certify(
        "import engineering::circuits;",
        system_bindings={"supply.i": 5.0, "r_load.i": 1.0, "c_load.i": 1.0},
    )
    assert not imp_bad.passed
    assert len(imp_bad.conservation_certificates) == 1
    assert imp_bad.conservation_certificates[0].residual == pytest.approx(3.0)
    assert imp_bad.conservation_certificates[0].message.startswith("refuted")

    # Unbound imported diagram preserves passed=True, residual=0.0, with honest unbound wording.
    imp_unbound = certify("import engineering::circuits;")
    assert imp_unbound.passed and imp_unbound.conservation_certificates[0].residual == 0.0
    assert imp_unbound.conservation_certificates[0].message.startswith("structurally feasible (unbound):")

    # 2. Nano-scale (1e-10 A) imbalance must NOT be masked by a 1.0 tolerance floor.
    chained_nano = """
    trait Conserves { I: A; }
    diagram Chain {
        node src (out: A);
        node j1 : Conserves (in i: A, out a: A, out b: A);
        node j2 : Conserves (in a: A, in b: A, out o: A);
        node dst (in: A);
        wire src.out -> j1.i;
        wire j1.a -> j2.a;
        wire j1.b -> j2.b;
        wire j2.o -> dst.in;
    }
    """
    nano_bad = certify(chained_nano, system_bindings={"src.out": 1e-10, "dst.in": 0.0})
    assert not nano_bad.passed
    assert any(not c.passed and (c.residual or 0.0) > 0.0 for c in nano_bad.conservation_certificates)
    nano_ok = certify(chained_nano, system_bindings={"src.out": 1e-10, "dst.in": 1e-10})
    assert nano_ok.passed

    # 3. Hyperedge wire (`s1.out, s2.out -> j.i`) conservation: balanced passes, imbalanced fails.
    hyper = """
    trait Conserves { I: A; }
    diagram Merge {
        node s1 (out: A);
        node s2 (out: A);
        node j : Conserves (in i: A, out o: A);
        node dst (in: A);
        wire s1.out, s2.out -> j.i;
        wire j.o -> dst.in;
    }
    """
    assert certify(hyper, system_bindings={"s1.out": 2.0, "s2.out": 3.0, "dst.in": 5.0}).passed
    hyper_bad = certify(hyper, system_bindings={"s1.out": 2.0, "s2.out": 3.0, "dst.in": 4.0})
    assert not hyper_bad.passed
    assert hyper_bad.conservation_certificates[0].residual == pytest.approx(1.0)

    # Direct caller passing `source` without `diagram_wires` resolves wires via `arche._native.verify`.
    rep = arche.verify(hyper)
    direct = discharge_conservation(
        rep["conservation"], source=hyper, system_bindings={"s1.out": 2.0, "s2.out": 3.0, "dst.in": 4.0}
    )
    assert not direct[0].passed and direct[0].residual == pytest.approx(1.0)


def test_worker_pool_no_ratchet_no_fork_leak_and_safe_close(monkeypatch: pytest.MonkeyPatch) -> None:
    # Instantiating WorkerProcess must NOT call os.register_at_fork per instance, and GC reclaims them.
    if hasattr(os, "register_at_fork"):
        def forbid_fork_register(*_: object, **__: object) -> None:
            raise AssertionError("WorkerProcess.__init__ must not register per-instance fork hooks")

        monkeypatch.setattr(os, "register_at_fork", forbid_fork_register)

    before_count = len(wp_mod._LIVE_WORKERS)
    ephemeral = [wp_mod.WorkerProcess("arche.oracles.sympy_worker") for _ in range(5)]
    assert len(wp_mod._LIVE_WORKERS) >= before_count + 5
    ephemeral.clear()
    gc.collect()
    assert len(wp_mod._LIVE_WORKERS) <= before_count

    # Temporarily raising `max_workers` in `map_requests` must NOT ratchet `pool.max_workers` or leak idle workers.
    ob = arche.verify("field F { x: 1; regime: x^2 >= 0; } system S : F { params: x: 1; }")["obligations"][0]
    line = sympy_oracle._encode_request(ob, 5.0)
    pool = WorkerPool("arche.oracles.sympy_worker", max_workers=1)
    try:
        outcomes = pool.map_requests([line, line, line], timeout=10.0, max_workers=3)
        assert len(outcomes) == 3 and all(err is None for _, err in outcomes)
        assert pool.max_workers == 1
        assert pool.active_worker_count() <= 1

        # Concurrent close() while a request is in flight terminates cleanly without hanging or deadlocking.
        tower_ob = arche.verify(
            "field F { x: 1; y: 1; regime: y >= 0; } "
            "system S : F { params: x: 1, y = ((((x + 3)^99 + 1)^99 + 2)^99 + 3)^99; }"
        )["obligations"][0]
        slow_line = sympy_oracle._encode_request(tower_ob, 10.0)
        errors: list[Exception] = []

        def run_slow() -> None:
            try:
                pool.request(slow_line, 10.0)
            except Exception as err:
                errors.append(err)

        worker_thread = threading.Thread(target=run_slow)
        worker_thread.start()
        time.sleep(0.15)
        t0 = time.perf_counter()
        pool.close()
        worker_thread.join(timeout=3.0)
        assert not worker_thread.is_alive()
        assert time.perf_counter() - t0 < 2.0
        assert errors and isinstance(errors[0], (wp_mod.WorkerError, TimeoutError))
    finally:
        pool.close()
