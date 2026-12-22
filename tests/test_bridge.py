"""Integration tests of the Python API: native verification, batching, the SymPy oracle, and the stdlib.
Inputs: `.arc` source `str`s and `stdlib/` files; outputs: assertions on reports and certificates."""

import os
import threading
import time
from pathlib import Path

import pytest

import arche
from arche.oracles import discharge, sympy_oracle

STDLIB = Path(__file__).parents[1] / "stdlib"
PROGRAM = """
field Channel {{ L: m; v: m/s; regime: {regime}; }}
system Pipe : Channel {{ params: {params}; }}
"""


def program(params: str, regime: str = "L > 10 nm") -> str:
    return PROGRAM.format(params=params, regime=regime)


def diffusion() -> str:
    return arche.load(STDLIB / "physics/diffusion.arc", STDLIB / "core/traits.arc")


def test_verify_passes_and_fails() -> None:
    assert arche.verify(program("L = 1 µm"))["status"] == "Verified"

    source = program("L = 2 nm")
    report = arche.verify(source)
    assert report["status"] == "Rejected"
    [diagnostic] = report["diagnostics"]
    assert (diagnostic["error"]["code"], diagnostic["error"]["kind"]) == ("E0004", "RegimeViolated")
    assert diagnostic["span"]["start"]["line"] == 3


def test_verify_batch_is_parallel_and_releases_the_gil() -> None:
    # Costly to check but quick to report, so that nearly all the time is spent in Rust.
    padding = "\n".join(f"system S{i} : Channel {{ params: L = {i + 1} m; }}" for i in range(1500))
    sources = [program("L = 2 nm" if i % 7 == 0 else "L = 1 m") + padding for i in range(50)]
    ticks: list[float] = []
    done = threading.Event()

    def tick() -> None:
        while not done.wait(0.0005):
            ticks.append(time.perf_counter())

    ticker = threading.Thread(target=tick)
    ticker.start()
    start, cpu_start = time.perf_counter(), time.process_time()
    reports = arche.verify_batch(sources)
    end, cpu = time.perf_counter(), time.process_time() - cpu_start
    done.set()
    ticker.join()

    assert [r["status"] == "Rejected" for r in reports] == [i % 7 == 0 for i in range(50)]
    assert reports[0] == arche.verify(sources[0])
    # Holding the GIL would freeze the other thread for nearly the whole call.
    moments = [start, *(t for t in ticks if start < t < end), end]
    longest_freeze = max(b - a for a, b in zip(moments, moments[1:]))
    assert longest_freeze < (end - start) / 2
    if (os.cpu_count() or 1) >= 4:
        assert cpu > 1.5 * (end - start), "the batch used no more than one core"


def test_sympy_oracle_discharges_obligations_soundly() -> None:
    def certificate(params: str, regime: str, timeout: float = 30.0) -> arche.Certificate:
        [obligation] = arche.verify(program(params, regime))["obligations"]
        return discharge(obligation, timeout)

    # An inequality that holds for all v, and an equivalence.
    assert certificate("v: m/s, L = v^2 * 3 s^2/m", "L >= 0").passed
    proof = certificate("v: m/s, a = 2 * v, b = (v + a) - v", "a == b")
    assert proof.passed and proof.residual == 0.0
    # Neither a counterexample, a division by a possible zero, nor a contradiction may pass.
    assert certificate("L: m", "L > 10 nm").message.startswith("refuted")
    assert certificate("L: m", "L / L == 1").message.startswith("undecided")
    contradiction = "v: m/s; eq: v = 1 m/s; eq: v = 2 m/s"
    assert certificate(contradiction, "v > 0").message.startswith("inconsistent")

    # A hanging proof is killed in time, and the oracle works again afterwards.
    assert certificate("L: m", "L^2 >= 0").passed
    tower = "x: 1, y = ((((x + 3)^99 + 1)^99 + 2)^99 + 3)^99"
    start = time.perf_counter()
    assert certificate(tower, "y >= 0", timeout=0.5).message.startswith("timeout")
    assert time.perf_counter() - start < 2.0
    assert certificate("L: m", "L^2 >= 0").passed


def test_diffusion_is_certified_end_to_end() -> None:
    result = arche.certify(diffusion(), timeout=30.0)
    assert result.report["status"] == "Conditional" and result.report["diagnostics"] == []
    regimes = [obligation["regime"] for obligation in result.report["obligations"]]
    assert regimes == ["decay >= 0", "sigma >= 0"]
    assert result.passed, result.certificates

    # Uphill diffusion type-checks, but violates the second law.
    uphill = arche.certify(diffusion().replace("J = -D *", "J = D *"), timeout=30.0)
    assert uphill.report["diagnostics"] == [] and not uphill.passed


@pytest.mark.parametrize(
    ("valid", "invalid", "code"),
    [
        ("D = 6.7e-10 m^2/s", "D = 6.7e-10 m/s", "E0002"),
        ("L = 100 µm", "L = 1 nm", "E0004"),
    ],
)
def test_invalid_programs_never_reach_the_oracle(
    valid: str, invalid: str, code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(*_: object) -> bytes:
        raise AssertionError("the oracle was invoked")

    monkeypatch.setattr(sympy_oracle._worker, "request", unreachable)
    source = diffusion().replace(valid, invalid)
    elapsed = []
    for _ in range(20):
        start = time.perf_counter()
        result = arche.certify(source)
        elapsed.append(time.perf_counter() - start)
    assert not result.passed and result.certificates == ()
    assert [d["error"]["code"] for d in result.report["diagnostics"]] == [code]
    # The fastest run is the one least disturbed by other processes.
    assert min(elapsed) < 1e-3
