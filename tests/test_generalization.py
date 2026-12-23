"""Multi-domain stdlib certification, simulation, error-gated generalization, and CLI integration tests.
Inputs: `stdlib/**/*.arc` files, benchmark suites, and CLI argv; outputs: assertions on reports, dynamics, errors, and exit codes."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest

import arche
from arche import CodeRepairEnv, SystemSimulator
from arche.cli import main as cli_main
from arche.env.benchmarks import (
    BENCHMARK_DOMAINS,
    build_code_repair_suite,
    build_multidomain_suite,
    run_multidomain_benchmark,
)
from arche.library import STDLIB


def test_stdlib_modules_certify_and_execute() -> None:
    arc_files = sorted(STDLIB.rglob("*.arc"))
    expected_relpaths = {
        "core/traits.arc",
        "physics/diffusion.arc",
        "physics/mechanics.arc",
        "physics/thermodynamics.arc",
        "physics/fluids.arc",
        "engineering/circuits.arc",
    }
    assert {p.relative_to(STDLIB).as_posix() for p in arc_files} >= expected_relpaths

    sources = [path.read_text(encoding="utf-8") for path in arc_files]
    certs = arche.certify_batch(sources, timeout=20.0)
    for path, cert in zip(arc_files, certs):
        assert cert.report["diagnostics"] == [], f"{path}: {cert.report['diagnostics']}"
        assert cert.passed, f"{path}: {cert}"

    # Verify executable `fn` helpers across domains.
    mech = (STDLIB / "physics/mechanics.arc").read_text(encoding="utf-8")
    ke = arche.run(mech, "kinetic_energy", {"m": {"value": 2, "unit": "kg"}, "v": {"value": [3, 4, 0], "unit": "m/s"}})
    assert ke["diagnostics"] == [] and ke["value"]["value"] == pytest.approx(25.0)
    mom = arche.run(mech, "momentum", {"m": {"value": 2, "unit": "kg"}, "v": {"value": [1, -2, 3], "unit": "m/s"}})
    assert mom["diagnostics"] == [] and mom["value"]["value"] == pytest.approx([2.0, -4.0, 6.0])
    osc = arche.run(
        mech,
        "step_oscillator",
        {
            "x0": {"value": 0.2, "unit": "m"},
            "v0": {"value": 0, "unit": "m/s"},
            "m": {"value": 2, "unit": "kg"},
            "k_spring": {"value": 18, "unit": "N/m"},
            "c_damp": {"value": 0.4, "unit": "N*s/m"},
            "dt": {"value": 0.01, "unit": "s"},
            "steps": 10,
        },
    )
    assert osc["diagnostics"] == [] and 0.15 < osc["value"]["value"] < 0.2

    thermo = (STDLIB / "physics/thermodynamics.arc").read_text(encoding="utf-8")
    press = arche.run(
        thermo,
        "ideal_gas_pressure",
        {"n_mol": {"value": 1, "unit": "mol"}, "T": {"value": 300, "unit": "K"}, "V": {"value": 0.05, "unit": "m^3"}},
    )
    assert press["diagnostics"] == [] and press["value"]["value"] == pytest.approx(8.314462618 * 300 / 0.05)

    fluids = (STDLIB / "physics/fluids.arc").read_text(encoding="utf-8")
    re_out = arche.run(
        fluids,
        "reynolds_number",
        {
            "rho": {"value": 998, "unit": "kg/m^3"},
            "v": {"value": 0.25, "unit": "m/s"},
            "D_pipe": {"value": 4, "unit": "mm"},
            "mu_visc": {"value": 1e-3, "unit": "Pa*s"},
        },
    )
    assert re_out["diagnostics"] == [] and re_out["value"]["value"] == pytest.approx(998.0)

    circuits = (STDLIB / "engineering/circuits.arc").read_text(encoding="utf-8")
    rc = arche.run(
        circuits,
        "rc_step",
        {
            "V0": {"value": 5, "unit": "V"},
            "R": {"value": 1, "unit": "kOhm"},
            "C": {"value": 10, "unit": "uF"},
            "dt": {"value": 1, "unit": "ms"},
            "steps": 10,
        },
    )
    assert rc["diagnostics"] == [] and rc["value"]["value"] == pytest.approx(5.0 * (0.9**10))

    # Code-repair suite spans all five domains: faulty fails, repaired improves reward cleanly.
    repair_env = CodeRepairEnv(max_steps=2)
    for domain, faulty, fixed in build_code_repair_suite():
        obs = repair_env.reset(faulty)
        assert obs.error_signal.total_error > 0.0, f"{domain} fault was not caught"
        step = repair_env.step(fixed)
        assert step.reward > obs.error_signal.reward, f"{domain} repair did not improve reward"


def test_multidomain_simulator_dynamics_and_idealization_guards() -> None:
    # 1. Diffusion: exponential modal decay.
    diff_sim = SystemSimulator.from_source((STDLIB / "physics/diffusion.arc").read_text(encoding="utf-8"))
    d_res = diff_sim.step({"c": 5.0}, controls={"k": 2e4}, dt=0.5)
    assert d_res.valid and d_res.next_state["c"] == pytest.approx(5.0 * math.exp(-6.7e-10 * (2e4) ** 2 * 0.5), rel=1e-5)

    # 2. Damped oscillator: energy dissipates and relativistic speed triggers `assume:` violation.
    mech_sim = SystemSimulator.from_source((STDLIB / "physics/mechanics.arc").read_text(encoding="utf-8"))
    roll = mech_sim.rollout({"x": 0.2, "v": 0.0}, 10, dt=0.05)
    assert all(r.valid and r.consequences == () for r in roll)
    assert roll[-1].derived["E_mech"] < roll[0].derived["E_mech"]
    fast = mech_sim.step({"x": 0.2, "v": 5.0e6}, dt=1e-4)
    assert fast.valid and any(c.startswith("assumption_violated") for c in fast.consequences)

    # 3. Newton cooling: analytic thermal relaxation + high-pressure ideal-gas `assume:` violation.
    thermo_sim = SystemSimulator.from_source((STDLIB / "physics/thermodynamics.arc").read_text(encoding="utf-8"))
    t_res = thermo_sim.step({"T": 360.0}, dt=2.0)
    expected_t = 300.0 + 60.0 * math.exp(-0.05 * 2.0)
    assert t_res.valid and t_res.next_state["T"] == pytest.approx(expected_t, rel=1e-5)
    assert t_res.regime_margins["sigma >= 0"] > 0.0
    high_p = thermo_sim.step({"T": 360.0}, controls={"V": 1e-4}, dt=0.1)
    assert high_p.valid and any(c.startswith("assumption_violated") for c in high_p.consequences)

    # 4. RC discharge: analytic exponential decay + over-voltage `assume:` violation.
    rc_sim = SystemSimulator.from_source((STDLIB / "engineering/circuits.arc").read_text(encoding="utf-8"), "RCDischarge")
    rc_roll = rc_sim.rollout({"V_cap": 5.0}, 5, dt=1e-3)
    assert rc_roll[-1].valid and rc_roll[-1].next_state["V_cap"] == pytest.approx(5.0 * math.exp(-0.5), rel=1e-5)
    over_v = rc_sim.step({"V_cap": 150.0}, dt=1e-4)
    assert over_v.valid and any(c.startswith("assumption_violated") for c in over_v.consequences)


def test_multidomain_error_gated_generalization() -> None:
    suite = build_multidomain_suite(seed=0)
    assert set(suite) == set(BENCHMARK_DOMAINS) == {"diffusion", "thermodynamics", "circuits", "mechanics"}

    dimless_fns = {
        "diffusion": lambda s: s.controls["D"] * s.controls["k"] ** 2 * s.dt,
        "thermodynamics": lambda s: s.controls["alpha"] * s.dt,
        "circuits": lambda s: s.dt / (s.controls["R"] * s.controls["C"]),
        "mechanics": lambda s: math.sqrt(s.controls["k_spring"] / s.controls["m"]) * s.dt,
    }
    for domain, fn in dimless_fns.items():
        train_d = [fn(sc) for sc in suite[domain].train_scenarios]
        eval_d = [fn(sc) for sc in suite[domain].eval_scenarios]
        assert max(train_d) < min(eval_d), f"{domain} dimensionless overlap: {max(train_d)} vs {min(eval_d)}"

    t0 = time.perf_counter()
    summary = run_multidomain_benchmark(steps=56, seed=0)
    elapsed = time.perf_counter() - t0

    assert [row["domain"] for row in summary["domains"]] == list(BENCHMARK_DOMAINS)
    for row in summary["domains"]:
        assert row["train_after"] < row["train_before"] * 0.5, row
        assert row["eval_after"] < row["eval_before"] * 0.65, row
        assert 0 < row["updates_triggered"] < row["total_steps"], row
    assert summary["mean_eval_after"] < summary["mean_eval_before"] * 0.45
    assert elapsed < 10.0, f"multi-domain benchmark too slow: {elapsed:.2f}s"


def test_cli_subcommands_in_process_and_entrypoint(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    diff_path = str(STDLIB / "physics/diffusion.arc")
    mech_path = str(STDLIB / "physics/mechanics.arc")
    circ_path = str(STDLIB / "engineering/circuits.arc")

    # `arche check` valid + JSON, and rejected exit code.
    assert cli_main(["check", diff_path, "--json"]) == 0
    chk = json.loads(capsys.readouterr().out)
    assert chk["status"] == "Conditional" and chk["diagnostics"] == []

    bad_file = tmp_path / "bad.arc"
    bad_file.write_text("field F { x: m; t: s; } system S : F { params: x = 1 m, t = 2 s; eq: x = t; }\n")
    assert cli_main(["check", str(bad_file)]) == 1
    assert "E0002" in capsys.readouterr().out

    # `arche certify` valid + `-I` search path support + circuits diagram certification.
    assert cli_main(["certify", circ_path, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    (tmp_path / "custom").mkdir()
    (tmp_path / "custom/mod.arc").write_text("trait HasX { x: m; }\n")
    importer = tmp_path / "use_mod.arc"
    importer.write_text("import custom::mod;\nfield F : HasX { regime: x > 0; }\nsystem S : F { params: x = 2 m; }\n")
    assert cli_main(["certify", str(importer), "-I", str(tmp_path), "--json"]) == 0
    cert_out = json.loads(capsys.readouterr().out)
    assert cert_out["passed"] is True

    # `arche run` scalar + vec3 with units + JSON.
    assert (
        cli_main(
            [
                "run",
                mech_path,
                "kinetic_energy",
                "--input",
                "m=2 kg",
                "--input",
                "v=[3, 4, 0] m/s",
                "--json",
            ]
        )
        == 0
    )
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["diagnostics"] == [] and run_out["value"]["value"] == pytest.approx(25.0)
    assert cli_main(["run", mech_path, "kinetic_energy", "--input", "bad_input"]) == 1
    _ = capsys.readouterr()

    # `arche bench` JSON output and invalid-argument error handling across CLI subcommands.
    assert cli_main(["bench", "--steps", "10", "--seed", "0", "--json"]) == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert len(bench_out["domains"]) == 4
    assert bench_out["mean_eval_after"] < bench_out["mean_eval_before"]

    assert cli_main(["bench", "--steps", "0"]) == 1
    assert "error:" in capsys.readouterr().err
    assert cli_main(["bench", "--domains", "bogus"]) == 1
    assert "error:" in capsys.readouterr().err
    assert cli_main(["certify", circ_path, "--timeout", "0"]) == 1
    assert "error:" in capsys.readouterr().err

    # Installed console entrypoint `.venv/bin/arche`.
    arche_bin = Path(sys.executable).with_name("arche")
    assert arche_bin.is_file(), f"missing installed CLI entrypoint at {arche_bin}"
    proc = subprocess.run([str(arche_bin), "check", diff_path], check=False, capture_output=True, text=True)
    assert proc.returncode == 0 and "Conditional" in proc.stdout, proc.stderr + proc.stdout
