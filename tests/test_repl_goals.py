"""High-signal tests for Lean-style goal extraction, CLI workflows, JSON-RPC Goal Server, and CodeRepairEnv goals.
Inputs: `.arc` programs, specs, CLI argv, Unix sockets; outputs: assertions on goals, RPC responses, and env episodes."""

from __future__ import annotations

import json
import math
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import arche
from arche import (
    ArcheRpcClient,
    ArcheRpcError,
    ArcheRpcServer,
    CodeRepairEnv,
    extract_goals,
    format_goals_text,
    rpc_call,
)
from arche.cli import main as cli_main
from arche.library import STDLIB

ODE_GOOD = """
derive decay(y0: m, k: Hz, t: s) -> m
  requires: y0 > 0 m, k > 0 Hz
{
  step y = y0 * exp(-k * t) by: definition;
  step ddt(y) == -k * y     by: calculus;
  conclude y
}
"""

ODE_SPEC = """
spec DecaySpec {
  derive decay(y0: m, k: Hz, t: s) -> m
    requires: y0 > 0 m, k > 0 Hz
    ensures: result == y0 * exp(-k * t);
}
"""

PROP_SPEC = """
spec PropSpec {
  fn answer(x: m) -> m;
  property: forall x in 1 m .. 5 m => answer(x) > 0 m;
}
"""

STEM_SRC = """
struct Particle { mass: kg, speed: m/s, }
fn add_rat(a: rat, b: rat) -> rat { a + b }
fn complex_mul(z1: complex<V>, z2: complex<A>) -> complex<W> { z1 * conj(z2) }
fn make_pair(p: Particle) -> (J, int) { (0.5 * p.mass * p.speed^2, 1) }
fn spin() -> int { let mut k: int = 0; while true { k += 1; } k }
"""


def test_extract_goals_solved_open_and_refuted_cases() -> None:
    # 1. Clean verified program -> solved with zero open/refuted goals.
    clean = "field F { L: m; regime: L > 10 nm; }\nsystem S : F { params: L = 100 um; }\n"
    g_clean = extract_goals(arche.verify(clean))
    assert g_clean["status"] == "solved" and g_clean["open_count"] == 0 and g_clean["refuted_count"] == 0
    assert g_clean["derive_goals"] == [] and g_clean["obligations"] == [] and g_clean["reward"] == pytest.approx(1.0)

    # 2. Open Tier-2 obligations: ODE `derive`, `ensures:`, `regime:`, and `conservation:` -> solved after certify.
    g_ode_open = extract_goals(arche.verify(ODE_GOOD))
    assert g_ode_open["status"] == "open_goals" and g_ode_open["open_count"] >= 1
    assert any(s["status"] == "Undecided" and s["line"] is not None for s in g_ode_open["derive_goals"])
    assert any("--certify" in h for h in g_ode_open["hints"])
    ode_cert = arche.certify(ODE_GOOD)
    g_ode_done = extract_goals(ode_cert.report, ode_cert)
    assert g_ode_done["status"] == "solved" and g_ode_done["certified"] is True and g_ode_done["derive_goals"] == []

    ens_spec = "spec DoubleSpec { fn f(k: 1) -> 1 ensures: result == 2 * k; }\n"
    ens_cand = "implements DoubleSpec;\nfn f(k: 1) -> 1 { k + k }\n"
    g_ens_open = extract_goals(arche.verify_against_spec(ens_spec, ens_cand))
    assert g_ens_open["status"] == "open_goals" and any(o["kind"] == "ensures" for o in g_ens_open["obligations"])
    ens_cert = arche.certify_against_spec(ens_spec, ens_cand)
    assert extract_goals(ens_cert.report, ens_cert)["status"] == "solved"

    circ_src = (STDLIB / "engineering/circuits.arc").read_text(encoding="utf-8")
    g_circ_open = extract_goals(arche.verify(circ_src))
    ob_kinds = {o["kind"] for o in g_circ_open["obligations"]}
    assert g_circ_open["status"] == "open_goals" and {"regime", "conservation"} <= ob_kinds
    circ_cert = arche.certify(circ_src)
    assert extract_goals(circ_cert.report, circ_cert)["status"] == "solved"

    # 3. Refuted `derive`, `property:`, `ensures:`, and `regime:` carry spans and counterexamples.
    bad_drv = (
        "derive period(l: m, g: m/s^2) -> s requires: l > 0 m, g > 0 m/s^2 {\n"
        "  step omega = sqrt(g / l) by: definition;\n"
        "  step T = 2 * pi / omega by: algebra;\n"
        "  step = 4 * pi * sqrt(l / g) by: algebra;\n"
        "  conclude T\n}\n"
    )
    g_bad_drv = extract_goals(arche.verify(bad_drv))
    assert g_bad_drv["status"] == "failed" and g_bad_drv["counterexamples"]
    ref_step = next(s for s in g_bad_drv["derive_goals"] if s["status"] == "Refuted")
    assert ref_step["line"] == 4 and ref_step["column"] is not None and ref_step["counterexample"] is not None
    txt = format_goals_text(g_bad_drv, filename="period.arc")
    assert "[derive:Refuted]" in txt and "counterexample:" in txt

    g_bad_prop = extract_goals(arche.verify_against_spec(PROP_SPEC, "implements PropSpec;\nfn answer(x: m) -> m { -x }\n"))
    assert g_bad_prop["status"] == "failed" and g_bad_prop["counterexamples"]
    assert any(o["kind"] == "property" and o["status"] == "refuted" and o["line"] is not None for o in g_bad_prop["obligations"])

    g_bad_ens = extract_goals(arche.verify_against_spec(ens_spec, "implements DoubleSpec;\nfn f(k: 1) -> 1 { k }\n"))
    assert g_bad_ens["status"] == "failed" and g_bad_ens["counterexamples"]
    assert any(o["kind"] == "ensures" and o["status"] == "refuted" for o in g_bad_ens["obligations"])

    bad_reg = "field F { L: m; regime: L > 10 nm; }\nsystem S : F { params: L = 5 nm; }\n"
    g_bad_reg = extract_goals(arche.verify(bad_reg))
    assert g_bad_reg["status"] == "failed"
    assert any(o["kind"] == "regime" and o["status"] == "refuted" and o["line"] is not None for o in g_bad_reg["obligations"])


def test_cli_check_run_test_goals_and_certify(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    ode_file = tmp_path / "decay.arc"
    ode_file.write_text(ODE_GOOD, encoding="utf-8")
    spec_file = tmp_path / "prop.spec.arc"
    spec_file.write_text(PROP_SPEC, encoding="utf-8")
    good_prop = tmp_path / "good_prop.arc"
    good_prop.write_text("implements PropSpec;\nfn answer(x: m) -> m { 2 * x }\n", encoding="utf-8")
    bad_prop = tmp_path / "bad_prop.arc"
    bad_prop.write_text("implements PropSpec;\nfn answer(x: m) -> m { -x }\n", encoding="utf-8")
    stem_file = tmp_path / "stem.arc"
    stem_file.write_text(STEM_SRC, encoding="utf-8")
    mech_path = str(STDLIB / "physics/mechanics.arc")

    # `arche check` with and without `--spec`.
    assert cli_main(["check", str(good_prop), "--spec", str(spec_file), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "Conditional"
    assert cli_main(["check", str(bad_prop), "--spec", str(spec_file)]) == 1
    out_chk = capsys.readouterr().out
    assert "counterexample:" in out_chk and "hint:" in out_chk

    # `arche test --spec`: pass vs minimal shrunk counterexample failure.
    assert cli_main(["test", str(good_prop), "--spec", str(spec_file), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert cli_main(["test", str(bad_prop), "--spec", str(spec_file), "--json"]) == 1
    t_fail = json.loads(capsys.readouterr().out)
    assert t_fail["passed"] is False and len(t_fail["counterexamples"]) >= 1
    assert {"inputs", "clause", "reason"} <= set(t_fail["counterexamples"][0])

    # `arche goals` & `arche goals --certify` & `arche cert` alias.
    assert cli_main(["goals", str(ode_file), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "open_goals"
    assert cli_main(["goals", str(ode_file), "--certify"]) == 0
    assert "solved" in capsys.readouterr().out
    assert cli_main(["goals", str(ode_file), "--timeout", "0"]) == 1
    assert "error:" in capsys.readouterr().err
    assert cli_main(["cert", str(good_prop), "--spec", str(spec_file), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True

    # `arche run`: scalar/vec, derive, rat, complex, composite struct->tuple, and `--max-steps` fuel cap.
    assert cli_main(["run", mech_path, "kinetic_energy", "-i", "m=2 kg", "-i", "v=[3,4,0] m/s", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["value"]["value"] == pytest.approx(25.0)
    assert cli_main(["run", str(ode_file), "decay", "-i", "y0=2 m", "-i", "k=0.5 Hz", "-i", "t=2 s", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["value"]["value"] == pytest.approx(2.0 * math.exp(-1.0))

    assert cli_main([
        "run", str(stem_file), "add_rat",
        "-i", 'a={"kind":"Rat","value":[1,3]}', "-i", 'b={"kind":"Rat","value":[1,6]}',
    ]) == 0
    assert "1/2" in capsys.readouterr().out

    assert cli_main([
        "run", str(stem_file), "complex_mul",
        "-i", 'z1={"kind":"Complex","value":{"re":10,"im":0},"unit":"V"}',
        "-i", 'z2={"kind":"Complex","value":{"re":2,"im":-3},"unit":"A"}',
    ]) == 0
    assert "(20.0 + 30.0i)" in capsys.readouterr().out

    assert cli_main([
        "run", str(stem_file), "make_pair",
        "-i", 'p={"kind":"Struct","type":"Particle","value":{"mass":{"value":2,"unit":"kg"},"speed":{"value":3,"unit":"m/s"}}}',
    ]) == 0
    assert "(9.0 [m^2*kg/s^2], 1)" in capsys.readouterr().out

    assert cli_main(["run", str(stem_file), "spin", "--max-steps", "500", "--json"]) == 1
    spin_out = json.loads(capsys.readouterr().out)
    assert spin_out["value"] is None and spin_out["diagnostics"][0]["error"]["code"] == "E0014"


def test_rpc_server_client_protocol_latency_and_cli_serve() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="arc_rpc_") as tmpdir:
        sock = Path(tmpdir) / "g.sock"
        with ArcheRpcServer(sock, max_request_bytes=4096, max_run_steps=5000):
            pong = rpc_call(sock, "ping")
            assert pong["ok"] is True and {"ping", "check", "run", "test", "goals", "certify"} <= set(pong["methods"])

            with ArcheRpcClient(sock) as client:
                chk = client.check("fn dbl(x: 1) -> 1 { 2 * x }")
                assert chk["ok"] is True and chk["goal_status"] == "solved"

                # Tier 0/1 latency budget (< 20 ms warm).
                t0 = time.perf_counter()
                _ = client.check("fn sq(x: m) -> m^2 { x * x }")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                assert elapsed_ms < 20.0, f"RPC Tier-0/1 check took {elapsed_ms:.2f} ms"

                ok_run = client.run(STEM_SRC, "add_rat", {"a": {"kind": "Rat", "value": [1, 3]}, "b": {"kind": "Rat", "value": [1, 6]}})
                assert ok_run["ok"] is True and ok_run["formatted"] == "1/2"
                halted = client.run(STEM_SRC, "spin", max_steps=400)
                assert halted["ok"] is False and halted["diagnostics"][0]["error"]["code"] == "E0014"

                t_pass = client.test("implements PropSpec;\nfn answer(x: m) -> m { 2 * x }\n", PROP_SPEC)
                t_fail = client.test("implements PropSpec;\nfn answer(x: m) -> m { -x }\n", PROP_SPEC)
                assert t_pass["passed"] is True and t_fail["passed"] is False and t_fail["counterexamples"]

                assert client.goals(ODE_GOOD, certify=False)["status"] == "open_goals"
                assert client.goals(ODE_GOOD, certify=True)["status"] == "solved"
                assert client.certify(ODE_GOOD)["passed"] is True

                with pytest.raises(ArcheRpcError) as exc_info:
                    client.call("unknown_method")
                assert exc_info.value.code == -32601

            # Raw protocol boundary tests: invalid JSON (-32700) and request-size-cap rejection (-32600).
            for payload, expected_code in ((b"{not-json\n", -32700), (b"x" * 5000 + b"\n", -32600)):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw:
                    raw.settimeout(5.0)
                    raw.connect(str(sock))
                    raw.sendall(payload)
                    resp = json.loads(raw.recv(4096).decode("utf-8"))
                    assert resp["error"]["code"] == expected_code

        # End-to-end `arche serve --socket ...` subprocess startup + SIGTERM graceful shutdown.
        cli_sock = Path(tmpdir) / "cli.sock"
        arche_bin = Path(sys.executable).with_name("arche")
        proc = subprocess.Popen(
            [str(arche_bin), "serve", "--socket", str(cli_sock), "--max-steps", "1000"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            deadline = time.monotonic() + 10.0
            while not cli_sock.exists() and time.monotonic() < deadline:
                assert proc.poll() is None, proc.stderr.read() if proc.stderr else "server exited early"
                time.sleep(0.05)
            assert cli_sock.exists()
            assert rpc_call(cli_sock, "ping")["ok"] is True
            assert rpc_call(cli_sock, "check", {"source": "fn id(x: 1) -> 1 { x }"})["ok"] is True
            proc.send_signal(signal.SIGTERM)
            assert proc.wait(timeout=5.0) == 0
            assert not cli_sock.exists()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)


def test_code_repair_env_goals_counterexamples_and_solved_gating() -> None:
    wrong_formula = (
        "implements DecaySpec;\n"
        "derive decay(y0: m, k: Hz, t: s) -> m requires: y0 > 0 m, k > 0 Hz {\n"
        "  step y = y0 * exp(k * t) by: definition;\n"
        "  step ddt(y) == -k * y    by: calculus;\n"
        "  conclude y\n}\n"
    )
    good_impl = "implements DecaySpec;\n" + ODE_GOOD

    env = CodeRepairEnv(max_steps=5, threshold=0.05)
    obs0 = env.reset(wrong_formula, spec_source=ODE_SPEC)
    assert obs0.goals is not None and obs0.goals["status"] == "failed"
    assert len(obs0.counterexamples) >= 1

    # Step 1: wrong formula refuted by Tier-1 -> not solved, counterexamples surfaced in obs & info.
    s1 = env.step(wrong_formula, certify_oracles=False)
    assert not s1.info["solved"] and not s1.done
    assert s1.info["goals"]["status"] == "failed" and len(s1.info["counterexamples"]) >= 1

    # Step 2: syntactically/statically valid impl WITHOUT Tier-2 certification still has open derive/ensures goals.
    s2 = env.step(good_impl, certify_oracles=False)
    assert s2.observation.goals is not None and s2.observation.goals["status"] == "open_goals"
    assert s2.observation.goals["derive_goals"] or s2.observation.goals["obligations"]
    assert s2.info["solved"] is False and s2.done is False

    # Step 3: with Tier-2 certification, all derive + ensures goals discharge -> solved=True, done=True.
    s3 = env.step(good_impl, certify_oracles=True)
    assert s3.info["certified"] is True and s3.info["solved"] is True and s3.done is True
    assert s3.observation.goals is not None and s3.observation.goals["status"] == "solved"
    assert s3.observation.goals["derive_goals"] == [] and s3.observation.goals["obligations"] == []
    assert s3.observation.counterexamples == () and s3.reward == pytest.approx(1.0)
