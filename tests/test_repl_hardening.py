"""Regression tests for ArcheRpcServer/Client hardening, extract_goals edge cases, and CLI/timeout validation.
Inputs: Unix sockets, synthetic reports, CLI argv; outputs: assertions on DoS caps, timeouts, goals, and parity."""

from __future__ import annotations

import json
import math
import socket
import stat
import tempfile
import threading
import time
from pathlib import Path

import pytest

import arche
from arche import (
    ArcheRpcClient,
    ArcheRpcError,
    ArcheRpcServer,
    CodeRepairEnv,
    RpcConfig,
    dispatch_rpc_request,
    extract_goals,
    rpc_call,
)
from arche.cli import main as cli_main

FOUR_OBS_SRC = """
field F { a: m; b: m; c: m; d: m; regime: a > 0 m; regime: b > 0 m; regime: c > 0 m; regime: d > 0 m; }
system S : F { params: a: m, b: m, c: m, d: m; }
"""

BAD_DERIVE = """
derive dbl(x: 1) -> 1 requires: x > 0 {
  step y = x + 1 by: definition;
  step y == 2 * x by: algebra;
  conclude y
}
"""


def test_rpc_server_close_without_start_permissions_symlinks_and_nonfinite() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="arc_h1_") as tmpdir:
        base = Path(tmpdir)
        sock = base / "never_started.sock"

        # 1. close() without start() must return immediately and unlink the socket.
        srv = ArcheRpcServer(sock)
        assert stat.S_IMODE(sock.lstat().st_mode) == 0o600
        t0 = time.perf_counter()
        srv.close()
        assert (time.perf_counter() - t0) < 1.0
        assert not sock.exists()

        # 2. Broken symlink at socket_path must raise ValueError, not bind EADDRINUSE.
        broken = base / "broken.sock"
        broken.symlink_to(base / "does_not_exist.target")
        with pytest.raises(ValueError, match="non-socket"):
            ArcheRpcServer(broken)

        # 3. Non-finite timeouts rejected by RpcConfig, dispatch_rpc_request, and wire JSON.
        for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -1.0):
            with pytest.raises(ValueError):
                RpcConfig(default_timeout=bad)
            resp = dispatch_rpc_request(
                {"jsonrpc": "2.0", "id": 1, "method": "certify", "params": {"source": "fn f() -> 1 { 1 }", "timeout": bad}}
            )
            assert resp["error"]["code"] == -32602

        live = base / "live.sock"
        with ArcheRpcServer(live):
            for wire in (
                b'{"jsonrpc":"2.0","id":1,"method":"certify","params":{"source":"fn f()->1{1}","timeout":NaN}}\n',
                b'{"jsonrpc":"2.0","id":2,"method":"certify","params":{"source":"fn f()->1{1}","timeout":Infinity}}\n',
            ):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as raw:
                    raw.settimeout(3.0)
                    raw.connect(str(live))
                    raw.sendall(wire)
                    out = json.loads(raw.recv(4096).decode("utf-8"))
                    assert out["error"]["code"] == -32700


def test_rpc_server_max_connections_and_max_obligations_caps() -> None:
    # 1. Obligation cap rejects certify and goals(certify=True) with -32602 before touching SymPy.
    cfg = RpcConfig(max_obligations=2)
    for method, extra in (("certify", {}), ("goals", {"certify": True})):
        resp = dispatch_rpc_request(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": {"source": FOUR_OBS_SRC, **extra}},
            cfg,
        )
        assert resp["error"]["code"] == -32602
        assert "max_obligations" in resp["error"]["message"]

    # 2. max_connections=1 rejects concurrent second connection with -32000 "server busy".
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="arc_h2_") as tmpdir:
        sock = Path(tmpdir) / "cap.sock"
        with ArcheRpcServer(sock, max_connections=1, connection_timeout=2.0):
            holder = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                holder.settimeout(3.0)
                holder.connect(str(sock))
                holder.sendall(b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{}}\n')
                assert json.loads(holder.recv(4096).decode("utf-8"))["result"]["ok"] is True

                with pytest.raises(ArcheRpcError) as exc_info:
                    rpc_call(sock, "ping", timeout=2.0)
                assert exc_info.value.code == -32000
                assert "busy" in exc_info.value.message.lower()
            finally:
                holder.close()

            # Wait briefly for holder handler thread to exit and release slot.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                try:
                    assert rpc_call(sock, "ping", timeout=2.0)["ok"] is True
                    break
                except ArcheRpcError:
                    time.sleep(0.02)
            else:
                pytest.fail("server never released connection slot after holder closed")


def test_rpc_client_max_bytes_leftover_stream_and_no_timeout_retry() -> None:
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="arc_h3_") as tmpdir:
        base = Path(tmpdir)

        # 1. Oversized single-chunk response WITH newline must still raise ArcheRpcError(-32000).
        s_over = base / "over.sock"
        srv_over = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv_over.bind(str(s_over))
        srv_over.listen(2)

        def _serve_over() -> None:
            conn, _ = srv_over.accept()
            with conn:
                conn.recv(4096)
                payload = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"pad": "x" * 200}}) + "\n"
                conn.sendall(payload.encode("utf-8"))

        t_over = threading.Thread(target=_serve_over, daemon=True)
        t_over.start()
        try:
            with ArcheRpcClient(s_over, max_response_bytes=64) as client:
                with pytest.raises(ArcheRpcError) as exc_info:
                    client.ping()
                assert exc_info.value.code == -32000
        finally:
            t_over.join(timeout=2.0)
            srv_over.close()

        # 2. Leftover bytes after '\n' on persistent connection must be preserved for the next call.
        s_pipe = base / "pipe.sock"
        srv_pipe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv_pipe.bind(str(s_pipe))
        srv_pipe.listen(2)

        def _serve_pipe() -> None:
            conn, _ = srv_pipe.accept()
            with conn:
                conn.recv(4096)
                r1 = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"seq": 1}})
                r2 = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {"seq": 2}})
                conn.sendall((r1 + "\n" + r2 + "\n").encode("utf-8"))
                conn.recv(4096)

        t_pipe = threading.Thread(target=_serve_pipe, daemon=True)
        t_pipe.start()
        try:
            with ArcheRpcClient(s_pipe) as client:
                assert client.call("ping") == {"seq": 1}
                assert client.call("ping") == {"seq": 2}
        finally:
            t_pipe.join(timeout=2.0)
            srv_pipe.close()

        # 3. TimeoutError must NOT be retried a second time.
        s_slow = base / "slow.sock"
        srv_slow = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv_slow.bind(str(s_slow))
        srv_slow.listen(4)
        srv_slow.settimeout(0.5)
        seen_requests = 0

        def _serve_slow() -> None:
            nonlocal seen_requests
            for _ in range(2):
                try:
                    conn, _ = srv_slow.accept()
                except TimeoutError:
                    return
                with conn:
                    if conn.recv(4096):
                        seen_requests += 1
                    time.sleep(0.35)

        t_slow = threading.Thread(target=_serve_slow, daemon=True)
        t_slow.start()
        try:
            with ArcheRpcClient(s_slow, timeout=0.12) as client:
                with pytest.raises(TimeoutError):
                    client.ping()
        finally:
            t_slow.join(timeout=2.0)
            srv_slow.close()
        assert seen_requests == 1


def test_extract_goals_edge_cases_and_code_env_certified_consistency() -> None:
    # 1. Empty report must fail, never report "solved".
    g_empty = extract_goals({})
    assert g_empty["status"] == "failed" and g_empty["static_status"] == "Rejected"

    # 2. E0015 uses details["subject"] for target.
    stoich_report = {
        "status": "Rejected",
        "diagnostics": [{
            "error": {
                "code": "E0015",
                "kind": "StoichiometryViolated",
                "message": "unbalanced H",
                "details": {"subject": "WaterRxn"},
            },
            "span": None,
        }],
    }
    g_stoich = extract_goals(stoich_report)
    assert g_stoich["status"] == "failed"
    assert any(o["kind"] == "conservation" and o["target"] == "WaterRxn" for o in g_stoich["obligations"])

    # 3. Uncovered E0018 diagnostic without derive_steps still increments refuted_count.
    e0018_report = {
        "status": "Rejected",
        "diagnostics": [{
            "error": {"code": "E0018", "kind": "DeriveStepFailed", "message": "step failed", "details": {}},
            "span": None,
        }],
    }
    g_e0018 = extract_goals(e0018_report)
    assert g_e0018["status"] == "failed" and g_e0018["refuted_count"] >= 1

    # 4. CodeRepairEnv with certify_oracles=True & spec_source=None keeps goals["certified"] False on contract violation.
    init_src = "field F { L: m; regime: L > 10 m; }\nsystem TargetSys : F { params: L = 5 m; }\n"
    contract_violating_valid = "fn unrelated(x: 1) -> 1 { x }\n"
    env = CodeRepairEnv(max_steps=3)
    env.reset(init_src, certify_oracles=False)
    step = env.step(contract_violating_valid, certify_oracles=True)
    assert step.info["certified"] is False
    assert step.observation.goals is not None
    assert step.observation.goals["status"] == "failed"
    assert step.observation.goals["certified"] is False


def test_cli_certify_feedback_nan_timeouts_and_input_parity(
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    bad_file = tmp_path / "bad_derive.arc"
    bad_file.write_text(BAD_DERIVE, encoding="utf-8")
    fn_file = tmp_path / "parity.arc"
    fn_file.write_text(
        "fn add_one(x: 1) -> 1 { x + 1 }\nfn mag(z: complex<V>) -> V { abs(z) }\n",
        encoding="utf-8",
    )

    # 1. `arche certify` text output surfaces counterexample and hint from goals.
    assert cli_main(["certify", str(bad_file)]) == 1
    cert_out = capsys.readouterr().out
    assert "FAILED" in cert_out and "counterexample:" in cert_out and "hint:" in cert_out

    # 2. Non-finite timeouts rejected by goals, certify, and serve.
    for argv in (
        ["goals", str(bad_file), "--timeout", "nan"],
        ["goals", str(bad_file), "--timeout", "inf"],
        ["certify", str(bad_file), "--timeout", "nan"],
        ["serve", "--socket", str(tmp_path / "x.sock"), "--timeout", "inf"],
    ):
        assert cli_main(argv) == 1
        assert "error:" in capsys.readouterr().err

    # 3. CLI `-i` parity: unary `+` and JSON complex object + unit.
    assert cli_main(["run", str(fn_file), "add_one", "-i", "x=+5", "--json"]) == 0
    assert math.isclose(json.loads(capsys.readouterr().out)["value"]["value"], 6.0)
    assert cli_main(["run", str(fn_file), "mag", "-i", 'z={"re":3,"im":4} V', "--json"]) == 0
    assert math.isclose(json.loads(capsys.readouterr().out)["value"]["value"], 5.0)
