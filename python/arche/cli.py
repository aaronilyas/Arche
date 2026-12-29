"""Command-line interface for Arche: `check`, `certify`, `run`, `test`, `goals`, `serve`, and `bench`.
Inputs: CLI argument strings `Sequence[str] | None`; outputs: formatted stdout/stderr text or JSON and exit code `int`."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import arche
from arche.formatters import format_counterexample, format_diagnostics, format_goals_text, format_runtime_value
from arche.repl import (
    DEFAULT_MAX_REQUEST_BYTES, DEFAULT_MAX_RUN_STEPS, ArcheRpcServer, RpcConfig, dispatch_rpc_request,
)


def _read_source(file_path: str) -> tuple[str | None, str | None]:
    path = Path(file_path)
    if not path.is_file():
        return None, f"error: file not found: {file_path}"
    try:
        return path.read_text(encoding="utf-8"), None
    except OSError as exc:
        return None, f"error: cannot read `{file_path}`: {exc}"


def _read_pair(file_path: str, spec_path: str | None = None) -> tuple[str | None, str | None, str | None]:
    source, err = _read_source(file_path)
    if err is not None or spec_path is None:
        return source, None, err
    spec, spec_err = _read_source(spec_path)
    return (None, None, spec_err) if spec_err is not None else (source, spec, None)


def _require_positive_timeout(timeout: float) -> None:
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("`--timeout` must be a positive finite number")


def _parse_input_arg(spec: str) -> tuple[str, Any]:
    if "=" not in spec:
        raise ValueError(f"invalid --input `{spec}`; expected `name=value` (e.g. `m=2 kg` or `v=[3,4,0] m/s`)")
    key, raw = (part.strip() for part in spec.split("=", 1))
    if not key or not raw:
        raise ValueError(f"empty input name or value in `{spec}`")
    raw_dec = raw[1:] if (raw.startswith("+") and len(raw) > 1 and raw[1] in "0123456789.") else raw
    try:
        parsed, idx = json.JSONDecoder().raw_decode(raw_dec)
    except json.JSONDecodeError as exc:
        raise ValueError(f"cannot parse value `{raw}` for `{key}`: {exc.msg}") from exc
    rest = raw_dec[idx:].strip()
    if not rest:
        return key, parsed
    if isinstance(parsed, dict) and "value" in parsed:
        raise ValueError(f"unexpected trailing text `{rest}` after JSON object for `{key}`")
    return key, {"value": parsed, "unit": rest}


def _rpc(
    method: str, params: dict[str, Any], include: Sequence[str] | None = None,
    *, timeout: float | None = None, max_steps: int | None = None,
) -> dict[str, Any]:
    safe_timeout = float(timeout) if (timeout is not None and math.isfinite(timeout) and timeout > 0.0) else 30.0
    cfg = RpcConfig(
        search_paths=tuple(include) if include else None,
        max_timeout=max(30.0, safe_timeout),
        max_run_steps=max(DEFAULT_MAX_RUN_STEPS, int(max_steps)) if max_steps and max_steps > 0 else DEFAULT_MAX_RUN_STEPS,
        max_obligations=1024,
    )
    resp = dispatch_rpc_request({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, cfg)
    if "error" in resp:
        raise ValueError(resp["error"]["message"])
    return resp["result"]


def _print_feedback(res: dict[str, Any], *, show_counts: bool = False) -> None:
    for line in format_diagnostics(res.get("diagnostics", ())):
        print(line)
    for ce in res.get("counterexamples", ()):
        print(f"  counterexample: {format_counterexample(ce)}")
    if show_counts and (res["obligations"] or res["conservation"] or res["derive_steps"]):
        print(f"  obligations={res['obligations']}, conservation={res['conservation']}, derive_steps={len(res['derive_steps'])}")
    for hint in res.get("hints", ()):
        print(f"  hint: {hint}")


def _cmd_check(args: argparse.Namespace) -> int:
    source, spec, err = _read_pair(args.file, args.spec)
    if err is not None or source is None:
        print(err, file=sys.stderr)
        return 1
    res = _rpc("check", {"source": source, "spec_source": spec, "filename": args.file}, args.include)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"{args.file}: {res['status']} (error={res['total_error']:.4f}, reward={res['reward']:.4f})")
        _print_feedback(res, show_counts=True)
    return 0 if res["ok"] else 1


def _cmd_certify(args: argparse.Namespace) -> int:
    _require_positive_timeout(args.timeout)
    source, spec, err = _read_pair(args.file, args.spec)
    if err is not None or source is None:
        print(err, file=sys.stderr)
        return 1
    res = _rpc("certify", {"source": source, "spec_source": spec, "timeout": args.timeout, "filename": args.file}, args.include, timeout=args.timeout)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"{args.file}: {'CERTIFIED' if res['passed'] else 'FAILED'} (static={res['status']})")
        goals = res.get("goals") or {}
        _print_feedback({
            "diagnostics": res.get("diagnostics", ()),
            "counterexamples": goals.get("counterexamples", ()),
            "hints": goals.get("hints", ()),
        })
        for key, label in (("obligations", "obligation"), ("conservation", "conservation"), ("consistency", "consistency")):
            for item in res[key]:
                print(f"  [{'PASS' if item['passed'] else 'FAIL'}] {label}: {item['message']}")
        for step in res["derive_steps"]:
            print(f"  [{step['status']}] derive {step['derive_name']}#{step['step_index']}: {step['text']}")
    return 0 if res["passed"] else 1


def _cmd_run(args: argparse.Namespace) -> int:
    source, err = _read_source(args.file)
    if err is not None or source is None:
        print(err, file=sys.stderr)
        return 1
    inputs = dict(_parse_input_arg(spec) for spec in (args.input or ()))
    res = _rpc("run", {"source": source, "entry": args.entry_fn, "inputs": inputs, "max_steps": args.max_steps}, args.include, max_steps=args.max_steps)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        if (val := res["value"]) is not None:
            print(f"{args.entry_fn} -> {format_runtime_value(val)} (kind={val['kind']}, si={val['dimension']})")
        _print_feedback(res)
    return 0 if res["ok"] else 1


def _cmd_test(args: argparse.Namespace) -> int:
    source, spec, err = _read_pair(args.file, args.spec)
    if err is not None or source is None or spec is None:
        print(err, file=sys.stderr)
        return 1
    res = _rpc("test", {"source": source, "spec_source": spec, "filename": args.file}, args.include)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"{args.file}: {'PASS' if res['passed'] else 'FAIL'} (status={res['status']}, open_obligations={res['open_obligations']}, error={res['total_error']:.4f})")
        _print_feedback(res)
    return 0 if res["passed"] else 1


def _cmd_goals(args: argparse.Namespace) -> int:
    _require_positive_timeout(args.timeout)
    source, spec, err = _read_pair(args.file, args.spec)
    if err is not None or source is None:
        print(err, file=sys.stderr)
        return 1
    res = _rpc("goals", {"source": source, "spec_source": spec, "certify": args.certify, "timeout": args.timeout, "filename": args.file}, args.include, timeout=args.timeout)
    print(json.dumps(res, indent=2) if args.json else format_goals_text(res, filename=args.file))
    return 0 if res["status"] == "solved" else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    _require_positive_timeout(args.timeout)
    if args.max_steps < 1 or args.max_request_bytes < 1:
        raise ValueError("`--max-steps` and `--max-request-bytes` must be positive integers")
    server = ArcheRpcServer(
        args.socket, search_paths=args.search_path, default_timeout=args.timeout,
        max_timeout=max(30.0, args.timeout), max_request_bytes=args.max_request_bytes,
        max_run_steps=args.max_steps, warm_sympy=args.warm_sympy,
    )
    stop = threading.Event()
    prev_int, prev_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    server.start()
    print(f"arche: serving on {server.socket_path}", flush=True)
    try:
        while not stop.wait(0.25):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    from arche.env.benchmarks import BENCHMARK_DOMAINS, run_multidomain_benchmark

    domains = tuple(args.domains) if args.domains is not None else BENCHMARK_DOMAINS
    summary = run_multidomain_benchmark(steps=args.steps, seed=args.seed, domains=domains)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(
        f"Arche Multi-Domain Next-State Benchmark (steps={summary['steps_per_domain']}/domain, "
        f"seed={summary['seed']}, elapsed={summary['elapsed_seconds']:.2f}s)"
    )
    print(f"{'domain':<16} {'train_before':>12} {'train_after':>12} {'eval_before':>12} {'eval_after':>12} {'updates':>9}")
    for row in summary["domains"]:
        print(
            f"{row['domain']:<16} {row['train_before']:>12.4f} {row['train_after']:>12.4f} "
            f"{row['eval_before']:>12.4f} {row['eval_after']:>12.4f} "
            f"{row['updates_triggered']:>4}/{row['total_steps']:<4}"
        )
    print(f"mean held-out eval error: {summary['mean_eval_before']:.4f} -> {summary['mean_eval_after']:.4f}")
    return 0


def _add_common(p: argparse.ArgumentParser, *, spec: bool = False, spec_req: bool = False) -> None:
    if spec:
        p.add_argument("--spec", required=spec_req, default=None, help="Path to locked `.arc` spec file.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p.add_argument("-I", "--include", action="append", default=None, help="Additional module search path.")


def build_parser() -> argparse.ArgumentParser:
    """Constructs the `arche` CLI argument parser."""
    parser = argparse.ArgumentParser(prog="arche", description="Arche scientific verification and simulation CLI.")
    parser.add_argument("--version", action="version", version=f"arche {arche.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Statically verify and score an `.arc` file (Tier 0 + Tier 1).")
    p_check.add_argument("file", help="Path to `.arc` file.")
    _add_common(p_check, spec=True)
    p_check.set_defaults(func=_cmd_check)

    p_cert = sub.add_parser("certify", aliases=["cert"], help="Discharge Tier-2 SymPy/conservation/SciPy obligations.")
    p_cert.add_argument("file", help="Path to `.arc` file.")
    p_cert.add_argument("--timeout", type=float, default=5.0, help="Per-obligation oracle timeout in seconds.")
    _add_common(p_cert, spec=True)
    p_cert.set_defaults(func=_cmd_certify)

    p_run = sub.add_parser("run", help="Execute a typed `.arc` function or `derive` in the Rust runtime.")
    p_run.add_argument("file", help="Path to `.arc` file.")
    p_run.add_argument("entry_fn", help="Name of the `fn` or `derive` entrypoint to execute.")
    p_run.add_argument("--input", "-i", action="append", default=None, help="Input binding as `key=val`.")
    p_run.add_argument("--max-steps", type=int, default=None, help="Loop fuel step cap for execution.")
    _add_common(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_test = sub.add_parser("test", help="Run Tier-0/1 locked spec and property checks with shrunk counterexamples.")
    p_test.add_argument("file", help="Path to `.arc` file.")
    _add_common(p_test, spec=True, spec_req=True)
    p_test.set_defaults(func=_cmd_test)

    p_goals = sub.add_parser("goals", help="Show Lean-style remaining `derive` and obligation goals.")
    p_goals.add_argument("file", help="Path to `.arc` file.")
    p_goals.add_argument("--certify", action="store_true", help="Run Tier-2 oracles before reporting remaining goals.")
    p_goals.add_argument("--timeout", type=float, default=5.0, help="Per-obligation oracle timeout in seconds.")
    _add_common(p_goals, spec=True)
    p_goals.set_defaults(func=_cmd_goals)

    p_serve = sub.add_parser("serve", help="Run persistent Unix-socket JSON-RPC 2.0 Goal Server.")
    p_serve.add_argument("--socket", required=True, help="Unix domain socket path to listen on.")
    p_serve.add_argument("--search-path", "-I", action="append", default=None, help="Module search path.")
    p_serve.add_argument("--timeout", type=float, default=5.0, help="Default per-obligation timeout in seconds.")
    p_serve.add_argument("--max-steps", type=int, default=DEFAULT_MAX_RUN_STEPS, help="Max runtime loop steps.")
    p_serve.add_argument("--max-request-bytes", type=int, default=DEFAULT_MAX_REQUEST_BYTES, help="Max request size.")
    p_serve.add_argument("--warm-sympy", action="store_true", help="Warm the SymPy oracle pool on startup.")
    p_serve.set_defaults(func=_cmd_serve)

    p_bench = sub.add_parser("bench", help="Run the multi-domain next-state error-gated training benchmark.")
    p_bench.add_argument("--steps", type=int, default=56, help="Training steps per domain (default: 56).")
    p_bench.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    p_bench.add_argument("--domains", nargs="+", default=None, help="Subset of benchmark domains to run.")
    p_bench.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_bench.set_defaults(func=_cmd_bench)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the `arche` CLI; returns process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
