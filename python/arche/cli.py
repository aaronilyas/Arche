"""Command-line interface for Arche: `check`, `certify`, `run`, and `bench`.
Inputs: CLI argument strings `Sequence[str] | None`; outputs: formatted stdout/stderr text or JSON and exit code `int`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import arche

_BASE_UNITS = ("m", "kg", "s", "A", "K", "mol", "cd")


def _format_dimension(exponents: Sequence[int | Sequence[int]] | None) -> str:
    if exponents is None:
        return "none"
    num: list[str] = []
    den: list[str] = []
    for u, raw in zip(_BASE_UNITS, exponents):
        n, d = (raw[0], raw[1]) if isinstance(raw, (list, tuple)) else (raw, 1)
        if n > 0:
            num.append(u if (n == 1 and d == 1) else f"{u}^{n}" if d == 1 else f"{u}^({n}/{d})")
        elif n < 0:
            den.append(u if (n == -1 and d == 1) else f"{u}^{-n}" if d == 1 else f"{u}^({-n}/{d})")
    if not num and not den:
        return "1"
    top = "*".join(num) if num else "1"
    return f"{top}/{'*'.join(den)}" if den else top


def _read_source(file_path: str) -> tuple[str | None, str | None]:
    path = Path(file_path)
    if not path.is_file():
        return None, f"error: file not found: {file_path}"
    try:
        return path.read_text(encoding="utf-8"), None
    except OSError as exc:
        return None, f"error: cannot read `{file_path}`: {exc}"


def _parse_input_arg(spec: str) -> tuple[str, Any]:
    if "=" not in spec:
        raise ValueError(f"invalid --input `{spec}`; expected `name=value` (e.g. `m=2 kg` or `v=[3,4,0] m/s`)")
    key, raw = spec.split("=", 1)
    key = key.strip()
    raw = raw.strip()
    if not key:
        raise ValueError(f"empty input name in `{spec}`")
    if not raw:
        raise ValueError(f"empty input value for `{key}`")
    decoder = json.JSONDecoder()
    try:
        parsed, idx = decoder.raw_decode(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"cannot parse value `{raw}` for `{key}`: {exc.msg}") from exc
    rest = raw[idx:].strip()
    if not rest:
        return key, parsed
    if isinstance(parsed, dict):
        raise ValueError(f"unexpected trailing text `{rest}` after JSON object for `{key}`")
    return key, {"value": parsed, "unit": rest}


def _print_diagnostics(diagnostics: Sequence[dict[str, Any]]) -> None:
    for diag in diagnostics:
        err = diag.get("error", {})
        start = diag.get("span", {}).get("start", {})
        loc = f"{start.get('line', '?')}:{start.get('column', '?')}"
        print(f"  [{err.get('code', 'ERR')}] {loc} {err.get('kind', '')}: {err.get('message', '')}")


def _cmd_check(args: argparse.Namespace) -> int:
    source, err = _read_source(args.file)
    if err is not None or source is None:
        print(err, file=sys.stderr)
        return 1
    report = arche.verify(source, search_paths=args.include)
    signal = arche.score_verification(report)
    payload = {
        "file": args.file,
        "status": report["status"],
        "diagnostics": report["diagnostics"],
        "obligations": len(report["obligations"]),
        "conservation": len(report["conservation"]),
        "total_error": signal.total_error,
        "reward": signal.reward,
        "breakdown": signal.breakdown,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"{args.file}: {report['status']} (error={signal.total_error:.4f}, reward={signal.reward:.4f})")
        _print_diagnostics(report["diagnostics"])
        if report["obligations"] or report["conservation"]:
            print(
                f"  obligations={len(report['obligations'])}, conservation={len(report['conservation'])}"
            )
    return 0 if report["status"] in ("Verified", "Conditional") and not report["diagnostics"] else 1


def _cmd_certify(args: argparse.Namespace) -> int:
    source, err = _read_source(args.file)
    if err is not None or source is None:
        print(err, file=sys.stderr)
        return 1
    cert = arche.certify(source, timeout=args.timeout, search_paths=args.include)
    payload = {
        "file": args.file,
        "passed": cert.passed,
        "status": cert.report["status"],
        "diagnostics": cert.report["diagnostics"],
        "obligations": [vars(c) for c in cert.certificates],
        "conservation": [vars(c) for c in cert.conservation_certificates],
        "consistency": [vars(c) for c in cert.consistency_certificates],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        verdict = "CERTIFIED" if cert.passed else "FAILED"
        print(f"{args.file}: {verdict} (static={cert.report['status']})")
        _print_diagnostics(cert.report["diagnostics"])
        for label, group in (
            ("obligation", cert.certificates),
            ("conservation", cert.conservation_certificates),
            ("consistency", cert.consistency_certificates),
        ):
            for item in group:
                mark = "PASS" if item.passed else "FAIL"
                print(f"  [{mark}] {label}: {item.message}")
    return 0 if cert.passed else 1


def _cmd_run(args: argparse.Namespace) -> int:
    source, err = _read_source(args.file)
    if err is not None or source is None:
        print(err, file=sys.stderr)
        return 1
    inputs: dict[str, Any] = {}
    for spec in args.input or ():
        try:
            key, value = _parse_input_arg(spec)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        inputs[key] = value
    outcome = arche.run(source, args.entry_fn, inputs, search_paths=args.include)
    if args.json:
        print(json.dumps(outcome, indent=2))
    else:
        val = outcome["value"]
        if val is not None:
            dim = _format_dimension(val["dimension"])
            print(f"{args.entry_fn} -> {val['value']} [{dim}] (kind={val['kind']}, si={val['dimension']})")
        _print_diagnostics(outcome["diagnostics"])
    return 0 if outcome["value"] is not None and not outcome["diagnostics"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    from arche.env.benchmarks import BENCHMARK_DOMAINS, run_multidomain_benchmark

    domains = tuple(args.domains) if args.domains is not None else BENCHMARK_DOMAINS
    summary = run_multidomain_benchmark(steps=args.steps, seed=args.seed, domains=domains)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(
        f"Arche Multi-Domain Next-State Benchmark "
        f"(steps={summary['steps_per_domain']}/domain, seed={summary['seed']}, "
        f"elapsed={summary['elapsed_seconds']:.2f}s)"
    )
    print(f"{'domain':<16} {'train_before':>12} {'train_after':>12} {'eval_before':>12} {'eval_after':>12} {'updates':>9}")
    for row in summary["domains"]:
        print(
            f"{row['domain']:<16} {row['train_before']:>12.4f} {row['train_after']:>12.4f} "
            f"{row['eval_before']:>12.4f} {row['eval_after']:>12.4f} "
            f"{row['updates_triggered']:>4}/{row['total_steps']:<4}"
        )
    print(
        f"mean held-out eval error: {summary['mean_eval_before']:.4f} -> {summary['mean_eval_after']:.4f}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Constructs the `arche` CLI argument parser."""
    parser = argparse.ArgumentParser(prog="arche", description="Arche scientific verification and simulation CLI.")
    parser.add_argument("--version", action="version", version=f"arche {arche.__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Statically verify and score an `.arc` file.")
    p_check.add_argument("file", help="Path to `.arc` file.")
    p_check.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_check.add_argument("-I", "--include", action="append", default=None, help="Additional module search path.")
    p_check.set_defaults(func=_cmd_check)

    p_cert = sub.add_parser("certify", help="Verify and discharge SymPy/conservation/SciPy obligations.")
    p_cert.add_argument("file", help="Path to `.arc` file.")
    p_cert.add_argument("--timeout", type=float, default=5.0, help="Per-obligation oracle timeout in seconds.")
    p_cert.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_cert.add_argument("-I", "--include", action="append", default=None, help="Additional module search path.")
    p_cert.set_defaults(func=_cmd_certify)

    p_run = sub.add_parser("run", help="Execute a typed `.arc` function in the Rust runtime.")
    p_run.add_argument("file", help="Path to `.arc` file.")
    p_run.add_argument("entry_fn", help="Name of the `fn` entrypoint to execute.")
    p_run.add_argument(
        "--input",
        "-i",
        action="append",
        default=None,
        help="Input binding as `key=val` (e.g. `m=2 kg`, `v=[3,4,0] m/s`, or JSON).",
    )
    p_run.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_run.add_argument("-I", "--include", action="append", default=None, help="Additional module search path.")
    p_run.set_defaults(func=_cmd_run)

    p_bench = sub.add_parser("bench", help="Run the multi-domain next-state error-gated training benchmark.")
    p_bench.add_argument("--steps", type=int, default=56, help="Training steps per domain (default: 56).")
    p_bench.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed (default: 0).")
    p_bench.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help="Subset of benchmark domains to run (default: all four).",
    )
    p_bench.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for the `arche` CLI; returns process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
