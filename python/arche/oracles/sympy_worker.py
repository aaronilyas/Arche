"""The process in which SymPy/SciPy oracles run, started by `worker_process.py` as `python -m arche.oracles.sympy_worker`.
Input: obligation or consistency requests plus `timeout` as JSON lines on stdin; output: ready line, then JSON outcomes."""

from __future__ import annotations

import faulthandler
import json
import math
import os
import signal
import sys
from typing import Any

from arche.oracles.derive_oracle import prove_obligation_tier2

# Numbers can grow until memory runs out before the timeout is reached.
_MEMORY_LIMIT = 2 * 1024**3
# How long the parent has to kill a worker that is out of time before it exits by itself.
_GRACE = 1.0


def _handle_request(request: dict[str, Any]) -> tuple[bool, float | None, str]:
    kind = request.get("kind", "obligation")
    if kind == "obligation":
        return prove_obligation_tier2(request)
    if kind == "consistency":
        from arche.oracles.scipy_oracle import check_numerical_consistency

        tol = float(request.get("tol", 1e-9))
        cert = check_numerical_consistency(request["system_equations"], tol=tol)
        residual = cert.residual if cert.residual is not None and math.isfinite(cert.residual) else None
        return (cert.passed, residual, cert.message)
    return (False, None, f"crashed: unsupported request kind `{kind}`")


def main() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Interrupts are up to the parent.
    _limit_memory()
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    sys.stdout = sys.stderr  # Nothing SymPy prints may end up between the replies.
    print("ready", file=replies, flush=True)
    for line in sys.stdin.buffer:
        request = json.loads(line)
        # Works even inside C code and if the parent is gone.
        faulthandler.dump_traceback_later(request["timeout"] + _GRACE, exit=True)
        outcome = _handle_request(request)
        faulthandler.cancel_dump_traceback_later()
        print(json.dumps(outcome, allow_nan=False), file=replies, flush=True)


def _limit_memory() -> None:
    try:
        import resource
    except ImportError:  # not available on Windows
        return
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = _MEMORY_LIMIT if hard == resource.RLIM_INFINITY else min(_MEMORY_LIMIT, hard)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    except (ValueError, OSError):  # not enforceable on macOS
        return


if __name__ == "__main__":
    main()
