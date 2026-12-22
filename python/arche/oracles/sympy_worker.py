"""The process in which SymPy runs, started by `worker_process.py` as `python -m arche.oracles.sympy_worker`.
Input: requests of `prover.prove` plus `timeout` as JSON lines on stdin; output: a ready line, then an `Outcome` as JSON per line."""

from __future__ import annotations

import faulthandler
import json
import os
import signal
import sys

from arche.oracles.prover import prove

# Numbers can grow until memory runs out before the timeout is reached.
_MEMORY_LIMIT = 2 * 1024**3
# How long the parent has to kill a worker that is out of time before it exits by itself.
_GRACE = 1.0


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
        outcome = prove(request)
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
