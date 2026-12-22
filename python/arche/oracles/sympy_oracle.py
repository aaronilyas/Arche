"""Discharges regime obligations by symbolic proof. SymPy runs in a separate process, never in this one.
Inputs: obligation `dict` of a verification report, timeout `float` in seconds; output: `Certificate`."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from arche.oracles.worker_process import WorkerError, WorkerProcess

_worker = WorkerProcess("arche.oracles.sympy_worker")


@dataclass(frozen=True)
class Certificate:
    """The oracle's answer to one obligation."""

    # Whether the goal is proven for all real values of the unknowns that satisfy the assumptions.
    passed: bool
    # `lhs - rhs` in SI units, if that is a finite number independent of the unknowns.
    residual: float | None
    # Starts with `proved`, `refuted`, `undecided`, `inconsistent assumptions`, `timeout`, or `crashed`.
    message: str


def discharge(obligation: dict[str, Any], timeout: float = 5.0) -> Certificate:
    """Tries to prove an entry of `report["obligations"]` within `timeout` seconds."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    request = {
        "goal": obligation["goal"],
        "assumptions": obligation["assumptions"],
        "bindings": {name: quantity["value"] for name, quantity in obligation["bindings"].items()},
        "timeout": min(timeout, 1e6),
    }
    line = json.dumps(request, allow_nan=False).encode() + b"\n"
    try:
        reply = _worker.request(line, timeout)
    except TimeoutError:
        return Certificate(False, None, f"timeout: no answer within {timeout} s")
    except WorkerError as error:
        return Certificate(False, None, f"crashed: {error}")
    passed, residual, message = json.loads(reply)
    return Certificate(passed, residual, message)
