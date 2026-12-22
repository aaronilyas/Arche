"""Discharges regime obligations by symbolic proof via a bounded pool of isolated SymPy subprocesses.
Inputs: obligation `dict`s of a verification report, timeout `float`, optional `max_workers`; outputs: `Certificate`s."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from arche.oracles.worker_pool import WorkerPool
from arche.oracles.worker_process import WorkerError, WorkerProcess

_worker = WorkerProcess("arche.oracles.sympy_worker")
_pool = WorkerPool("arche.oracles.sympy_worker", primary_worker=_worker)


@dataclass(frozen=True)
class Certificate:
    """The oracle's answer to one obligation."""

    # Whether the goal is proven for all real values of the unknowns that satisfy the assumptions.
    passed: bool
    # `lhs - rhs` in SI units, if that is a finite number independent of the unknowns.
    residual: float | None
    # Starts with `proved`, `refuted`, `undecided`, `inconsistent assumptions`, `timeout`, or `crashed`.
    message: str


def _encode_request(obligation: dict[str, Any], timeout: float) -> bytes:
    request = {
        "goal": obligation["goal"],
        "assumptions": obligation["assumptions"],
        "bindings": {name: quantity["value"] for name, quantity in obligation["bindings"].items()},
        "timeout": min(timeout, 1e6),
    }
    return json.dumps(request, allow_nan=False).encode() + b"\n"


def _certificate_from_result(
    reply: bytes | None,
    error: Exception | None,
    timeout: float,
) -> Certificate:
    if isinstance(error, TimeoutError):
        return Certificate(False, None, f"timeout: no answer within {timeout} s")
    if isinstance(error, WorkerError):
        return Certificate(False, None, f"crashed: {error}")
    assert reply is not None
    passed, residual, message = json.loads(reply)
    return Certificate(passed, residual, message)


def discharge(obligation: dict[str, Any], timeout: float = 5.0) -> Certificate:
    """Tries to prove an entry of `report["obligations"]` within `timeout` seconds."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    line = _encode_request(obligation, timeout)
    try:
        reply = _worker.request(line, timeout)
    except (TimeoutError, WorkerError) as error:
        return _certificate_from_result(None, error, timeout)
    return _certificate_from_result(reply, None, timeout)


def discharge_batch(
    obligations: Sequence[dict[str, Any]],
    timeout: float = 5.0,
    max_workers: int | None = None,
) -> tuple[Certificate, ...]:
    """Proves a sequence of obligations concurrently across the bounded SymPy worker pool."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    if not obligations:
        return ()
    if len(obligations) == 1:
        if max_workers is not None and max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, found {max_workers}")
        return (discharge(obligations[0], timeout),)
    lines = [_encode_request(obligation, timeout) for obligation in obligations]
    outcomes = _pool.map_requests(lines, timeout, max_workers=max_workers)
    return tuple(_certificate_from_result(reply, err, timeout) for reply, err in outcomes)
