"""Discharges regime and equation-consistency obligations via a bounded pool of isolated worker subprocesses.
Inputs: obligation or `SystemEquations` `dict`s, timeout `float`, optional `max_workers`; outputs: `Certificate`s."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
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


def _encode_request(obligation: Mapping[str, Any], timeout: float) -> bytes:
    request = {
        "kind": "obligation",
        "goal": obligation["goal"],
        "assumptions": obligation["assumptions"],
        "bindings": {name: quantity["value"] for name, quantity in obligation["bindings"].items()},
        "unknowns": list(obligation.get("unknowns", ())),
        "exact": obligation.get("kind") == "DetailedBalance",
        "fn_contract": (obligation.get("function") is not None)
        and (obligation.get("kind") not in ("Ensures", "Invariant", "DeriveStep")),
        "derive_step": obligation.get("derive_step"),
        "body_definitions": list(obligation.get("body_definitions", ())),
        "diff_vars": dict(obligation.get("diff_vars", {})),
        "timeout": min(timeout, 1e6),
    }
    return json.dumps(request, allow_nan=False).encode() + b"\n"


def _encode_consistency_request(
    system_equations: Mapping[str, Any],
    timeout: float,
    tol: float = 1e-9,
) -> bytes:
    request = {
        "kind": "consistency",
        "system_equations": system_equations,
        "tol": tol,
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


def _request_one(line: bytes, timeout: float) -> Certificate:
    try:
        reply = _pool.request(line, timeout)
    except (TimeoutError, WorkerError) as error:
        return _certificate_from_result(None, error, timeout)
    return _certificate_from_result(reply, None, timeout)


def discharge(obligation: dict[str, Any], timeout: float = 5.0) -> Certificate:
    """Tries to prove an entry of `report["obligations"]` within `timeout` seconds."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    return _request_one(_encode_request(obligation, timeout), timeout)


def discharge_batch(
    obligations: Sequence[dict[str, Any]],
    timeout: float = 5.0,
    max_workers: int | None = None,
) -> tuple[Certificate, ...]:
    """Proves a sequence of obligations concurrently across the bounded SymPy worker pool."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, found {max_workers}")
    if not obligations:
        return ()
    if len(obligations) == 1:
        return (discharge(obligations[0], timeout),)
    lines = [_encode_request(obligation, timeout) for obligation in obligations]
    outcomes = _pool.map_requests(lines, timeout, max_workers=max_workers)
    return tuple(_certificate_from_result(reply, err, timeout) for reply, err in outcomes)


def discharge_consistency(
    system_equations: Mapping[str, Any],
    timeout: float = 5.0,
    *,
    tol: float = 1e-9,
) -> Certificate:
    """Checks consistency of one `SystemEquations` entry inside an isolated worker within `timeout` seconds."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    return _request_one(_encode_consistency_request(system_equations, timeout, tol=tol), timeout)


def discharge_mixed_batch(
    requests: Sequence[tuple[str, Mapping[str, Any]]],
    timeout: float = 5.0,
    max_workers: int | None = None,
    *,
    tol: float = 1e-9,
) -> tuple[Certificate, ...]:
    """Dispatches mixed `("obligation", ...)` and `("consistency", ...)` requests across the worker pool."""
    if not timeout > 0:
        raise ValueError(f"timeout must be positive, found {timeout}")
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, found {max_workers}")
    if not requests:
        return ()
    lines = [
        _encode_request(payload, timeout)
        if kind == "obligation"
        else _encode_consistency_request(payload, timeout, tol=tol)
        for kind, payload in requests
    ]
    if len(lines) == 1:
        return (_request_one(lines[0], timeout),)
    outcomes = _pool.map_requests(lines, timeout, max_workers=max_workers)
    return tuple(_certificate_from_result(reply, err, timeout) for reply, err in outcomes)
