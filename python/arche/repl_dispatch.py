"""JSON-RPC 2.0 request validation, resource-limit enforcement, and method dispatch for Arche Goal Server.
Inputs: decoded JSON-RPC request objects and `RpcConfig`; outputs: JSON-RPC 2.0 response `dict`s."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import arche
from arche.certification import SearchPaths, _certify_report
from arche.formatters import format_dimension, format_runtime_value
from arche.goals import extract_goals

__all__ = [
    "DEFAULT_MAX_CONNECTIONS",
    "DEFAULT_MAX_OBLIGATIONS",
    "DEFAULT_MAX_REQUEST_BYTES",
    "DEFAULT_MAX_RUN_STEPS",
    "DEFAULT_MAX_TIMEOUT",
    "DEFAULT_TIMEOUT",
    "RpcConfig",
    "dispatch_rpc_request",
    "format_dimension",
    "format_runtime_value",
    "rpc_error",
]

DEFAULT_MAX_REQUEST_BYTES = 262_144
DEFAULT_MAX_RUN_STEPS = 1_000_000
DEFAULT_MAX_CONNECTIONS = 32
DEFAULT_MAX_OBLIGATIONS = 32
DEFAULT_TIMEOUT = 5.0
DEFAULT_MAX_TIMEOUT = 30.0
_METHODS = ("ping", "check", "run", "test", "goals", "certify")


def _validate_positive_finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"`{name}` must be a positive finite number")


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"`{name}` must be a positive integer")


@dataclass(frozen=True)
class RpcConfig:
    """Immutable server-side limits and search-path settings for JSON-RPC dispatch."""

    search_paths: tuple[str, ...] | None = None
    default_timeout: float = DEFAULT_TIMEOUT
    max_timeout: float = DEFAULT_MAX_TIMEOUT
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES
    max_run_steps: int = DEFAULT_MAX_RUN_STEPS
    connection_timeout: float = 30.0
    max_connections: int = DEFAULT_MAX_CONNECTIONS
    max_obligations: int = DEFAULT_MAX_OBLIGATIONS
    allow_client_search_paths: bool = False
    locked_spec_source: str | None = None

    def __post_init__(self) -> None:
        _validate_positive_finite("default_timeout", self.default_timeout)
        _validate_positive_finite("max_timeout", self.max_timeout)
        _validate_positive_finite("connection_timeout", self.connection_timeout)
        _validate_positive_int("max_request_bytes", self.max_request_bytes)
        _validate_positive_int("max_run_steps", self.max_run_steps)
        _validate_positive_int("max_connections", self.max_connections)
        _validate_positive_int("max_obligations", self.max_obligations)


def rpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    """Builds a standard JSON-RPC 2.0 error response object."""
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message, "data": data}}


def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _resolve_paths(params: Mapping[str, Any], cfg: RpcConfig) -> SearchPaths:
    if cfg.allow_client_search_paths and params.get("search_paths") is not None:
        raw = params["search_paths"]
        if not isinstance(raw, list) or not all(isinstance(p, str) for p in raw):
            raise ValueError("`search_paths` must be a list of strings")
        return [*raw, *(cfg.search_paths or ())]
    return cfg.search_paths


def _resolve_timeout(params: Mapping[str, Any], cfg: RpcConfig) -> float:
    raw = params.get("timeout")
    if raw is None:
        return min(cfg.default_timeout, cfg.max_timeout)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError("`timeout` must be a positive finite number")
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError("`timeout` must be a positive finite number")
    return min(val, cfg.max_timeout)


def _require_str(params: Mapping[str, Any], key: str) -> str:
    val = params.get(key)
    if not isinstance(val, str):
        raise ValueError(f"missing or non-string parameter `{key}`")
    return val


def _optional_spec(params: Mapping[str, Any], cfg: RpcConfig) -> str | None:
    if cfg.locked_spec_source is not None:
        return cfg.locked_spec_source
    spec = params.get("spec_source")
    if spec is not None and not isinstance(spec, str):
        raise ValueError("`spec_source` must be a string or null")
    return spec


def _verify(source: str, spec: str | None, paths: SearchPaths) -> dict[str, Any]:
    if spec is not None:
        return arche.verify_against_spec(spec, source, search_paths=paths)
    return arche.verify(source, search_paths=paths)


def _certify_bounded(
    source: str, spec: str | None, timeout: float, paths: SearchPaths, cfg: RpcConfig,
) -> arche.Certification:
    report = _verify(source, spec, paths)
    total_obs = len(report.get("obligations", ())) + len(report.get("system_equations", ()))
    if total_obs > cfg.max_obligations:
        raise ValueError(
            f"obligation count ({total_obs}) exceeds max_obligations ({cfg.max_obligations})"
        )
    return _certify_report(report, timeout)


def _dispatch_method(method: str, params: Mapping[str, Any], cfg: RpcConfig) -> dict[str, Any]:
    if method not in _METHODS:
        raise KeyError(method)
    if method == "ping":
        return {"ok": True, "version": arche.__version__, "methods": list(_METHODS)}

    source = _require_str(params, "source")
    filename = str(params["filename"]) if isinstance(params.get("filename"), str) else "<memory>"
    paths = _resolve_paths(params, cfg)

    if method == "check":
        report = _verify(source, _optional_spec(params, cfg), paths)
        goals = extract_goals(report)
        return {
            "file": filename, "ok": report["status"] in ("Verified", "Conditional") and not report["diagnostics"],
            "status": report["status"], "goal_status": goals["status"], "diagnostics": report["diagnostics"],
            "obligations": len(report["obligations"]), "conservation": len(report["conservation"]),
            "derive_steps": report["derive_steps"], "counterexamples": goals["counterexamples"],
            "hints": goals["hints"], "total_error": goals["total_error"], "reward": goals["reward"],
            "breakdown": goals["breakdown"],
        }

    if method == "run":
        entry = _require_str(params, "entry")
        raw_inputs = params.get("inputs") or {}
        if not isinstance(raw_inputs, Mapping):
            raise ValueError("`inputs` must be a JSON object")
        raw_steps = params.get("max_steps")
        if raw_steps is not None:
            if isinstance(raw_steps, bool) or not isinstance(raw_steps, int) or raw_steps < 1:
                raise ValueError("`max_steps` must be a positive integer")
            max_steps = min(raw_steps, cfg.max_run_steps)
        else:
            max_steps = cfg.max_run_steps
        outcome = arche.run(source, entry, dict(raw_inputs), search_paths=paths, max_steps=max_steps)
        val = outcome["value"]
        return {
            "ok": val is not None and not outcome["diagnostics"], "entry": entry, "value": val,
            "diagnostics": outcome["diagnostics"],
            "formatted": format_runtime_value(val) if val is not None else None,
        }

    if method == "test":
        spec = _optional_spec(params, cfg)
        if spec is None:
            raise ValueError("`test` requires `spec_source`")
        report = _verify(source, spec, paths)
        goals = extract_goals(report)
        passed = report["status"] in ("Verified", "Conditional") and not report["diagnostics"] and not goals["counterexamples"]
        return {
            "file": filename, "passed": passed, "status": report["status"], "goal_status": goals["status"],
            "counterexamples": goals["counterexamples"], "diagnostics": report["diagnostics"],
            "derive_steps": report["derive_steps"], "open_obligations": goals["open_count"],
            "hints": goals["hints"], "total_error": goals["total_error"], "reward": goals["reward"],
        }

    if method == "goals":
        spec = _optional_spec(params, cfg)
        if bool(params.get("certify", False)):
            cert = _certify_bounded(source, spec, _resolve_timeout(params, cfg), paths, cfg)
            state = extract_goals(cert.report, cert)
        else:
            state = extract_goals(_verify(source, spec, paths))
        state["file"] = filename
        return state

    if method == "certify":
        cert = _certify_bounded(source, _optional_spec(params, cfg), _resolve_timeout(params, cfg), paths, cfg)
        return {
            "file": filename, "passed": cert.passed, "status": cert.report["status"],
            "diagnostics": cert.report["diagnostics"], "obligations": [vars(c) for c in cert.certificates],
            "conservation": [vars(c) for c in cert.conservation_certificates],
            "consistency": [vars(c) for c in cert.consistency_certificates],
            "derive_steps": list(cert.derive_certificates), "goals": extract_goals(cert.report, cert),
        }

    raise KeyError(method)


def dispatch_rpc_request(request: Any, config: RpcConfig | None = None) -> dict[str, Any]:
    """Validates and executes a single decoded JSON-RPC 2.0 request object."""
    cfg = config or RpcConfig()
    if not isinstance(request, Mapping):
        return rpc_error(None, -32600, "request must be a JSON object")
    req_id, method, params = request.get("id"), request.get("method"), request.get("params")
    if not isinstance(method, str):
        return rpc_error(req_id, -32600, "missing string `method`")
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        return rpc_error(req_id, -32602, "`params` must be a JSON object")
    try:
        return _ok(req_id, _dispatch_method(method, params, cfg))
    except KeyError:
        return rpc_error(req_id, -32601, f"method not found: {method}")
    except ValueError as exc:
        return rpc_error(req_id, -32602, str(exc))
    except Exception as exc:  # noqa: BLE001
        return rpc_error(req_id, -32603, f"internal error: {exc}")
