"""Lightweight stdlib-only Unix-socket JSON-RPC 2.0 client for talking to `arche serve` or sandbox `ArcheService`.
Inputs: Unix socket path `str`, RPC method `str`, and JSON-serializable `params`; outputs: decoded result `dict`s."""

from __future__ import annotations

import json
import math
import os
import socket
from collections.abc import Mapping
from typing import Any

__all__ = ["ArcheRpcClient", "ArcheRpcError", "DEFAULT_MAX_RESPONSE_BYTES", "rpc_call"]

DEFAULT_MAX_RESPONSE_BYTES = 1_048_576


class ArcheRpcError(RuntimeError):
    """Structured JSON-RPC 2.0 error returned by an Arche Goal Server."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"RPC error {code}: {message}")
        self.code = int(code)
        self.message = str(message)
        self.data = data


def _read_line(sock: socket.socket, max_bytes: int, pending: bytearray | None = None) -> bytes:
    buf = pending if pending is not None else bytearray()
    while True:
        nl = buf.find(b"\n")
        if nl >= 0:
            if nl > max_bytes:
                del buf[: nl + 1]
                raise ArcheRpcError(-32000, f"server response exceeded {max_bytes} bytes")
            line = bytes(buf[:nl])
            del buf[: nl + 1]
            return line
        if len(buf) > max_bytes:
            buf.clear()
            raise ArcheRpcError(-32000, f"server response exceeded {max_bytes} bytes")
        chunk = sock.recv(min(65536, max_bytes - len(buf) + 1))
        if not chunk:
            if len(buf) > max_bytes:
                buf.clear()
                raise ArcheRpcError(-32000, f"server response exceeded {max_bytes} bytes")
            line = bytes(buf)
            buf.clear()
            return line
        buf.extend(chunk)


def _decode_response(raw: bytes, expected_id: int | str) -> dict[str, Any]:
    if not raw:
        raise ArcheRpcError(-32000, "empty response from Arche server")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArcheRpcError(-32700, f"invalid JSON response from Arche server: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArcheRpcError(-32600, "malformed JSON-RPC response object")
    if "error" in payload and payload["error"] is not None:
        err = payload["error"]
        if isinstance(err, Mapping):
            raise ArcheRpcError(int(err.get("code", -32603)), str(err.get("message", "RPC failed")), err.get("data"))
        raise ArcheRpcError(-32603, str(err))
    if payload.get("id") != expected_id:
        raise ArcheRpcError(-32603, f"mismatched RPC response id: expected {expected_id!r}, got {payload.get('id')!r}")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ArcheRpcError(-32603, "expected JSON object in JSON-RPC `result`")
    return result


def rpc_call(
    socket_path: str | os.PathLike[str],
    method: str,
    params: Mapping[str, Any] | None = None,
    *,
    timeout: float = 15.0,
    request_id: int | str = 1,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
) -> dict[str, Any]:
    """Performs a single NDJSON JSON-RPC 2.0 request over a Unix domain socket."""
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("`timeout` must be a positive finite number")
    if max_response_bytes < 1:
        raise ValueError("`max_response_bytes` must be a positive integer")
    wire = (json.dumps({"jsonrpc": "2.0", "id": request_id, "method": method, "params": dict(params or {})}) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(os.fspath(socket_path))
        sock.sendall(wire)
        raw = _read_line(sock, max_response_bytes)
    return _decode_response(raw, request_id)


class ArcheRpcClient:
    """Reusable persistent Unix-socket JSON-RPC client with automatic reconnect."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        *,
        timeout: float = 15.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        self.socket_path = os.fspath(socket_path)
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0.0:
            raise ValueError("`timeout` must be a positive finite number")
        self.max_response_bytes = int(max_response_bytes)
        if self.max_response_bytes < 1:
            raise ValueError("`max_response_bytes` must be a positive integer")
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._next_id = 1

    def _connect(self) -> socket.socket:
        if self._sock is None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout)
            sock.connect(self.socket_path)
            self._sock = sock
        return self._sock

    def close(self) -> None:
        self._buf.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self) -> ArcheRpcClient:
        self._connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def call(self, method: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        wire = (json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": dict(params or {})}) + "\n").encode("utf-8")
        for attempt in range(2):
            sock = self._connect()
            try:
                sock.sendall(wire)
                raw = _read_line(sock, self.max_response_bytes, self._buf)
            except TimeoutError:
                self.close()
                raise
            except ArcheRpcError:
                self.close()
                raise
            except OSError:
                self.close()
                if attempt == 1:
                    raise
                continue
            if not raw and attempt == 0:
                self.close()
                continue
            return _decode_response(raw, req_id)
        raise ArcheRpcError(-32000, "failed to communicate with Arche server")

    def ping(self) -> dict[str, Any]:
        return self.call("ping")

    def check(self, source: str, *, spec_source: str | None = None, filename: str | None = None) -> dict[str, Any]:
        return self.call("check", {"source": source, "spec_source": spec_source, "filename": filename})

    def run(
        self,
        source: str,
        entry: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        return self.call("run", {"source": source, "entry": entry, "inputs": dict(inputs or {}), "max_steps": max_steps})

    def test(self, source: str, spec_source: str, *, filename: str | None = None) -> dict[str, Any]:
        return self.call("test", {"source": source, "spec_source": spec_source, "filename": filename})

    def goals(
        self,
        source: str,
        *,
        spec_source: str | None = None,
        certify: bool = False,
        timeout: float | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        return self.call(
            "goals",
            {"source": source, "spec_source": spec_source, "certify": certify, "timeout": timeout, "filename": filename},
        )

    def certify(
        self,
        source: str,
        *,
        spec_source: str | None = None,
        timeout: float | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        return self.call("certify", {"source": source, "spec_source": spec_source, "timeout": timeout, "filename": filename})
