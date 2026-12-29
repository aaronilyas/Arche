"""Persistent Unix-socket JSON-RPC 2.0 Goal Server for interactive Arche verification, execution, and certification.
Inputs: NDJSON JSON-RPC 2.0 requests (`check`, `run`, `test`, `goals`, `certify`, `ping`); outputs: JSON-RPC 2.0 responses."""

from __future__ import annotations

import json
import os
import socketserver
import stat
import threading
from pathlib import Path
from typing import Any

import arche
from arche.certification import SearchPaths
from arche.formatters import format_dimension, format_runtime_value
from arche.repl_client import ArcheRpcClient, ArcheRpcError, rpc_call
from arche.repl_dispatch import (
    DEFAULT_MAX_CONNECTIONS,
    DEFAULT_MAX_OBLIGATIONS,
    DEFAULT_MAX_REQUEST_BYTES,
    DEFAULT_MAX_RUN_STEPS,
    DEFAULT_MAX_TIMEOUT,
    DEFAULT_TIMEOUT,
    RpcConfig,
    dispatch_rpc_request,
    rpc_error,
)

__all__ = [
    "ArcheRpcClient",
    "ArcheRpcError",
    "ArcheRpcServer",
    "DEFAULT_MAX_CONNECTIONS",
    "DEFAULT_MAX_OBLIGATIONS",
    "DEFAULT_MAX_REQUEST_BYTES",
    "DEFAULT_MAX_RUN_STEPS",
    "RpcConfig",
    "dispatch_rpc_request",
    "format_dimension",
    "format_runtime_value",
    "rpc_call",
]


def _reject_nonfinite_json(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def _handle_rpc_line(raw_line: bytes, cfg: RpcConfig) -> dict[str, Any]:
    if len(raw_line) > cfg.max_request_bytes:
        return rpc_error(None, -32600, f"request exceeds max_request_bytes ({cfg.max_request_bytes})")
    try:
        decoded = json.loads(raw_line.decode("utf-8"), parse_constant=_reject_nonfinite_json)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return rpc_error(None, -32700, f"parse error: {exc}")
    return dispatch_rpc_request(decoded, cfg)


class _ThreadingUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: str, request_handler: type[socketserver.BaseRequestHandler], max_connections: int) -> None:
        self._conn_sem = threading.BoundedSemaphore(max_connections)
        super().__init__(server_address, request_handler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._conn_sem.acquire(blocking=False):
            try:
                request.settimeout(0.2)
                request.sendall((json.dumps(rpc_error(None, -32000, "server busy")) + "\n").encode("utf-8"))
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


class ArcheRpcServer:
    """Persistent Unix-socket NDJSON JSON-RPC server with request size caps, connection limits, and warm workers."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        *,
        search_paths: SearchPaths = None,
        default_timeout: float = DEFAULT_TIMEOUT,
        max_timeout: float = DEFAULT_MAX_TIMEOUT,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        max_run_steps: int = DEFAULT_MAX_RUN_STEPS,
        connection_timeout: float = 30.0,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        max_obligations: int = DEFAULT_MAX_OBLIGATIONS,
        allow_client_search_paths: bool = False,
        locked_spec_source: str | None = None,
        warm_sympy: bool = False,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.config = RpcConfig(
            search_paths=tuple(os.fspath(p) for p in search_paths) if search_paths is not None else None,
            default_timeout=float(default_timeout),
            max_timeout=float(max_timeout),
            max_request_bytes=int(max_request_bytes),
            max_run_steps=int(max_run_steps),
            connection_timeout=float(connection_timeout),
            max_connections=int(max_connections),
            max_obligations=int(max_obligations),
            allow_client_search_paths=bool(allow_client_search_paths),
            locked_spec_source=locked_spec_source,
        )
        self._prepare_socket_path()
        cfg = self.config

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                self.request.settimeout(cfg.connection_timeout)
                while True:
                    try:
                        line = self.rfile.readline(cfg.max_request_bytes + 1)
                    except OSError:
                        return
                    if not line:
                        return
                    self.wfile.write((json.dumps(_handle_rpc_line(line, cfg)) + "\n").encode("utf-8"))
                    self.wfile.flush()
                    if len(line) > cfg.max_request_bytes:
                        return

        self._server = _ThreadingUnixServer(os.fspath(self.socket_path), _Handler, cfg.max_connections)
        os.chmod(self.socket_path, 0o600)
        self._state_lock = threading.Lock()
        self._serving = False
        self._closed = False
        self._thread: threading.Thread | None = None
        arche.verify("fn _arche_warm() -> 1 { 1 }")
        if warm_sympy:
            threading.Thread(target=self._warm_sympy_worker, daemon=True).start()

    def _prepare_socket_path(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists() or self.socket_path.is_symlink():
            if not stat.S_ISSOCK(self.socket_path.lstat().st_mode):
                raise ValueError(f"refusing to unlink non-socket path: {self.socket_path}")
            self.socket_path.unlink()

    def _warm_sympy_worker(self) -> None:
        try:
            arche.certify(
                "fn _w(x: 1) -> 1 requires: x > 0; ensures: result == x { x }",
                timeout=self.config.default_timeout,
            )
        except Exception:  # noqa: BLE001
            pass

    def _run_serve_forever(self) -> None:
        try:
            self._server.serve_forever()
        finally:
            with self._state_lock:
                self._serving = False

    def start(self) -> ArcheRpcServer:
        """Starts serving requests in a background daemon thread."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("cannot start a closed ArcheRpcServer")
            if self._thread is None:
                self._serving = True
                self._thread = threading.Thread(target=self._run_serve_forever, daemon=True)
                self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Serves JSON-RPC requests in the foreground until `close()` or interrupt."""
        with self._state_lock:
            if self._closed:
                return
            self._serving = True
        self._run_serve_forever()

    def close(self) -> None:
        """Shuts down the server cleanly and unlinks the Unix socket file without deadlocking."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            should_shutdown = self._serving
            thread = self._thread
            self._thread = None
        if should_shutdown:
            self._server.shutdown()
        if thread is not None:
            thread.join(timeout=2.0)
        self._server.server_close()
        try:
            if self.socket_path.exists() and stat.S_ISSOCK(self.socket_path.lstat().st_mode):
                self.socket_path.unlink()
        except OSError:
            pass

    def __enter__(self) -> ArcheRpcServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()
