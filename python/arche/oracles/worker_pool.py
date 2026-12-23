"""Thread-safe bounded pool of persistent worker subprocesses with lazy startup and fault isolation.
Inputs: module name `str`, `max_workers: int`, request `bytes`, timeouts `float`; outputs: reply `bytes`."""

from __future__ import annotations

import atexit
import os
import threading
import weakref
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from arche.oracles.worker_process import WorkerError, WorkerProcess

_POOL_LOCK = threading.Lock()
_LIVE_POOLS: weakref.WeakSet[WorkerPool] = weakref.WeakSet()


def default_max_workers() -> int:
    """Returns the default upper bound on concurrent oracle worker subprocesses."""
    return max(1, min(os.cpu_count() or 1, 8))


class WorkerPool:
    """Bounded, lazily started pool of `WorkerProcess` instances with isolated fault recovery."""

    def __init__(
        self,
        module: str,
        max_workers: int | None = None,
        *,
        primary_worker: WorkerProcess | None = None,
    ) -> None:
        resolved = default_max_workers() if max_workers is None else max_workers
        if resolved < 1:
            raise ValueError(f"max_workers must be >= 1, found {resolved}")
        self._module = module
        self._max_workers = resolved
        self._active_limits: list[int] = []
        self._primary = primary_worker
        self._lock = threading.Lock()
        self._available = threading.Condition(self._lock)
        self._idle: deque[WorkerProcess] = deque()
        self._all: list[WorkerProcess] = []
        self._closed = False
        if primary_worker is not None:
            self._idle.append(primary_worker)
            self._all.append(primary_worker)
        with _POOL_LOCK:
            _LIVE_POOLS.add(self)

    @property
    def max_workers(self) -> int:
        return self._max_workers

    def active_worker_count(self) -> int:
        with self._lock:
            return len(self._all)

    def request(self, line: bytes, timeout: float) -> bytes:
        """Dispatches one request line on an available worker, isolating timeouts and crashes."""
        worker = self._acquire()
        failed = False
        try:
            return worker.request(line, timeout)
        except BaseException:
            failed = True
            raise
        finally:
            self._release(worker, failed=failed)

    def map_requests(
        self,
        lines: Sequence[bytes],
        timeout: float,
        *,
        max_workers: int | None = None,
    ) -> list[tuple[bytes | None, Exception | None]]:
        """Runs request lines concurrently across pooled workers, preserving input order."""
        if not lines:
            return []
        if max_workers is not None and max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, found {max_workers}")
        limit = self._max_workers if max_workers is None else max_workers
        raised_limit = limit > self._max_workers
        if raised_limit:
            with self._available:
                self._active_limits.append(limit)
                self._available.notify_all()

        def run_one(payload: bytes) -> tuple[bytes | None, Exception | None]:
            try:
                return self.request(payload, timeout), None
            except (TimeoutError, WorkerError) as error:
                return None, error

        try:
            concurrency = min(len(lines), limit)
            if concurrency <= 1:
                return [run_one(payload) for payload in lines]
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                return list(executor.map(run_one, lines))
        finally:
            if raised_limit:
                to_close: list[WorkerProcess] = []
                with self._available:
                    if limit in self._active_limits:
                        self._active_limits.remove(limit)
                    to_close = self._trim_idle_locked()
                    self._available.notify_all()
                for worker in to_close:
                    worker.close()

    def close(self) -> None:
        """Stops every worker in the pool and prevents new requests."""
        with self._available:
            self._closed = True
            workers = list(self._all)
            self._all.clear()
            self._idle.clear()
            self._active_limits.clear()
            self._available.notify_all()
        for worker in workers:
            worker.close()

    def _effective_max(self) -> int:
        return max(self._max_workers, max(self._active_limits, default=self._max_workers))

    def _trim_idle_locked(self) -> list[WorkerProcess]:
        cap = self._effective_max()
        to_close: list[WorkerProcess] = []
        kept: deque[WorkerProcess] = deque()
        while self._idle:
            worker = self._idle.pop()
            if len(self._all) > cap and worker is not self._primary:
                if worker in self._all:
                    self._all.remove(worker)
                to_close.append(worker)
            else:
                kept.appendleft(worker)
        self._idle = kept
        return to_close

    def _acquire(self) -> WorkerProcess:
        with self._available:
            while not self._idle and len(self._all) >= self._effective_max():
                if self._closed:
                    raise WorkerError("worker pool is closed")
                self._available.wait()
            if self._closed:
                raise WorkerError("worker pool is closed")
            if self._idle:
                return self._idle.popleft()
            worker = WorkerProcess(self._module)
            self._all.append(worker)
            return worker

    def _release(self, worker: WorkerProcess, *, failed: bool) -> None:
        drop_worker = False
        with self._available:
            if self._closed:
                drop_worker = True
            elif (failed or len(self._all) > self._effective_max()) and worker is not self._primary:
                if worker in self._all:
                    self._all.remove(worker)
                drop_worker = True
                self._available.notify()
            else:
                self._idle.append(worker)
                self._available.notify()
        if drop_worker:
            worker.close()

    def _reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._available = threading.Condition(self._lock)
        self._idle = deque()
        self._all = []
        self._active_limits = []
        self._closed = False
        if self._primary is not None:
            self._idle.append(self._primary)
            self._all.append(self._primary)


def _close_all_pools() -> None:
    with _POOL_LOCK:
        pools = list(_LIVE_POOLS)
    for pool in pools:
        pool.close()


def _reset_all_pools() -> None:
    global _POOL_LOCK
    _POOL_LOCK = threading.Lock()
    for pool in list(_LIVE_POOLS):
        pool._reset_after_fork()


atexit.register(_close_all_pools)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_all_pools)
