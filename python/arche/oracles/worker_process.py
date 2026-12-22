"""A persistent worker subprocess that answers one line with one line and is killed when out of time.
Inputs: a module name (`str`), request lines (`bytes`), timeouts (`float` seconds); output: reply lines (`bytes`)."""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
from pathlib import Path

_STARTUP_TIMEOUT = 120.0
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]


class WorkerError(Exception):
    """The worker did not start, or died before replying."""


class WorkerProcess:
    """Started on first use, and again after a failure or in a forked process. Safe to use from threads."""

    def __init__(self, module: str) -> None:
        self._module = module
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        atexit.register(self._stop)
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._forget)

    def request(self, line: bytes, timeout: float) -> bytes:
        """Sends `line` and returns the reply. Raises `TimeoutError` or `WorkerError`; starting the worker
        does not count against `timeout`."""
        with self._lock:
            try:
                if self._process is None or self._process.poll() is not None:
                    self._start()
                return self._exchange(line, timeout)
            except BaseException:
                # A late reply must never be taken for the reply to the next request.
                self._stop()
                raise

    def _start(self) -> None:
        self._stop()
        path = os.pathsep.join(filter(None, (str(_PACKAGE_ROOT), os.environ.get("PYTHONPATH"))))
        environment = {
            **os.environ,
            "PYTHONPATH": path,
            "PYTHONSAFEPATH": "1",  # A `sympy.py` in the working directory must not replace the oracle.
            "PYTHONHASHSEED": "0",  # SymPy's search order, and so its verdict, may depend on hashes.
        }
        self._process = subprocess.Popen(
            [sys.executable, "-m", self._module],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,  # A fork must not duplicate buffered data.
            env=environment,
        )
        try:
            self._exchange(b"", _STARTUP_TIMEOUT)
        except (TimeoutError, WorkerError) as error:
            command = f"{sys.executable} -m {self._module}"
            raise WorkerError(f"the oracle did not start; try `{command}`") from error

    def _exchange(self, line: bytes, timeout: float) -> bytes:
        process = self._process
        assert process is not None and process.stdin is not None and process.stdout is not None
        expired = threading.Event()

        def expire() -> None:
            expired.set()
            process.kill()

        timer = threading.Timer(min(timeout, threading.TIMEOUT_MAX), expire)
        timer.daemon = True
        timer.start()
        try:
            unsent = memoryview(line)
            while unsent:
                unsent = unsent[process.stdin.write(unsent) :]
            reply = process.stdout.readline()
        except OSError:  # The worker is gone.
            reply = b""
        finally:
            timer.cancel()
            timer.join()
        if expired.is_set():
            raise TimeoutError
        if not reply.endswith(b"\n"):
            raise WorkerError("the oracle died before replying")
        return reply

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        process.kill()
        with process:  # Closes the pipes and waits.
            pass

    def _forget(self) -> None:
        """Runs in a forked child, whose copy of the worker belongs to its parent."""
        self._lock = threading.Lock()
        process, self._process = self._process, None
        if process is None:
            return
        process.returncode = 0  # Not ours to wait for.
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                pipe.close()  # Otherwise the worker would outlive its parent for as long as we live.
