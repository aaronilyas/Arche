"""Public Python API for the Arche dimensional analysis engine.
Inputs: `()` via `version()`; outputs: `str` package version via `version()` and `__version__`."""

from arche._native import version

__version__: str = version()

__all__ = ["version", "__version__"]
