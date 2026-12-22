"""Public Python API of Arche: static verification of `.arc` sources, oracle certification, RL scoring, and simulation.
Inputs: source `str`, file paths, reports; outputs: version `str`, report `dict`s, `Certification`, `Certificate`, `ErrorSignal`, `StepResult`."""

from typing import TYPE_CHECKING, Any

from arche._native import verify, verify_batch, version
from arche.certification import Certification, certify, certify_batch
from arche.library import load
from arche.oracles.sympy_oracle import Certificate
from arche.scoring import (
    ErrorSignal,
    SpanPenalty,
    project_spans_to_tokens,
    score_verification,
)
from arche.sim import CompiledSystem, StepResult, SystemSimulator, compile_system

if TYPE_CHECKING:
    from arche.sim import DifferentiableStep, DifferentiableSystem

__version__: str = version()

__all__ = [
    "Certificate",
    "Certification",
    "CompiledSystem",
    "DifferentiableStep",
    "DifferentiableSystem",
    "ErrorSignal",
    "SpanPenalty",
    "StepResult",
    "SystemSimulator",
    "__version__",
    "certify",
    "certify_batch",
    "compile_system",
    "load",
    "project_spans_to_tokens",
    "score_verification",
    "verify",
    "verify_batch",
    "version",
]


def __getattr__(name: str) -> Any:
    # Deferred by `arche.sim`, so that PyTorch is imported only if it is used.
    if name in ("DifferentiableStep", "DifferentiableSystem"):
        from arche import sim

        return getattr(sim, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
