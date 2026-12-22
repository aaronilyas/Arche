"""Executable next-state physics compiled from `.arc` programs, on NumPy/SciPy and differentiably on PyTorch.
Inputs: `.arc` source `str`, state and control mappings; outputs: `CompiledSystem`, `StepResult`, `DifferentiableStep`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from arche.sim.ir import CompiledSystem, SimulationError, compile_system
from arche.sim.simulator import StepResult, SystemSimulator

if TYPE_CHECKING:
    from arche.sim.differentiable import DifferentiableStep, DifferentiableSystem

__all__ = [
    "CompiledSystem",
    "DifferentiableStep",
    "DifferentiableSystem",
    "SimulationError",
    "StepResult",
    "SystemSimulator",
    "compile_system",
]


def __getattr__(name: str) -> Any:
    # PyTorch is optional and slow to import, so it is loaded on first use.
    if name in ("DifferentiableStep", "DifferentiableSystem"):
        from arche.sim import differentiable

        return getattr(differentiable, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
