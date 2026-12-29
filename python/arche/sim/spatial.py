"""Meaning of `grad`, `div`, `curl`, and `laplacian` for states without spatial coordinates.
Inputs: `SpatialMode`, wavenumber and length names, operator overrides; output: `SpatialClosure`."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

SpatialMode = Literal["modal", "external"]
# Receives the operator's argument and all quantities known so far; returns the applied operator.
SpatialOperator = Callable[[Any, Mapping[str, Any]], Any]

TIME_DERIVATIVE = "ddt"
SPATIAL_OPERATORS = frozenset({"grad", "div", "curl", "laplacian"})
OPERATORS = SPATIAL_OPERATORS | {TIME_DERIVATIVE}

_WAVENUMBER_DIMENSION = [-1, 0, 0, 0, 0, 0, 0]
_LENGTH_DIMENSION = [1, 0, 0, 0, 0, 0, 0]
_WAVENUMBER = "wavenumber"


@dataclass(frozen=True)
class SpatialClosure:
    """In mode "modal", quantities are amplitudes of one Fourier mode of wavenumber k. Even quantities go as
    cos(kx) and odd ones, such as fluxes, as -sin(kx). So `grad` maps even -> odd by +k and odd -> even by -k
    (making `grad(grad(u)) = div(grad(u)) = laplacian(u) = -k^2 * u`), `div` maps odd -> even by -k, and `curl`
    of a 1D scalar vanishes (`div(curl(u)) = 0`).

    In mode "external", every term must be computed by `operators`, given as a value (`"laplacian(c)"`), or
    follow from an equation. `operators` take precedence in both modes."""

    mode: SpatialMode = "modal"
    wavenumber: str = _WAVENUMBER
    # Without a wavenumber, the mode is the slowest one of a closed layer this thick: k = pi / L.
    length: str | None = None
    operators: Mapping[str, SpatialOperator] = field(default_factory=dict)

    def ready(self, operator: str, env: Mapping[str, Any]) -> bool:
        """Whether `operator` can be applied to a known argument."""
        if operator in self.operators:
            return True
        if self.mode == "modal" and operator == "curl":
            return True
        return self.mode == "modal" and operator in SPATIAL_OPERATORS and self.wavenumber in env

    def apply(self, operator: str, argument: Any, env: Mapping[str, Any], *, odd: bool = False) -> Any:
        """Applies an operator that is `ready`."""
        if operator in self.operators:
            return self.operators[operator](argument, env)
        if operator == "curl":
            return 0.0 * argument
        k = env[self.wavenumber]
        if operator == "laplacian":
            return -(k * k) * argument
        if operator == "div":
            return -k * argument
        return (-k if odd else k) * argument

    def default_wavenumber(self, env: Mapping[str, Any]) -> Any:
        """The wavenumber implied by the length scale."""
        return math.pi / env[self.length]

    def structural(self) -> SpatialClosure:
        """The same closure without calling user code, for finding out what depends on what."""
        return replace(self, operators={name: lambda argument, _: argument for name in self.operators})


def build_closure(
    mode: SpatialMode,
    dimensions: Mapping[str, list[int | list[int]] | None],
    operators: Mapping[str, SpatialOperator] | None,
) -> SpatialClosure:
    """Finds the wavenumber `k` and the length scale `L`, unless these names have other dimensions: `k` may
    well be a conductivity. The wavenumber can then be given under the name `wavenumber`."""
    if mode not in ("modal", "external"):
        raise ValueError(f"spatial_mode must be 'modal' or 'external', found {mode!r}")
    unknown = set(operators or ()) - SPATIAL_OPERATORS
    if unknown:
        raise ValueError(f"unknown spatial operators: {', '.join(sorted(unknown))}")
    names = [n for n in ("k", _WAVENUMBER) if dimensions.get(n) == _WAVENUMBER_DIMENSION]
    length = "L" if dimensions.get("L") == _LENGTH_DIMENSION else None
    return SpatialClosure(mode, names[0] if names else _WAVENUMBER, length, dict(operators or {}))
