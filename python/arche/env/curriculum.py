"""Deterministic procedural curriculum generating valid and faulty `.arc` physics scenarios for RL and training.
Inputs: RNG seed `int`, sample counts `int`, split/fault filters; outputs: `Scenario` instances."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = ["FAULT_KINDS", "Scenario", "CurriculumGenerator"]

Split = Literal["train", "eval"]
FAULT_KINDS: tuple[str, ...] = ("unit_mismatch", "regime_violation", "idealization_violation")
_ALL_CATEGORIES: tuple[str, ...] = ("valid", *FAULT_KINDS)

# Strictly disjoint physical parameter ranges AND dimensionless decay D * k^2 * dt between train and eval.
# Train D*k^2*dt in [0.012, 0.198]; eval D*k^2*dt in [0.358, 1.088]; both satisfy L > 10 nm, c < 50, k*L < 50.
_PARAM_RANGES: dict[Split, dict[str, tuple[float, float]]] = {
    "train": {
        "D": (4.0e-10, 8.0e-10),
        "L": (5.0e-5, 2.0e-4),
        "c": (1.0, 12.0),
        "T": (280.0, 315.0),
        "k": (1.0e4, 1.5e4),
        "dt": (0.3, 1.1),
        "L_small": (1.0e-9, 8.0e-9),
        "D_neg": (-8.0e-10, -4.0e-10),
        "c_high": (60.0, 140.0),
        "kl_high": (65.0, 120.0),
    },
    "eval": {
        "D": (1.0e-9, 1.6e-9),
        "L": (2.5e-4, 8.0e-4),
        "c": (15.0, 35.0),
        "T": (320.0, 360.0),
        "k": (1.6e4, 2.0e4),
        "dt": (1.4, 1.7),
        "L_small": (2.0e-10, 9.0e-10),
        "D_neg": (-1.6e-9, -1.0e-9),
        "c_high": (160.0, 320.0),
        "kl_high": (150.0, 300.0),
    },
}


@dataclass(frozen=True)
class Scenario:
    """A parameterized `.arc` physics scenario with initial state, controls, step size, and ground-truth labels."""

    name: str
    domain: str
    source: str
    system: str | None
    initial_state: dict[str, float]
    controls: dict[str, float]
    dt: float
    expected_valid: bool
    fault_kind: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


class CurriculumGenerator:
    """Deterministic seeded generator of train and held-out eval `.arc` diffusion scenarios."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self._rngs: dict[Split, random.Random] = {
            "train": random.Random(self.seed * 2 + 1),
            "eval": random.Random(self.seed * 2 + 2),
        }
        self._counters: dict[Split, int] = {"train": 0, "eval": 0}

    def sample_train(
        self, n: int, *, kinds: Sequence[str] | None = None, valid_only: bool = False
    ) -> list[Scenario]:
        """Samples `n` training scenarios from the training parameter regime."""
        return self._sample(n, split="train", kinds=kinds, valid_only=valid_only)

    def sample_eval(
        self, n: int, *, kinds: Sequence[str] | None = None, valid_only: bool = False
    ) -> list[Scenario]:
        """Samples `n` held-out evaluation scenarios from disjoint physical scales."""
        return self._sample(n, split="eval", kinds=kinds, valid_only=valid_only)

    def _sample(
        self, n: int, *, split: Split, kinds: Sequence[str] | None, valid_only: bool
    ) -> list[Scenario]:
        if n < 0:
            raise ValueError(f"sample count must be non-negative, got {n}")
        if valid_only:
            pool: tuple[str, ...] = ("valid",)
        elif kinds is None:
            pool = _ALL_CATEGORIES
        else:
            unknown = set(kinds) - set(_ALL_CATEGORIES)
            if unknown:
                raise ValueError(f"unknown scenario kinds {sorted(unknown)}; expected subset of {_ALL_CATEGORIES}")
            if not kinds:
                raise ValueError("kinds must not be empty")
            pool = tuple(kinds)

        scenarios: list[Scenario] = []
        for _ in range(n):
            idx = self._counters[split]
            self._counters[split] += 1
            category = pool[idx % len(pool)]
            variant = (idx // len(pool)) % 2
            scenarios.append(self._build(split, category, idx, variant))
        return scenarios

    def _build(self, split: Split, category: str, idx: int, variant: int) -> Scenario:
        rng = self._rngs[split]
        b = _PARAM_RANGES[split]
        params = {
            "D": _log_uniform(rng, *b["D"]),
            "L": _log_uniform(rng, *b["L"]),
            "c": rng.uniform(*b["c"]),
            "T": rng.uniform(*b["T"]),
            "k": _log_uniform(rng, *b["k"]),
            "dt": rng.uniform(*b["dt"]),
        }

        if category == "valid":
            template = "fickian_diffusion" if variant == 0 else "modal_decay"
            source, sys_name = _render_modal_decay(params) if template == "modal_decay" else _render_fickian(params)
            return _pack(split, f"{split}_{template}_{idx}", template, source, sys_name, params, True, None, None)

        if category == "unit_mismatch":
            subfault = "D_velocity_unit" if variant == 0 else "c_area_unit"
            d_unit = "m/s" if variant == 0 else "m^2/s"
            c_unit = "mol/m^2" if variant == 1 else "mol/m^3"
            source, sys_name = _render_fickian(params, d_unit=d_unit, c_unit=c_unit)
            return _pack(
                split, f"{split}_unit_{subfault}_{idx}", "fickian_diffusion", source, sys_name,
                params, False, "unit_mismatch", subfault,
            )

        if category == "regime_violation":
            if variant == 0:
                subfault = "continuum_L_too_small"
                params["L"] = _log_uniform(rng, *b["L_small"])
            else:
                subfault = "uphill_D_negative"
                params["D"] = -_log_uniform(rng, -b["D_neg"][1], -b["D_neg"][0])
            source, sys_name = _render_fickian(params)
            return _pack(
                split, f"{split}_regime_{subfault}_{idx}", "fickian_diffusion", source, sys_name,
                params, False, "regime_violation", subfault,
            )

        if variant == 0:
            subfault = "concentrated_solution"
            params["c"] = rng.uniform(*b["c_high"])
        else:
            subfault = "short_wavelength_kl"
            params["k"] = rng.uniform(*b["kl_high"]) / params["L"]
        source, sys_name = _render_fickian(params)
        return _pack(
            split, f"{split}_idealization_{subfault}_{idx}", "fickian_diffusion", source, sys_name,
            params, False, "idealization_violation", subfault,
        )


def _log_uniform(rng: random.Random, low: float, high: float) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _pack(
    split: Split,
    name: str,
    domain: str,
    source: str,
    system: str,
    params: dict[str, float],
    expected_valid: bool,
    fault_kind: str | None,
    subfault: str | None,
) -> Scenario:
    return Scenario(
        name=name,
        domain=domain,
        source=source,
        system=system,
        initial_state={"c": params["c"]},
        controls={"D": params["D"], "L": params["L"], "T": params["T"], "k": params["k"]},
        dt=params["dt"],
        expected_valid=expected_valid,
        fault_kind=fault_kind,
        metadata={"split": split, "template": domain, "subfault": subfault, "parameters": dict(params)},
    )


def _render_fickian(params: dict[str, float], *, d_unit: str = "m^2/s", c_unit: str = "mol/m^3") -> tuple[str, str]:
    source = f"""\
trait Conserves {{ J: mol/m^2/s; }}
trait HasDiffusion {{ D: m^2/s; c: mol/m^3; }}
trait HasFreeEnergy {{ mu: J/mol; T: K; }}

field FickianDiffusion : HasDiffusion + Conserves + HasFreeEnergy {{
    L: m;
    k: 1/m;
    decay: 1/s;
    sigma: W/m^3/K;
    regime: L > 10 nm;
    regime: D > 0;
    regime: T > 0;
    regime: c > 0;
    regime: decay >= 0;
    regime: sigma >= 0;
    assume: c < 50 mol/m^3;
    assume: k * L < 50;
}}

system DiffusionCase : FickianDiffusion {{
    params:
        L = {params['L']:.6g} m,
        D = {params['D']:.6g} {d_unit},
        T = {params['T']:.6g} K,
        c = {params['c']:.6g} {c_unit},
        R = 8.314462618 J/mol/K,
        k = {params['k']:.6g} m^-1,
        decay = D * k^2;
    eq: J = -D * grad(c);
    eq: ddt(c) + div(J) = 0;
    eq: ddt(c) = D * laplacian(c);
    eq: grad(mu) = R * T * grad(c) / c;
    eq: sigma = -J * grad(mu) / T;
}}
"""
    return source, "DiffusionCase"


def _render_modal_decay(params: dict[str, float]) -> tuple[str, str]:
    source = f"""\
trait HasDiffusion {{ D: m^2/s; c: mol/m^3; }}

field ModalDecayField : HasDiffusion {{
    L: m;
    T: K;
    k: 1/m;
    decay: 1/s;
    regime: L > 10 nm;
    regime: D > 0;
    regime: T > 0;
    regime: c > 0;
    regime: decay >= 0;
    assume: c < 50 mol/m^3;
    assume: k * L < 50;
}}

system ModalDecayCase : ModalDecayField {{
    params:
        L = {params['L']:.6g} m,
        D = {params['D']:.6g} m^2/s,
        T = {params['T']:.6g} K,
        c = {params['c']:.6g} mol/m^3,
        k = {params['k']:.6g} m^-1,
        decay = D * k^2;
    eq: ddt(c) = -decay * c;
}}
"""
    return source, "ModalDecayCase"
