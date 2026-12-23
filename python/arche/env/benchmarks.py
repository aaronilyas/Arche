"""Multi-domain next-state and code-repair benchmark suites built directly from Arche's `stdlib/` modules.
Inputs: RNG seed `int`, step/split counts `int`, domain names; outputs: `DomainBenchmarkSpec`s and benchmark metric dicts."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche.env.curriculum import Scenario
from arche.env.state_env import NextStateEnv
from arche.library import STDLIB

__all__ = [
    "BENCHMARK_DOMAINS",
    "DomainBenchmarkResult",
    "DomainBenchmarkSpec",
    "build_code_repair_suite",
    "build_multidomain_suite",
    "run_multidomain_benchmark",
]

BENCHMARK_DOMAINS: tuple[str, ...] = ("diffusion", "thermodynamics", "circuits", "mechanics")


@dataclass(frozen=True)
class DomainBenchmarkSpec:
    """Train and held-out eval scenarios grounded in a real `stdlib/` `.arc` system."""

    domain: str
    stdlib_relpath: str
    system: str
    state_keys: tuple[str, ...]
    train_scenarios: tuple[Scenario, ...]
    eval_scenarios: tuple[Scenario, ...]


@dataclass(frozen=True)
class DomainBenchmarkResult:
    """Before/after train and held-out evaluation error metrics for one physics domain."""

    domain: str
    system: str
    train_before: float
    train_after: float
    eval_before: float
    eval_after: float
    updates_triggered: int
    total_steps: int


def _read_stdlib(relpath: str) -> str:
    return (STDLIB / relpath).read_text(encoding="utf-8")


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def _scenario(
    domain: str, split: str, idx: int, src: str, system: str,
    state: dict[str, float], controls: dict[str, float], dt: float, **meta: Any,
) -> Scenario:
    return Scenario(
        name=f"{domain}_{split}_{idx}", domain=domain, source=src, system=system,
        initial_state=state, controls=controls, dt=dt, expected_valid=True,
        fault_kind=None, metadata={"split": split, **meta},
    )


def _sample_diffusion(rng: random.Random, split: str, n: int, src: str) -> tuple[Scenario, ...]:
    # Disjoint raw scales & dimensionless D*k^2*dt: train [0.012, 0.198], eval [0.358, 1.088].
    b = (
        {"D": (4.0e-10, 8.0e-10), "k": (1.0e4, 1.5e4), "c": (2.0, 10.0), "dt": (0.3, 1.1)}
        if split == "train"
        else {"D": (1.0e-9, 1.6e-9), "k": (1.6e4, 2.0e4), "c": (12.0, 30.0), "dt": (1.4, 1.7)}
    )
    return tuple(
        _scenario(
            "diffusion", split, i, src, "GlucoseInWater", {"c": rng.uniform(*b["c"])},
            {"D": d_val, "k": k_val, "L": 1e-4, "T": 298.15}, dt,
            rate=d_val * k_val**2, dimensionless=d_val * k_val**2 * dt,
        )
        for i in range(n)
        for d_val, k_val, dt in ((_log_uniform(rng, *b["D"]), _log_uniform(rng, *b["k"]), rng.uniform(*b["dt"])),)
    )


def _sample_thermodynamics(rng: random.Random, split: str, n: int, src: str) -> tuple[Scenario, ...]:
    # Disjoint raw scales & dimensionless alpha*dt: train [0.024, 0.220], eval [0.364, 1.040].
    b = (
        {"T": (320.0, 390.0), "T_env": (285.0, 305.0), "alpha": (0.04, 0.10), "dt": (0.6, 2.2)}
        if split == "train"
        else {"T": (400.0, 520.0), "T_env": (310.0, 340.0), "alpha": (0.14, 0.26), "dt": (2.6, 4.0)}
    )
    return tuple(
        _scenario(
            "thermodynamics", split, i, src, "NewtonCooling", {"T": rng.uniform(*b["T"])},
            {"T_env": rng.uniform(*b["T_env"]), "alpha": alpha, "C_th": 20.786, "n_mol": 1.0, "V": 0.05},
            dt, rate=alpha, dimensionless=alpha * dt,
        )
        for i in range(n)
        for alpha, dt in ((_log_uniform(rng, *b["alpha"]), rng.uniform(*b["dt"])),)
    )


def _sample_circuits(rng: random.Random, split: str, n: int, src: str) -> tuple[Scenario, ...]:
    # Disjoint raw scales & dimensionless dt/(R*C): train [0.025, 0.225], eval [0.381, 1.076].
    b = (
        {"V": (2.0, 12.0), "R": (2000.0, 4000.0), "C": (20e-6, 40e-6), "dt": (4.0e-3, 9.0e-3)}
        if split == "train"
        else {"V": (15.0, 45.0), "R": (1200.0, 1700.0), "C": (12e-6, 17e-6), "dt": (11.0e-3, 15.5e-3)}
    )
    return tuple(
        _scenario(
            "circuits", split, i, src, "RCDischarge", {"V_cap": rng.uniform(*b["V"])},
            {"R": r_val, "C": c_val}, dt, rate=1.0 / (r_val * c_val), dimensionless=dt / (r_val * c_val),
        )
        for i in range(n)
        for r_val, c_val, dt in ((_log_uniform(rng, *b["R"]), _log_uniform(rng, *b["C"]), rng.uniform(*b["dt"])),)
    )


def _sample_mechanics(rng: random.Random, split: str, n: int, src: str) -> tuple[Scenario, ...]:
    # Disjoint raw scales & dimensionless sqrt(k_spring/m)*dt: train [0.055, 0.141], eval [0.213, 0.407].
    b = (
        {"x": (0.1, 0.4), "v": (-0.3, 0.3), "m": (2.0, 3.0), "k": (10.0, 16.0), "c": (0.2, 0.6), "dt": (0.03, 0.05)}
        if split == "train"
        else {"x": (0.5, 0.9), "v": (0.4, 1.0), "m": (3.5, 4.5), "k": (32.0, 48.0), "c": (0.8, 1.6), "dt": (0.08, 0.11)}
    )
    return tuple(
        _scenario(
            "mechanics", split, i, src, "DampedOscillator",
            {"x": rng.uniform(*b["x"]), "v": rng.uniform(*b["v"])},
            {"m": m_val, "k_spring": k_val, "c_damp": rng.uniform(*b["c"])},
            dt, omega0=math.sqrt(k_val / m_val), dimensionless=math.sqrt(k_val / m_val) * dt,
        )
        for i in range(n)
        for m_val, k_val, dt in ((rng.uniform(*b["m"]), rng.uniform(*b["k"]), rng.uniform(*b["dt"])),)
    )


def build_multidomain_suite(seed: int = 0, n_train: int = 16, n_eval: int = 8) -> dict[str, DomainBenchmarkSpec]:
    """Builds deterministic train and disjoint held-out eval benchmark suites from `stdlib/` modules."""
    rng_train, rng_eval = random.Random(int(seed) * 2 + 1), random.Random(int(seed) * 2 + 2)
    configs = (
        ("diffusion", "physics/diffusion.arc", "GlucoseInWater", ("c",), _sample_diffusion),
        ("thermodynamics", "physics/thermodynamics.arc", "NewtonCooling", ("T",), _sample_thermodynamics),
        ("circuits", "engineering/circuits.arc", "RCDischarge", ("V_cap",), _sample_circuits),
        ("mechanics", "physics/mechanics.arc", "DampedOscillator", ("x", "v"), _sample_mechanics),
    )
    return {
        domain: DomainBenchmarkSpec(
            domain, relpath, system, state_keys,
            sampler(rng_train, "train", n_train, src), sampler(rng_eval, "eval", n_eval, src),
        )
        for domain, relpath, system, state_keys, sampler in configs
        for src in (_read_stdlib(relpath),)
    }


def build_code_repair_suite() -> tuple[tuple[str, str, str], ...]:
    """Returns `(domain, faulty_source, repaired_source)` pairs derived from all five `stdlib/` domain modules."""
    diffusion = _read_stdlib("physics/diffusion.arc")
    mechanics = _read_stdlib("physics/mechanics.arc")
    thermo = _read_stdlib("physics/thermodynamics.arc")
    fluids = _read_stdlib("physics/fluids.arc")
    circuits = _read_stdlib("engineering/circuits.arc")
    return (
        ("diffusion", diffusion.replace("L = 100 µm", "L = 2 nm"), diffusion),
        ("mechanics", mechanics.replace("k_spring = 18 N/m", "k_spring = 18 N"), mechanics),
        ("thermodynamics", thermo.replace("V = 0.05 m^3", "V = 1e-4 m^3"), thermo),
        ("fluids", fluids.replace("v_mean = 0.25 m/s", "v_mean = 1.0 m/s"), fluids),
        ("circuits", circuits.replace("R = 1 kOhm", "R = -1 kOhm"), circuits),
    )


def _make_next_state_mlp(
    state_keys: tuple[str, ...],
    control_keys: tuple[str, ...],
    train_scenarios: Sequence[Scenario],
    hidden: int = 24,
) -> Any:
    """Instantiates one physics-agnostic MLP with train-only z-score scaling and unbiased PyTorch init."""
    import torch
    from torch import Tensor, nn

    class NextStateMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.state_keys, self.control_keys = state_keys, control_keys
            rows = [
                [sc.initial_state[k] for k in state_keys] + [sc.controls[k] for k in control_keys] + [sc.dt]
                for sc in train_scenarios
            ]
            xs = torch.tensor(rows, dtype=torch.float64)
            std = xs.std(dim=0, unbiased=False)
            self.register_buffer("active", std > 1e-12)
            self.register_buffer("x_mean", xs.mean(dim=0))
            self.register_buffer("x_std", std.clamp_min(1e-12))
            out_dim = len(state_keys)
            ys = xs[:, :out_dim]
            self.register_buffer("y_mean", ys.mean(dim=0))
            self.register_buffer("y_std", ys.std(dim=0, unbiased=False).clamp_min(1e-12))
            in_dim = int(self.active.sum().item())
            self.skip = nn.Linear(in_dim, out_dim)
            self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, out_dim))

        def forward(
            self, state: Mapping[str, float], controls: Mapping[str, float], dt: float
        ) -> dict[str, Tensor]:
            raw = torch.tensor(
                [state[k] for k in self.state_keys] + [controls[k] for k in self.control_keys] + [dt],
                dtype=torch.float64,
            )
            feat = ((raw - self.x_mean) / self.x_std)[self.active].to(torch.float32)
            pred = self.y_mean + self.y_std * (self.skip(feat) + self.mlp(feat)).to(torch.float64)
            return {k: pred[i] for i, k in enumerate(self.state_keys)}

    return NextStateMLP()


def run_multidomain_benchmark(
    steps: int = 56,
    seed: int = 0,
    domains: Sequence[str] = BENCHMARK_DOMAINS,
) -> dict[str, Any]:
    """Trains physics-agnostic per-domain MLPs via `ErrorGatedTrainer` across Arche's dynamical systems."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not domains:
        raise ValueError("domains must not be empty")
    unknown = set(domains) - set(BENCHMARK_DOMAINS)
    if unknown:
        raise ValueError(f"unsupported benchmark domains {sorted(unknown)}; expected subset of {BENCHMARK_DOMAINS}")

    import torch

    from arche.trainer import ErrorGatedTrainer, ReplayBuffer

    t_start = time.perf_counter()
    torch.manual_seed(int(seed))
    suite = build_multidomain_suite(seed=seed, n_train=16, n_eval=8)
    results: list[DomainBenchmarkResult] = []

    for d in tuple(domains):
        spec = suite[d]
        env = NextStateEnv.from_scenario(spec.train_scenarios[0])
        model = _make_next_state_mlp(
            spec.state_keys, tuple(sorted(spec.train_scenarios[0].controls)), spec.train_scenarios
        )
        trainer = ErrorGatedTrainer(
            model, torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=1e-3),
            threshold=0.025, max_grad_norm=1.0, replay_ratio=0.35,
            replay_buffer=ReplayBuffer(capacity=128, seed=seed), replay_batch_size=2,
        )

        def evaluate(scenarios: Sequence[Scenario]) -> float:
            with torch.no_grad():
                return sum(
                    env.step(
                        {k: float(v.item()) for k, v in model(sc.initial_state, sc.controls, sc.dt).items()},
                        controls=sc.controls, dt=sc.dt, state=sc.initial_state,
                    ).error_magnitude
                    for sc in scenarios
                ) / len(scenarios)

        train_before, eval_before = evaluate(spec.train_scenarios), evaluate(spec.eval_scenarios)
        triggered = sum(
            1 for step_idx in range(steps)
            for sc in (spec.train_scenarios[step_idx % len(spec.train_scenarios)],)
            if trainer.step_next_state(env, sc.initial_state, controls=sc.controls, dt=sc.dt).triggered
        )
        results.append(
            DomainBenchmarkResult(
                d, spec.system, train_before, evaluate(spec.train_scenarios),
                eval_before, evaluate(spec.eval_scenarios), triggered, steps,
            )
        )

    return {
        "seed": int(seed), "steps_per_domain": int(steps),
        "elapsed_seconds": time.perf_counter() - t_start,
        "domains": [vars(r) for r in results],
        "mean_eval_before": sum(r.eval_before for r in results) / len(results),
        "mean_eval_after": sum(r.eval_after for r in results) / len(results),
    }
