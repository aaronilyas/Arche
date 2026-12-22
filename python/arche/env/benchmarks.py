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

BENCHMARK_DOMAINS: tuple[str, ...] = ("diffusion", "thermodynamics", "circuits")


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
    b = (
        {"D": (3e-10, 9e-10), "k": (8e3, 2e4), "c": (2.0, 10.0), "dt": (0.2, 1.0)}
        if split == "train"
        else {"D": (1.2e-9, 3.5e-9), "k": (3e3, 7e3), "c": (12.0, 30.0), "dt": (1.2, 3.0)}
    )
    return tuple(
        _scenario(
            "diffusion", split, i, src, "GlucoseInWater", {"c": rng.uniform(*b["c"])},
            {"D": d_val, "k": k_val, "L": 1e-4, "T": 298.15}, rng.uniform(*b["dt"]), rate=d_val * k_val**2,
        )
        for i in range(n)
        for d_val, k_val in ((_log_uniform(rng, *b["D"]), _log_uniform(rng, *b["k"])),)
    )


def _sample_thermodynamics(rng: random.Random, split: str, n: int, src: str) -> tuple[Scenario, ...]:
    b = (
        {"T": (320.0, 390.0), "T_env": (285.0, 305.0), "alpha": (0.02, 0.08), "dt": (0.5, 2.5)}
        if split == "train"
        else {"T": (400.0, 520.0), "T_env": (310.0, 340.0), "alpha": (0.10, 0.25), "dt": (3.0, 6.0)}
    )
    return tuple(
        _scenario(
            "thermodynamics", split, i, src, "NewtonCooling", {"T": rng.uniform(*b["T"])},
            {"T_env": rng.uniform(*b["T_env"]), "alpha": alpha, "C_th": 20.786, "n_mol": 1.0, "V": 0.05},
            rng.uniform(*b["dt"]), rate=alpha,
        )
        for i in range(n)
        for alpha in (_log_uniform(rng, *b["alpha"]),)
    )


def _sample_circuits(rng: random.Random, split: str, n: int, src: str) -> tuple[Scenario, ...]:
    b = (
        {"V": (2.0, 12.0), "R": (500.0, 2000.0), "C": (5e-6, 20e-6), "dt": (1e-3, 5e-3)}
        if split == "train"
        else {"V": (15.0, 45.0), "R": (2500.0, 8000.0), "C": (25e-6, 80e-6), "dt": (8e-3, 25e-3)}
    )
    return tuple(
        _scenario(
            "circuits", split, i, src, "RCDischarge", {"V_cap": rng.uniform(*b["V"])},
            {"R": r_val, "C": c_val}, rng.uniform(*b["dt"]), rate=1.0 / (r_val * c_val),
        )
        for i in range(n)
        for r_val, c_val in ((_log_uniform(rng, *b["R"]), _log_uniform(rng, *b["C"])),)
    )


def _sample_mechanics(rng: random.Random, split: str, n: int, src: str) -> tuple[Scenario, ...]:
    b = (
        {"x": (0.1, 0.4), "v": (-0.3, 0.3), "m": (1.0, 3.0), "k": (10.0, 24.0), "c": (0.2, 0.8), "dt": (0.02, 0.05)}
        if split == "train"
        else {"x": (0.5, 1.0), "v": (0.4, 1.2), "m": (3.5, 6.0), "k": (26.0, 48.0), "c": (0.9, 2.0), "dt": (0.06, 0.10)}
    )
    return tuple(
        _scenario(
            "mechanics", split, i, src, "DampedOscillator",
            {"x": rng.uniform(*b["x"]), "v": rng.uniform(*b["v"])},
            {"m": rng.uniform(*b["m"]), "k_spring": rng.uniform(*b["k"]), "c_damp": rng.uniform(*b["c"])},
            rng.uniform(*b["dt"]),
        )
        for i in range(n)
    )


def build_multidomain_suite(
    seed: int = 0,
    n_train: int = 12,
    n_eval: int = 8,
) -> dict[str, DomainBenchmarkSpec]:
    """Builds deterministic train and disjoint held-out eval benchmark suites from `stdlib/` modules."""
    rng_train = random.Random(int(seed) * 2 + 1)
    rng_eval = random.Random(int(seed) * 2 + 2)
    configs = (
        ("diffusion", "physics/diffusion.arc", "GlucoseInWater", ("c",), _sample_diffusion),
        ("thermodynamics", "physics/thermodynamics.arc", "NewtonCooling", ("T",), _sample_thermodynamics),
        ("circuits", "engineering/circuits.arc", "RCDischarge", ("V_cap",), _sample_circuits),
        ("mechanics", "physics/mechanics.arc", "DampedOscillator", ("x", "v"), _sample_mechanics),
    )
    suite: dict[str, DomainBenchmarkSpec] = {}
    for domain, relpath, system, state_keys, sampler in configs:
        src = _read_stdlib(relpath)
        suite[domain] = DomainBenchmarkSpec(
            domain=domain,
            stdlib_relpath=relpath,
            system=system,
            state_keys=state_keys,
            train_scenarios=sampler(rng_train, "train", n_train, src),
            eval_scenarios=sampler(rng_eval, "eval", n_eval, src),
        )
    return suite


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


def run_multidomain_benchmark(
    steps: int = 40,
    seed: int = 0,
    domains: Sequence[str] = BENCHMARK_DOMAINS,
) -> dict[str, Any]:
    """Trains one shared PyTorch relaxation model via `ErrorGatedTrainer` across multiple physics domains."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    unknown = set(domains) - set(BENCHMARK_DOMAINS)
    if unknown:
        raise ValueError(f"unsupported benchmark domains {sorted(unknown)}; expected subset of {BENCHMARK_DOMAINS}")

    import torch
    from torch import Tensor, nn

    from arche.trainer import ErrorGatedTrainer, ReplayBuffer

    t_start = time.perf_counter()
    torch.manual_seed(int(seed))
    suite = build_multidomain_suite(seed=seed, n_train=12, n_eval=8)
    active = tuple(domains)
    envs = {name: NextStateEnv.from_scenario(suite[name].train_scenarios[0]) for name in active}

    class SharedRelaxationNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2, 24), nn.Tanh(), nn.Linear(24, 1))
            nn.init.constant_(self.net[-1].bias, 0.35)

        def forward(
            self, state: Mapping[str, float], controls: Mapping[str, float], dt: float
        ) -> dict[str, Tensor]:
            if "c" in state:
                key, y0, y_eq, rate = "c", state["c"], 0.0, controls["D"] * controls["k"] ** 2
            elif "T" in state:
                key, y0, y_eq, rate = "T", state["T"], controls["T_env"], controls["alpha"]
            else:
                key, y0, y_eq, rate = "V_cap", state["V_cap"], 0.0, 1.0 / (controls["R"] * controls["C"])
            x_dimless = max(rate * dt, 1e-12)
            feats = torch.tensor(
                [(math.log(x_dimless) + 2.0) / 2.0, min(x_dimless, 5.0) / 5.0],
                dtype=torch.float32,
            )
            delta = self.net(feats).squeeze().to(torch.float64)
            return {key: torch.tensor(y_eq, dtype=torch.float64) + (y0 - y_eq) * (1.0 + delta)}

    model = SharedRelaxationNet()
    trainer = ErrorGatedTrainer(
        model,
        torch.optim.Adam(model.parameters(), lr=0.05),
        threshold=0.01,
        max_grad_norm=1.0,
        replay_ratio=0.25,
        replay_buffer=ReplayBuffer(capacity=256, seed=seed),
        replay_batch_size=4,
    )

    def evaluate(domain: str, scenarios: Sequence[Scenario]) -> float:
        env = envs[domain]
        with torch.no_grad():
            errs = [
                env.step(
                    {k: float(v.item()) for k, v in model(sc.initial_state, sc.controls, sc.dt).items()},
                    controls=sc.controls,
                    dt=sc.dt,
                    state=sc.initial_state,
                ).error_magnitude
                for sc in scenarios
            ]
        return sum(errs) / len(errs)

    before = {d: (evaluate(d, suite[d].train_scenarios), evaluate(d, suite[d].eval_scenarios)) for d in active}
    triggered = {d: 0 for d in active}
    for step_idx in range(steps):
        for d in active:
            sc = suite[d].train_scenarios[step_idx % len(suite[d].train_scenarios)]
            if trainer.step_next_state(envs[d], sc.initial_state, controls=sc.controls, dt=sc.dt).triggered:
                triggered[d] += 1

    results = [
        DomainBenchmarkResult(
            domain=d,
            system=suite[d].system,
            train_before=before[d][0],
            train_after=evaluate(d, suite[d].train_scenarios),
            eval_before=before[d][1],
            eval_after=evaluate(d, suite[d].eval_scenarios),
            updates_triggered=triggered[d],
            total_steps=steps,
        )
        for d in active
    ]
    return {
        "seed": int(seed),
        "steps_per_domain": int(steps),
        "elapsed_seconds": time.perf_counter() - t_start,
        "domains": [vars(r) for r in results],
        "mean_eval_before": sum(r.eval_before for r in results) / len(results),
        "mean_eval_after": sum(r.eval_after for r in results) / len(results),
    }
