"""Regression tests for CodeRepairEnv anti-hack contracts, stateless NextStateEnv, and ReplayBuffer isolation.
Inputs: `.arc` programs, `CodeRepairEnv`, `NextStateEnv`, `ReplayBuffer`, `ErrorGatedTrainer`; outputs: assertions."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor, nn

import arche
from arche import (
    CodeRepairEnv,
    CurriculumGenerator,
    ErrorGatedTrainer,
    NextStateEnv,
    ReplayBuffer,
    score_verification,
)
from arche.env.state_scoring import truth_physics_error


def test_code_repair_env_rejects_empty_and_clause_deletion_hacks() -> None:
    task = (
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; assume: L < 1 m; }\n"
        "system S : F { params: L = 5 nm, D = 1e-9 m^2/s; eq: L = L; }\n"
    )
    repaired = task.replace("L = 5 nm", "L = 100 um")
    hacks = [
        "",
        "   // comment only\n",
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; assume: L < 1 m; }\n",  # deleted system
        "field F { L: m; D: m^2/s; regime: D > 0; assume: L < 1 m; }\n"
        "system S : F { params: L = 5 nm, D = 1e-9 m^2/s; eq: L = L; }\n",  # deleted failing regime
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; }\n"
        "system S : F { params: L = 100 um, D = 1e-9 m^2/s; eq: L = L; }\n",  # deleted assume
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; assume: L < 1 m; }\n"
        "system S : F { params: L = 100 um, D = 1e-9 m^2/s; }\n",  # deleted eq
    ]

    env = CodeRepairEnv(max_steps=len(hacks) + 2, threshold=0.05)
    env.reset(task)

    for hack in hacks:
        res = env.step(hack)
        assert res.reward < 0.0 and res.reward != 1.0
        assert res.error_signal.total_error >= 0.8
        assert not res.done and not res.info["solved"]
        assert any("task_contract_violated" in c for c in res.info["consequences"])

    batch = env.step_batch([*hacks, repaired])
    for res in batch[:-1]:
        assert res.reward < 0.0 and not res.info["solved"]
        assert any("task_contract_violated" in c for c in res.info["consequences"])
    assert batch[-1].reward == 1.0 and batch[-1].done and batch[-1].info["solved"]

    # Scenario tasks also enforce preservation of their named target system.
    sc = CurriculumGenerator(seed=0).sample_train(1, kinds=("unit_mismatch",))[0]
    env.reset(sc)
    renamed = sc.source.replace(f"system {sc.system}", "system OtherSys").replace("m/s", "m^2/s")
    res_renamed = env.step(renamed)
    assert res_renamed.reward < 0.0 and not res_renamed.info["solved"]
    assert any("task_contract_violated" in c for c in res_renamed.info["consequences"])


def test_next_state_env_stateless_isolation_and_no_control_double_counting() -> None:
    src = (
        "field F { c: mol/m^3; D: m^2/s; k: 1/m; regime: D > 0; regime: c > 0; }\n"
        "system S : F { params: c = 10 mol/m^3, D = 1e-9 m^2/s, k = 1e4 m^-1; eq: ddt(c) = -D * k^2 * c; }\n"
    )
    env = NextStateEnv.from_source(src, max_steps=2)
    env.reset({"c": 10.0}, {"D": 1e-9, "k": 1e4}, dt=0.5)

    # Mutate episode controls via a stateful step.
    stateful = env.step({"c": 9.5}, controls={"D": 2e-9}, dt=0.25)
    assert env.step_index == 1 and env.controls["D"] == pytest.approx(2e-9)
    saved_state, saved_controls, saved_step = env.state, env.controls, env.step_index

    # Stateless explicit-state calls never mutate `_state`, `_controls`, `_step_index`, or leak stale controls.
    for _ in range(4):
        res = env.step({"c": 10.0}, state={"c": 10.0}, dt=0.5)
        assert not res.done
        assert res.next_observation.controls["D"] == pytest.approx(1e-9)
    assert env.state == saved_state
    assert env.controls == saved_controls
    assert env.step_index == saved_step

    # `differentiable_loss` merges against immutable `_base_controls`, never leaked episode `_controls`.
    expected_base = 10.0 * math.exp(-1e-9 * (1e4**2) * 0.5)
    loss_base = env.differentiable_loss({"c": 10.0}, {"c": torch.tensor(expected_base, dtype=torch.float64)}, dt=0.5)
    assert float(loss_base.item()) < 1e-5

    # Control regime violation (`D < 0`) is counted once (no double-counting across truth and pred).
    truth_bad = env.simulator.step({"c": 10.0}, controls={"D": -1e-9, "k": 1e4}, dt=0.5)
    bad_ctrl = env.step(truth_bad.next_state, controls={"D": -1e-9, "k": 1e4}, dt=0.5, state={"c": 10.0})
    expected_phys = truth_physics_error(truth_bad)
    assert expected_phys > 0.0
    assert bad_ctrl.physics_error == pytest.approx(expected_phys, rel=1e-9)
    assert bad_ctrl.info["prediction_physics_error"] == pytest.approx(0.0, abs=1e-12)
    assert bad_ctrl.info["environment_physics_error"] == pytest.approx(expected_phys, rel=1e-9)


def test_replay_buffer_env_id_collision_prevention_and_prioritized_trainer() -> None:
    src_a = (
        "field FA { x: m; k: 1/s; }\n"
        "system S : FA { params: x = 2 m, k = 0.5 s^-1; eq: ddt(x) = -k * x; }\n"
    )
    src_b = (
        "field FB { y: K; r: 1/s; }\n"
        "system S : FB { params: y = 300 K, r = 0.1 s^-1; eq: ddt(y) = -r * y; }\n"
    )
    env_a = NextStateEnv.from_source(src_a, default_dt=0.5)
    env_b = NextStateEnv.from_source(src_b, default_dt=0.5)
    assert env_a.system.name == env_b.system.name == "S"
    assert env_a.env_id != env_b.env_id

    buf = ReplayBuffer(capacity=32, seed=0)

    class ConstModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

        def forward(self, state: dict[str, float], controls: dict[str, float], dt: float) -> dict[str, Tensor]:
            key = next(iter(state))
            return {key: torch.tensor(state[key], dtype=torch.float64) + self.bias}

    model = ConstModel()
    trainer = ErrorGatedTrainer(
        model,
        torch.optim.SGD(model.parameters(), lr=0.01),
        threshold=0.001,
        replay_ratio=0.5,
        replay_buffer=buf,
        replay_batch_size=2,
        prioritized_replay=True,
    )
    trainer.step_next_state(env_a, {"x": 2.0}, dt=0.5)
    trainer.step_next_state(env_b, {"y": 300.0}, dt=0.5)
    trainer.step_next_state(env_a, {"x": 3.0}, dt=0.5)

    samples_a = buf.sample(10, prioritized=True, env_id=env_a.env_id)
    samples_b = buf.sample(10, prioritized=True, env_id=env_b.env_id)
    assert samples_a and all("x" in t.state and "y" not in t.state for t in samples_a)
    assert samples_b and all("y" in t.state and "x" not in t.state for t in samples_b)

    # Signed RL advantage helper returns negative advantage on faulty code and positive on verified code.
    fault_sig = score_verification(arche.verify("field F { x: m; t: s; } system S : F { params: x = 1 m, t = 1 s; eq: x = t; }"))
    clean_sig = score_verification(arche.verify("field F { x: m; } system S : F { params: x = 1 m; }"))
    assert ErrorGatedTrainer.compute_rl_advantage(fault_sig) < 0.0
    assert ErrorGatedTrainer.compute_rl_advantage(clean_sig) == pytest.approx(1.0)
    assert ErrorGatedTrainer.compute_rl_advantage(fault_sig, baseline=0.5) == pytest.approx(fault_sig.reward - 0.5)
