"""High-signal tests for curriculum generation, stateful RL environments, and error-gated instant GD training.
Inputs: seeded `CurriculumGenerator`, `.arc` sources, small PyTorch models; outputs: assertions on env and trainer invariants."""

from __future__ import annotations

import math
import re
import subprocess
import sys
import time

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
    Scenario,
    UpdateRecord,
    score_verification,
)


def _token_offsets(source: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", source)]


def test_curriculum_disjoint_splits_and_fault_verification() -> None:
    gen_a = CurriculumGenerator(seed=7)
    gen_b = CurriculumGenerator(seed=7)
    train_a = gen_a.sample_train(16)
    train_b = gen_b.sample_train(16)
    eval_a = gen_a.sample_eval(16)
    assert train_a == train_b
    assert all(isinstance(s, Scenario) for s in (*train_a, *eval_a))

    # All four categories appear in both splits.
    assert {s.fault_kind for s in train_a} == {None, "unit_mismatch", "regime_violation", "idealization_violation"}
    assert {s.fault_kind for s in eval_a} == {None, "unit_mismatch", "regime_violation", "idealization_violation"}

    # Disjoint physical parameter ranges AND dimensionless decay D*k^2*dt on valid scenarios across train vs eval.
    valid_train = [s for s in train_a if s.expected_valid]
    valid_eval = [s for s in eval_a if s.expected_valid]
    for param in ("D", "L", "c", "T", "k", "dt"):
        t_vals = [s.metadata["parameters"][param] for s in valid_train]
        e_vals = [s.metadata["parameters"][param] for s in valid_eval]
        assert max(t_vals) < min(e_vals) or max(e_vals) < min(t_vals), f"overlap on {param}"
    t_dimless = [s.controls["D"] * s.controls["k"] ** 2 * s.dt for s in valid_train]
    e_dimless = [s.controls["D"] * s.controls["k"] ** 2 * s.dt for s in valid_eval]
    assert max(t_dimless) < min(e_dimless), f"dimensionless D*k^2*dt overlap: {max(t_dimless)} vs {min(e_dimless)}"

    # Static verification and simulation verdicts align with every scenario's fault_kind.
    for scenario in (*train_a[:8], *eval_a[:4]):
        report = arche.verify(scenario.source)
        signal = score_verification(report)
        if scenario.fault_kind is None:
            assert report["status"] in ("Verified", "Conditional") and report["diagnostics"] == []
            env = NextStateEnv.from_scenario(scenario)
            res = env.step(scenario.initial_state)
            assert res.ground_truth.valid and res.ground_truth.consequences == ()
        elif scenario.fault_kind == "unit_mismatch":
            assert report["status"] == "Rejected" and signal.breakdown["units"] > 0.0
        elif scenario.fault_kind == "regime_violation":
            assert report["status"] == "Rejected" and signal.breakdown["regime"] > 0.0
            env = NextStateEnv.from_scenario(scenario)
            res = env.step(scenario.initial_state)
            assert not res.ground_truth.valid and any(c.startswith("regime_violated") for c in res.consequences)
        elif scenario.fault_kind == "idealization_violation":
            assert report["status"] == "Rejected"
            assert signal.breakdown["idealization"] > 0.0 and signal.breakdown["regime"] == 0.0
            env = NextStateEnv.from_scenario(scenario)
            res = env.step(scenario.initial_state)
            assert any(c.startswith("assumption_violated") for c in res.consequences)


def test_code_repair_env_progression_and_step_batch() -> None:
    unit_bug = (
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; }\n"
        "system S : F { params: L = 100 um, D = 5 m/s; }\n"
    )
    regime_bug = (
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; }\n"
        "system S : F { params: L = 5 nm, D = 6.7e-10 m^2/s; }\n"
    )
    repaired = (
        "field F { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; }\n"
        "system S : F { params: L = 100 um, D = 6.7e-10 m^2/s; }\n"
    )

    env = CodeRepairEnv(max_steps=4, threshold=0.05)
    obs0 = env.reset(unit_bug)
    assert obs0.error_signal.breakdown["units"] > 0.0 and len(obs0.error_signal.span_penalties) > 0

    # Parallel batch evaluation scores all candidates without mutating episode step index.
    batch = env.step_batch([unit_bug, regime_bug, repaired])
    assert env.observation is obs0
    assert batch[0].reward < batch[1].reward < batch[2].reward == 1.0
    assert len(batch[0].info["span_penalties"]) > 0 and batch[2].done

    # Oracle-certified batch evaluation on full FickianDiffusion scenario succeeds.
    valid_diffusion = CurriculumGenerator(seed=0).sample_train(1, valid_only=True)[0].source
    cert_batch = env.step_batch([unit_bug, valid_diffusion], certify_oracles=True)
    assert cert_batch[0].info["certified"] is False
    assert cert_batch[1].info["certified"] is True and cert_batch[1].reward == 1.0

    # Sequential repair episode progresses monotonically from unit -> regime -> solved.
    step1 = env.step(regime_bug)
    assert not step1.done and step1.reward > obs0.error_signal.reward and step1.info["reward_delta"] > 0.0
    step2 = env.step(repaired)
    assert step2.done and step2.reward == 1.0 and step2.error_signal.total_error == 0.0


def test_error_gated_code_tokens_threshold_and_span_focus() -> None:
    clean_src = "field F { x: m; t: s; } system S : F { params: x = 2 m, t = 1 s; }"
    faulty_src = "field F { x: m; t: s; } system S : F { params: x = 2 m, t = 1 s; eq: x = t; }"

    torch.manual_seed(0)
    clean_offsets = _token_offsets(clean_src)
    faulty_offsets = _token_offsets(faulty_src)
    vocab = 16

    # Position-indexed logit table so each token's parameter row directly shows its gradient mass.
    class TokenLogitTable(nn.Module):
        def __init__(self, max_tokens: int, vocab_size: int) -> None:
            super().__init__()
            self.table = nn.Parameter(torch.randn(max_tokens, vocab_size) * 0.2)

        def forward(self, length: int) -> Tensor:
            return self.table[:length]

    model = TokenLogitTable(max_tokens=32, vocab_size=vocab)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    trainer = ErrorGatedTrainer(model, optimizer, threshold=0.1)

    # Below threshold (clean source): no backward/optimizer step, parameters strictly unchanged.
    before_clean = model.table.detach().clone()
    clean_targets = torch.arange(len(clean_offsets)) % vocab
    rec_clean = trainer.step_code_tokens(model(len(clean_offsets)), clean_targets, clean_src, clean_offsets)
    assert isinstance(rec_clean, UpdateRecord)
    assert not rec_clean.triggered and rec_clean.grad_norm == 0.0 and rec_clean.update_scale == 0.0
    assert torch.equal(model.table.detach(), before_clean)

    # Above threshold (unit mismatch): triggers update with gradient focused strictly on offending tokens.
    before_fault = model.table.detach().clone()
    faulty_targets = torch.arange(len(faulty_offsets)) % vocab
    rec_fault = trainer.step_code_tokens(
        model(len(faulty_offsets)),
        faulty_targets,
        faulty_src,
        faulty_offsets,
        baseline_loss_weight=0.0,
    )
    assert rec_fault.triggered and rec_fault.update_scale > 0.0 and rec_fault.grad_norm > 0.0
    assert any("E0002" in c for c in rec_fault.consequences)

    delta = (model.table.detach()[: len(faulty_offsets)] - before_fault[: len(faulty_offsets)]).abs().sum(dim=-1)
    tokens = [faulty_src[s:e] for s, e in faulty_offsets]
    assert delta[tokens.index("field")].item() == 0.0
    assert delta[tokens.index("t;")].item() > 0.0

    # Unicode `µm` source: byte->char conversion focuses gradient strictly on `t`, NOT shifted onto `;`.
    uni_src = "field F { L: m; x: m; t: s; } system S : F { params: L = 100 µm, x = 2 m, t = 1 s; eq: x = t; }"
    uni_offsets = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z_]\w*|\d+|\S", uni_src)]
    uni_texts = [uni_src[s:e] for s, e in uni_offsets]
    uni_model = TokenLogitTable(max_tokens=len(uni_offsets), vocab_size=vocab)
    uni_trainer = ErrorGatedTrainer(uni_model, torch.optim.SGD(uni_model.parameters(), lr=0.5), threshold=0.1)
    before_uni = uni_model.table.detach().clone()
    rec_uni = uni_trainer.step_code_tokens(
        uni_model(len(uni_offsets)),
        torch.arange(len(uni_offsets)) % vocab,
        uni_src,
        uni_offsets,
        baseline_loss_weight=0.0,
    )
    assert rec_uni.triggered
    uni_delta = (uni_model.table.detach() - before_uni).abs().sum(dim=-1)
    t_idx = len(uni_texts) - 1 - uni_texts[::-1].index("t")
    assert uni_delta[t_idx].item() > 0.0 and uni_delta[t_idx + 1].item() == 0.0


def test_end_to_end_next_state_training_and_scale_generalization() -> None:
    start_time = time.perf_counter()
    torch.manual_seed(42)

    gen = CurriculumGenerator(seed=11)
    train_scenarios = gen.sample_train(16, valid_only=True)
    eval_scenarios = gen.sample_eval(12, valid_only=True)
    env = NextStateEnv.from_scenario(train_scenarios[0])

    # Confirm physical consequence detection when a model predicts an unphysical negative concentration.
    bad_step = env.step({"c": -1.0}, controls=train_scenarios[0].controls, dt=train_scenarios[0].dt, state=train_scenarios[0].initial_state)
    assert bad_step.physics_error > 0.0 and any("regime_violated" in c for c in bad_step.consequences)

    class DiffusionMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(nn.Linear(3, 24), nn.Tanh(), nn.Linear(24, 1))

        def forward(self, state: dict[str, float], controls: dict[str, float], dt: float) -> dict[str, Tensor]:
            feats = torch.tensor(
                [
                    (math.log(controls["D"]) + 21.0) / 3.0,
                    (math.log(controls["k"]) - 9.0) / 2.0,
                    math.log(dt),
                ],
                dtype=torch.float32,
            )
            c0 = torch.tensor(state["c"], dtype=torch.float64)
            # Predict multiplicative change relative to c0 from log-scale physical features.
            factor = 1.0 + self.net(feats).squeeze().to(torch.float64)
            return {"c": c0 * factor}

    model = DiffusionMLP()

    def mean_eval_error(scenarios: list[Scenario]) -> float:
        errors: list[float] = []
        with torch.no_grad():
            for sc in scenarios:
                pred = model(sc.initial_state, sc.controls, sc.dt)
                res = env.step({"c": float(pred["c"].item())}, controls=sc.controls, dt=sc.dt, state=sc.initial_state)
                errors.append(res.error_magnitude)
        return sum(errors) / len(errors)

    train_before = mean_eval_error(train_scenarios)
    eval_before = mean_eval_error(eval_scenarios)
    assert train_before > 0.1 and eval_before > 0.2

    optimizer = torch.optim.Adam(model.parameters(), lr=0.04)
    trainer = ErrorGatedTrainer(
        model,
        optimizer,
        threshold=0.015,
        max_grad_norm=1.0,
        replay_ratio=0.25,
        replay_buffer=ReplayBuffer(capacity=128, seed=0),
        replay_batch_size=2,
    )

    records: list[UpdateRecord] = []
    for _ in range(9):
        for sc in train_scenarios:
            records.append(trainer.step_next_state(env, sc.initial_state, controls=sc.controls, dt=sc.dt))

    train_after = mean_eval_error(train_scenarios)
    eval_after = mean_eval_error(eval_scenarios)
    elapsed = time.perf_counter() - start_time

    assert any(r.triggered for r in records)
    assert any(not r.triggered for r in records), "expected error gate to skip updates once error drops below threshold"
    assert len(trainer.replay_buffer) == 128
    assert train_after < train_before * 0.2
    assert eval_after < eval_before * 0.75
    assert elapsed < 4.0, f"end-to-end CPU training took too long: {elapsed:.2f}s"


def test_lazy_torch_import_on_top_level_arche() -> None:
    code = (
        "import sys, arche; "
        "assert 'torch' not in sys.modules; "
        "gen = arche.CurriculumGenerator(seed=0); "
        "sc = gen.sample_train(1, valid_only=True)[0]; "
        "env = arche.NextStateEnv.from_scenario(sc); "
        "env.step(sc.initial_state); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
