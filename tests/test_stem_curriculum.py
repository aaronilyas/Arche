"""High-signal tests for Arche's multi-domain STEM stdlib, 200+ family RLVR curriculum, validator, and contamination checks.
Inputs: `MultiDomainCurriculum`, `STDLIB`, `validate_curriculum`, `check_benchmark_contamination`; outputs: pytest assertions."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

import arche
from arche import (
    ARCHETYPES,
    CodeRepairEnv,
    CurriculumGenerator,
    MultiDomainCurriculum,
    check_benchmark_contamination,
    check_split_leakage,
    validate_curriculum,
    validate_task,
)
from arche.library import STDLIB

_LEGACY_CONDITIONAL_STDLIB = {
    "engineering/circuits.arc",
    "physics/diffusion.arc",
    "physics/fluids.arc",
    "physics/thermodynamics.arc",
}


def test_curriculum_structure_determinism_and_stdlib_verified() -> None:
    cur = MultiDomainCurriculum(seed=7)
    summary = cur.summary()
    assert summary["total_families"] >= 200
    assert len(cur.domains) >= 8
    for arch in ARCHETYPES:
        assert summary["by_archetype"][arch] >= 25, f"{arch}: {summary['by_archetype']}"
    for dom, count in summary["by_domain"].items():
        held = summary["heldout_by_domain"].get(dom, 0)
        assert held / count >= 0.20, f"domain {dom} held-out ratio {held}/{count} < 20%"

    # Deterministic sampling and eval_mode filtering.
    cur_a, cur_b = MultiDomainCurriculum(seed=11), MultiDomainCurriculum(seed=11)
    assert cur_a.sample_train(16) == cur_b.sample_train(16)
    assert cur_a.sample_eval(16, eval_mode="heldout_families") == cur_b.sample_eval(16, eval_mode="heldout_families")

    held_tasks = cur.sample_eval(24, eval_mode="heldout_families")
    ood_tasks = cur.sample_eval(24, eval_mode="ood_params")
    assert all(t.family_id in cur.heldout_family_ids for t in held_tasks)
    assert all(t.family_id not in cur.heldout_family_ids for t in ood_tasks)

    math_derives = cur.sample_train(8, domains=("mathematics",), archetypes=("derive_proof",))
    assert all(t.domain == "mathematics" and t.archetype == "derive_proof" for t in math_derives)

    # Every new stdlib module verifies cleanly as `Verified` with zero diagnostics.
    arc_files = sorted(STDLIB.rglob("*.arc"))
    assert len(arc_files) >= 18
    for path in arc_files:
        rel = path.relative_to(STDLIB).as_posix()
        rep = arche.verify(path.read_text(encoding="utf-8"))
        assert rep["diagnostics"] == [], f"{rel}: {rep['diagnostics']}"
        if rel not in _LEGACY_CONDITIONAL_STDLIB:
            assert rep["status"] == "Verified", f"{rel}: {rep['status']}"


def test_all_families_reference_runtime_and_zero_dummy_pass() -> None:
    cur = MultiDomainCurriculum(seed=0)
    report = validate_curriculum(cur, seed=0, per_family=1, certify_tier2=False, tier2_sample=40, timeout=10.0)
    assert report.families_checked == cur.family_count() >= 200
    assert report.reference_pass_rate == pytest.approx(1.0), report.failures[:5]
    assert report.runtime_passed == report.total_tasks, report.failures[:5]
    assert report.dummies_checked >= report.total_tasks
    assert report.dummies_passed == 0, report.failures[:5]
    assert report.tier2_checked == 40 and report.tier2_passed == 40, report.failures[:5]
    assert report.passed is True


def test_scale_uniqueness_split_leakage_and_benchmark_contamination() -> None:
    cur = MultiDomainCurriculum(seed=123)
    train_tasks = cur.sample_train(4500)
    eval_heldout = cur.sample_eval(750, eval_mode="heldout_families")
    eval_ood = cur.sample_eval(750, eval_mode="ood_params")
    eval_tasks = eval_heldout + eval_ood
    all_tasks = train_tasks + eval_tasks

    unique_prompts = {t.prompt for t in all_tasks}
    unique_param_keys = {
        (t.family_id, json.dumps(t.metadata.get("parameters", {}), sort_keys=True, default=str))
        for t in all_tasks
    }
    assert len(unique_prompts) >= 5880, f"only {len(unique_prompts)}/6000 unique prompts (< 98%)"
    assert len(unique_param_keys) >= 5880, f"only {len(unique_param_keys)}/6000 unique param instances (< 98%)"

    leak = check_split_leakage(train_tasks, eval_tasks, heldout_family_ids=cur.heldout_family_ids)
    assert leak.clean is True, leak

    # Synthetic benchmark check detects injected overlap and passes clean prompts.
    sample_prompts = [t.prompt for t in all_tasks[:250]]
    bundled_fixture = {
        "synth_history": ["Completely unrelated history trivia sentence about Roman aqueducts."],
        "synth_lit": ["Discuss the thematic symbolism of maritime voyages in nineteenth-century novels."],
    }
    clean_rep = check_benchmark_contamination(sample_prompts, bundled_fixture)
    assert clean_rep.clean is True

    injected = check_benchmark_contamination(sample_prompts, {"synth": [sample_prompts[0]]})
    assert injected.clean is False and len(injected.exact_matches) == 1

    env_bench = os.environ.get("ARCHE_BENCHMARK_DIR")
    if env_bench and Path(env_bench).is_dir():
        disk_rep = check_benchmark_contamination([t.prompt for t in all_tasks], Path(env_bench))
        assert disk_rep.clean is True, disk_rep


def test_validator_boundary_failures_and_anti_dummy_detection() -> None:
    cur = MultiDomainCurriculum(seed=3)
    task = cur.sample_train(1, domains=("physics",), archetypes=("fn_synthesis",))[0]
    assert validate_task(task).passed is True

    # Broken reference fails validation.
    bad_ref = dataclasses.replace(task, reference_source=task.dummy_candidates[0])
    bad_ref_res = validate_task(bad_ref)
    assert not bad_ref_res.passed and not bad_ref_res.reference_passed

    # Wrong expected_output fails runtime validation.
    if task.entry_fn is not None and isinstance(task.expected_output, (int, float)):
        bad_exp = dataclasses.replace(task, expected_output=float(task.expected_output) + 1e6 + 99.0)
        bad_exp_res = validate_task(bad_exp)
        assert not bad_exp_res.passed and not bad_exp_res.runtime_passed

    # Passing dummy candidate triggers the anti-dummy soundness gate.
    leaky_dummy = dataclasses.replace(task, dummy_candidates=(task.reference_source,))
    leaky_res = validate_task(leaky_dummy)
    assert not leaky_res.passed and leaky_res.dummies_passed == 1

    # Split leakage detector catches held-out family leaked into train.
    held = cur.sample_eval(1, eval_mode="heldout_families")
    leak_rep = check_split_leakage(held, held, heldout_family_ids=cur.heldout_family_ids)
    assert not leak_rep.clean and leak_rep.leaked_heldout_families


def test_code_repair_env_integrates_with_spec_tasks_and_legacy_curriculum_intact() -> None:
    cur = MultiDomainCurriculum(seed=5)
    bug_task = cur.sample_train(1, archetypes=("bug_repair",))[0]
    assert bug_task.starter_source is not None

    env = CodeRepairEnv(max_steps=4, threshold=0.05)
    init_obs = env.reset(bug_task.starter_source, spec_source=bug_task.spec_source)
    assert init_obs.report["status"] == "Rejected" and init_obs.error_signal.reward < 0.0

    win = env.step(bug_task.reference_source, certify_oracles=True)
    assert win.done is True and win.info["solved"] is True and win.reward == pytest.approx(1.0)

    # Legacy CurriculumGenerator remains 100% backward-compatible.
    legacy = CurriculumGenerator(seed=0)
    tr, ev = legacy.sample_train(4), legacy.sample_eval(4)
    assert len(tr) == 4 and len(ev) == 4 and tr[0].source != ev[0].source
