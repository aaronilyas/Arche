"""Adversarial soundness regression tests for Prompt 6 cleanup fixes (C1–C4, H1–H5, M1–M3).
Inputs: `MultiDomainCurriculum`, `validate_task`, `matches_expected`, `check_split_leakage`, `load_benchmark_prompts`; outputs: pytest assertions."""

from __future__ import annotations

import dataclasses
import json
import math
import random
import re
from pathlib import Path

import pytest

import arche
from arche.env.contamination import check_split_leakage, load_benchmark_prompts
from arche.env.domains._helpers import split_choice
from arche.env.stem_curriculum import MultiDomainCurriculum
from arche.env.validator import validate_curriculum, validate_task
from arche.env.value_match import matches_expected
from arche.library import STDLIB

_C1_MODEL_IDS = (
    "chem_dilute_solution_model",
    "chem_beer_lambert_cell_model",
    "chem_consecutive_rxn_model",
    "chem_equilibrium_system",
    "chem_repair_temp_regime",
    "bio_mm_enzyme_model",
    "bio_membrane_nernst_model",
    "bio_fick_membrane_flux_model",
    "bio_allometric_model",
    "bio_repair_enzyme_regime",
    "bio_sir_epidemic_model",
    "bio_sis_endemic_model",
    "bio_lotka_volterra_model",
)


def test_c1_c2_locked_models_derive_anticheat_and_no_verbatim_ensures() -> None:
    cur = MultiDomainCurriculum(seed=0)
    rng = random.Random(0)

    # C1: all 13 previously unconstrained chem/bio models lock parameters and reject trivial constant dummies.
    for fid in _C1_MODEL_IDS:
        fam = cur.registry.get(fid)
        task = fam.build(rng, "eval" if fam.eval_only else "train", 0)
        res = validate_task(task, certify_tier2=True, timeout=10.0)
        assert res.passed and res.dummies_passed == 0, f"{fid}: {res.errors}"

    # C2A: 1-step `by: definition` and no-op chain cheats fail with E0017 across `spec { derive ... }`.
    spec = "spec S { derive sq(x: 1) -> 1 ensures: result == x^2; }"
    for cheat in (
        "implements S;\nderive sq(x: 1) -> 1 { step y = x^2 by: definition; conclude y }",
        "implements S;\nderive sq(x: 1) -> 1 { step y = x^2 by: definition; step = y by: algebra; conclude y }",
        "implements S;\nfn sq(x: 1) -> 1 { derive { step y = x^2 by: definition; conclude y } }",
    ):
        rep = arche.verify_against_spec(spec, cheat)
        assert rep["status"] == "Rejected"
        assert any(d["error"]["code"] == "E0017" for d in rep["diagnostics"])

    # C2B: zero `fn_synthesis` or non-derive `bug_repair` families leak verbatim `ensures: result == ...`.
    for fam in cur.registry.all_families():
        t = fam.build(rng, "eval" if fam.eval_only else "train", 0)
        if fam.archetype in ("fn_synthesis", "bug_repair") and "derive " not in t.spec_source:
            m = re.search(r"ensures:\s*([^;]+);", t.spec_source)
            assert not (m and m.group(1).strip().startswith("result ==")), f"verbatim leak in {fam.family_id}: {m.group(1)}"


def test_c3_c4_value_match_edge_cases_and_validator_soundness() -> None:
    # C3: small-magnitude pure relative tolerance, bool/inf/nan rejection, malformed dict safety.
    assert matches_expected({"kind": "Scalar", "value": 1e-21}, 1e-21)
    assert not matches_expected({"kind": "Scalar", "value": 0.0}, 1e-21)
    assert not matches_expected({"kind": "Scalar", "value": -1e-8}, 1e-21)
    assert matches_expected({"kind": "Scalar", "value": 1e-9}, 0.0)
    assert not matches_expected({"kind": "Scalar", "value": True}, 1)
    assert not matches_expected({"kind": "Int", "value": True}, 1)
    assert not matches_expected({"kind": "Scalar", "value": math.inf}, math.inf)
    assert not matches_expected({"kind": "Scalar", "value": math.nan}, math.nan)
    assert not matches_expected({"kind": "Rat", "value": [1, 0]}, 0.0)
    assert not matches_expected({"kind": "Complex", "value": {"re": 1.0}}, complex(1.0, 0.0))
    assert not matches_expected({"kind": "Vector", "value": [True, 2.0]}, [1.0, 2.0])

    # C4: validator escalates system_equations dummies to Tier-2 and deduplicates failures.
    cur = MultiDomainCurriculum(seed=1)
    task = cur.registry.get("bio_sir_epidemic_model").build(random.Random(1), "train", 0)
    bad_ref = dataclasses.replace(task, reference_source=task.dummy_candidates[0])
    mini_fam = dataclasses.replace(
        cur.registry.get("bio_sir_epidemic_model"),
        builder=lambda r, s, i: dataclasses.replace(bad_ref, task_id=f"bio_sir_epidemic_model__{s}_{i:05d}", split=s),
    )
    mini_cur = MultiDomainCurriculum(seed=1, families=(mini_fam,))
    rep = validate_curriculum(mini_cur, seed=1, per_family=1, certify_tier2=False, tier2_sample=2)
    assert len(rep.failures) == 2 == len({f.task_id for f in rep.failures})
    assert rep.tier2_checked == 2 and rep.tier2_passed == 0


def test_h1_h2_h3_h4_anti_dummy_codata_r_and_contamination(tmp_path: Path) -> None:
    cur = MultiDomainCurriculum(seed=0)
    # H1: anti-dummy collision immunity across 15 seeds for beta-binomial and RLC resonance.
    for fid in ("stat_beta_binomial_model", "eng_circ_rlc_resonance_model"):
        fam = cur.registry.get(fid)
        for seed in range(15):
            sp = "eval" if fam.eval_only else ("train" if seed % 2 == 0 else "eval")
            res = validate_task(fam.build(random.Random(seed), sp, seed), certify_tier2=True, timeout=10.0)
            assert res.passed and res.dummies_passed == 0, f"{fid} seed={seed}: {res.errors}"

    # H2: built-in `R` used (no truncated 8.314462618 literal).
    for fid in ("chem_arrhenius_rate_fn", "chem_repair_arrhenius_sign", "chem_gibbs_quotient_fn"):
        fam = cur.registry.get(fid)
        t = fam.build(random.Random(0), "eval" if fam.eval_only else "train", 0)
        assert "8.314462618" not in t.spec_source and "8.314462618" not in t.reference_source

    # H4: split_choice disjointness + contamination hardening + check_split_leakage checks.
    with pytest.raises(ValueError, match="disjoint"):
        split_choice(random.Random(0), "train", (1, 2), (2, 3))
    with pytest.raises(ValueError, match="no .jsonl"):
        load_benchmark_prompts(tmp_path)
    with pytest.raises(ValueError, match="bare str"):
        load_benchmark_prompts({"bad": "not a list"})
    bad_file = tmp_path / "broken.jsonl"
    bad_file.write_text('{"prompt": "ok"}\n{broken\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError, match=r"broken\.jsonl:2"):
        load_benchmark_prompts(bad_file)

    t_tr = cur.registry.get("chem_molarity_conc").build(random.Random(0), "train", 0)
    t_ev = dataclasses.replace(
        t_tr, task_id="chem_molarity_conc__eval_00000", split="eval", prompt="different prompt",
        metadata={"parameters": {k: float(v) for k, v in t_tr.metadata["parameters"].items()}},
    )
    leak = check_split_leakage([t_tr], [t_ev])
    assert not leak.clean and leak.overlapping_family_params and leak.overlapping_specs and leak.overlapping_ood_ranges


def test_h5_m2_m3_strict_filtering_cursor_determinism_and_units() -> None:
    cur = MultiDomainCurriculum(seed=42)

    # H5: strict validation of split, eval_mode, bare strings, unknown values, and difficulty 1..5 train coverage.
    with pytest.raises(ValueError):
        cur.registry.filter(split="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cur.registry.filter(split="train", eval_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cur.registry.filter(split="train", domains="physics")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cur.registry.filter(split="train", domains=("astrology",))
    with pytest.raises(ValueError):
        cur.registry.filter(split="train", difficulties=(True,))
    for d in range(1, 6):
        assert len(cur.registry.filter(split="train", difficulties=(d,))) >= 4, f"difficulty {d} under-covered"

    # M2: cached per-pool ordering & cursors -> 10x sample_train(1) == sample_train(10).
    c_a, c_b = MultiDomainCurriculum(seed=99), MultiDomainCurriculum(seed=99)
    assert [c_a.sample_train(1)[0] for _ in range(10)] == c_b.sample_train(10)

    # M3: damping c_d in ddt(v), N*m bending moment, rad/s angular frequency, negative base in pow_mod.
    rng = random.Random(0)
    osc = cur.registry.get("phys_mech_damped_oscillator_model").build(rng, "train", 0)
    assert "c_d * v" in osc.spec_source
    beam = cur.registry.get("eng_stat_beam_equilibrium_model").build(rng, "train", 0)
    assert "m_max: N*m;" in beam.spec_source
    sho = cur.registry.get("phys_mech_harmonic_ode").build(rng, "train", 0)
    assert "omega: rad/s" in sho.spec_source
    alg_src = (STDLIB / "cs" / "algorithms.arc").read_text(encoding="utf-8")
    out = arche.run(alg_src, "pow_mod", {"base": -3, "exp_n": 5, "mod_m": 7})
    assert out["diagnostics"] == [] and out["value"]["value"] == pow(-3, 5, 7)
