"""Population growth proofs, Hardy-Weinberg genetics, logistic ODE stepping, and derive repairs.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "biology", "population_epidemiology"


def _rk4_logistic(n0: float, r_g: float, k_cap: float, dt: float, steps: int) -> float:
    y = n0
    for _ in range(steps):
        k1 = r_g * y * (1.0 - y / k_cap)
        y2 = y + 0.5 * dt * k1
        k2 = r_g * y2 * (1.0 - y2 / k_cap)
        y3 = y + 0.5 * dt * k2
        k3 = r_g * y3 * (1.0 - y3 / k_cap)
        y4 = y + dt * k3
        k4 = r_g * y4 * (1.0 - y4 / k_cap)
        y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def _logistic_inflection_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    r_val = split_uniform(rng, split, (0.1, 0.6), (0.8, 2.0), decimals=2)
    k_val = split_uniform(rng, split, (100.0, 500.0), (600.0, 1500.0), decimals=0)
    exp = r_val * k_val / 4.0
    spec = (
        f"spec LogisticPeakSpec {{\n"
        f"    derive max_growth_rate(K_cap: 1) -> s^-1\n"
        f"        requires: K_cap > 0\n"
        f"        ensures: result == {fmt(r_val)} s^-1 * K_cap / 4;\n"
        f"    property: abs(max_growth_rate({fmt(k_val)}) - {fmt(exp, 9)} s^-1) < {fmt(max(1e-4, 1e-4 * exp), 4)} s^-1;\n"
        f"}}\n"
    )
    ref = (
        f"implements LogisticPeakSpec;\n"
        f"derive max_growth_rate(K_cap: 1) -> s^-1\n"
        f"    requires: K_cap > 0\n"
        f"    ensures: result == {fmt(r_val)} s^-1 * K_cap / 4\n"
        f"{{\n"
        f"    step N_inf = K_cap / 2 by: definition;\n"
        f"    step rate = {fmt(r_val)} s^-1 * N_inf * (1 - N_inf / K_cap) by: definition;\n"
        f"    step = {fmt(r_val)} s^-1 * K_cap / 4 by: algebra;\n"
        f"    conclude rate\n"
        f"}}\n"
    )
    d1 = ref.replace("K_cap / 4", "K_cap / 2")
    d2 = (
        f"implements LogisticPeakSpec;\n"
        f"derive max_growth_rate(K_cap: 1) -> s^-1 requires: K_cap > 0 {{\n"
        f"    step rate = {fmt(r_val)} s^-1 * K_cap / 4 by: definition;\n    conclude rate\n}}\n"
    )
    return make_task(
        family_id="bio_logistic_inflection_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Prove via `derive max_growth_rate` that logistic growth (`r = {fmt(r_val)} s^-1`, probe `K_cap = {fmt(k_val)}`) at `N = K/2` equals `r * K / 4`.",
        spec_source=spec, reference_source=ref, entry_fn="max_growth_rate",
        sample_inputs={"K_cap": k_val}, expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"r_grow": r_val, "K_cap": k_val},
    )


def _doubling_time_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    fold = split_int(rng, split, (2, 7), (8, 18))
    r_val = split_uniform(rng, split, (0.05, 0.4), (0.5, 1.5), decimals=2)
    exp = math.log(fold) / r_val
    spec = (
        f"spec FoldTimeSpec {{\n"
        f"    derive fold_time(r_grow: s^-1) -> s\n"
        f"        requires: r_grow > 0 s^-1\n"
        f"        ensures: result == ln({fold}) / r_grow;\n"
        f"    property: abs(fold_time({fmt(r_val)} s^-1) - {fmt(exp, 9)} s) < {fmt(max(1e-4, 1e-4 * exp), 4)} s;\n"
        f"}}\n"
    )
    ref = (
        f"implements FoldTimeSpec;\n"
        f"derive fold_time(r_grow: s^-1) -> s\n"
        f"    requires: r_grow > 0 s^-1\n"
        f"    ensures: result == ln({fold}) / r_grow\n"
        f"{{\n"
        f"    step t_fold = ln({fold}) / r_grow by: definition;\n"
        f"    step exp(r_grow * t_fold) == {fold} by: algebra;\n"
        f"    conclude t_fold\n"
        f"}}\n"
    )
    d1 = ref.replace(f"ln({fold})", f"ln({fold + 1})")
    d2 = (
        f"implements FoldTimeSpec;\n"
        f"derive fold_time(r_grow: s^-1) -> s requires: r_grow > 0 s^-1 {{\n"
        f"    step t_fold = ln({fold}) / r_grow by: definition;\n    conclude t_fold\n}}\n"
    )
    return make_task(
        family_id="bio_doubling_time_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Derive {fold}-fold exponential growth time `ln({fold}) / r_grow` (probe `r_grow = {fmt(r_val)} s^-1`) verifying `exp(r_grow * t_fold) == {fold}`.",
        spec_source=spec, reference_source=ref, entry_fn="fold_time",
        sample_inputs={"r_grow": qty(r_val, "s^-1")}, expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"fold": fold, "r_grow": r_val},
    )


def _hardy_weinberg_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    n_pop = split_int(rng, split, (200, 800), (1200, 4000))
    p_f = split_uniform(rng, split, (0.15, 0.45), (0.55, 0.85), decimals=2)
    exp = n_pop * 2.0 * p_f * (1.0 - p_f)
    spec = (
        f"spec HardyWeinbergSpec {{\n"
        f"    fn expected_hets(p_freq: 1) -> 1\n"
        f"        requires: p_freq >= 0, p_freq <= 1\n"
        f"        ensures: result + {n_pop} * p_freq^2 + {n_pop} * (1 - p_freq)^2 == {n_pop};\n"
        f"    property: abs(expected_hets({fmt(p_f)}) - {fmt(exp, 9)}) < 1e-3;\n"
        f"}}\n"
    )
    ref = f"implements HardyWeinbergSpec;\nfn expected_hets(p_freq: 1) -> 1 {{ {n_pop} * 2 * p_freq * (1 - p_freq) }}\n"
    d1 = f"implements HardyWeinbergSpec;\nfn expected_hets(p_freq: 1) -> 1 {{ {n_pop} * p_freq^2 }}\n"
    d2 = f"implements HardyWeinbergSpec;\nfn expected_hets(p_freq: 1) -> 1 {{ {n_pop} * p_freq * (1 - p_freq) }}\n"
    return make_task(
        family_id="bio_hardy_weinberg_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=1,
        prompt=f"Implement `fn expected_hets(p_freq: 1) -> 1` returning Hardy-Weinberg heterozygotes in a population of {n_pop} (probe `p_freq = {fmt(p_f)}`).",
        spec_source=spec, reference_source=ref, entry_fn="expected_hets",
        sample_inputs={"p_freq": p_f}, expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"n_pop": n_pop, "p_freq": p_f},
    )


def _logistic_ode_step(rng: random.Random, split: Split, idx: int) -> SpecTask:
    r_g = split_uniform(rng, split, (0.2, 0.6), (0.8, 1.5), decimals=2)
    k_cap = split_uniform(rng, split, (80.0, 200.0), (300.0, 600.0), decimals=0)
    n1, n2 = round(k_cap * 0.2, 2), round(k_cap * 0.4, 2)
    y1, y2 = _rk4_logistic(n1, r_g, k_cap, 0.05, 20), _rk4_logistic(n2, r_g, k_cap, 0.05, 30)
    spec = (
        f"spec LogisticOdeSpec {{\n"
        f"    fn step_logistic(n0: 1, dt: s, steps: int) -> 1;\n"
        f"    property: abs(step_logistic({fmt(n1)}, 0.05 s, 20) - {fmt(y1, 7)}) < 1e-3;\n"
        f"    property: abs(step_logistic({fmt(n2)}, 0.05 s, 30) - {fmt(y2, 7)}) < 1e-3;\n"
        f"    property: step_logistic({fmt(n1)}, 0.05 s, 0) == {fmt(n1)};\n"
        f"}}\n"
    )
    ref = (
        f"implements LogisticOdeSpec;\n"
        f"fn step_logistic(n0: 1, dt: s, steps: int) -> 1 {{\n"
        f"    ode_step(|t: s, n_v: 1| -> s^-1 {{ {fmt(r_g)} s^-1 * n_v * (1 - n_v / {fmt(k_cap)}) }}, n0, 0 s, dt, steps)\n"
        f"}}\n"
    )
    d1 = ref.replace(f"{fmt(r_g)} s^-1", f"-{fmt(r_g)} s^-1")
    d2 = "implements LogisticOdeSpec;\nfn step_logistic(n0: 1, dt: s, steps: int) -> 1 { n0 }\n"
    return make_task(
        family_id="bio_logistic_ode_step", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Use `ode_step` in `fn step_logistic` to integrate Verhulst growth (`r = {fmt(r_g)} s^-1`, `K = {fmt(k_cap)}`, `n1 = {fmt(n1)}`).",
        spec_source=spec, reference_source=ref, entry_fn="step_logistic",
        sample_inputs={"n0": n1, "dt": qty(0.05, "s"), "steps": 20},
        expected_output=y1, dummy_candidates=(d1, d2), parameters={"r_grow": r_g, "K_cap": k_cap, "n1": n1, "n2": n2},
    )


def _repair_doubling_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    mult = split_int(rng, split, (2, 8), (9, 18))
    r_val = split_uniform(rng, split, (0.05, 0.4), (0.6, 1.5), decimals=2)
    exp = mult * math.log(2.0) / r_val
    spec = (
        f"spec FixDoubleDeriveSpec {{\n"
        f"    derive n_doublings(r_grow: s^-1) -> s\n"
        f"        requires: r_grow > 0 s^-1\n"
        f"        ensures: result == {mult} * ln(2) / r_grow;\n"
        f"    property: abs(n_doublings({fmt(r_val)} s^-1) - {fmt(exp, 9)} s) < {fmt(max(1e-4, 1e-4 * exp), 4)} s;\n"
        f"}}\n"
    )
    ref = (
        f"implements FixDoubleDeriveSpec;\n"
        f"derive n_doublings(r_grow: s^-1) -> s\n"
        f"    requires: r_grow > 0 s^-1\n"
        f"    ensures: result == {mult} * ln(2) / r_grow\n"
        f"{{\n"
        f"    step td = ln(2) / r_grow by: definition;\n"
        f"    step tot = {mult} * td by: algebra;\n"
        f"    step = {mult} * ln(2) / r_grow by: algebra;\n"
        f"    conclude tot\n"
        f"}}\n"
    )
    starter = ref.replace(f"step = {mult} * ln(2) / r_grow by: algebra;", f"step = {mult + 1} * ln(2) / r_grow by: algebra;")
    d1 = (
        f"implements FixDoubleDeriveSpec;\n"
        f"derive n_doublings(r_grow: s^-1) -> s requires: r_grow > 0 s^-1 {{\n"
        f"    step tot = {mult} * ln(2) / r_grow by: definition;\n    conclude tot\n}}\n"
    )
    return make_task(
        family_id="bio_repair_doubling_derive", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Fix the faulty algebra step in `derive n_doublings` for {mult} population doublings (probe `r_grow = {fmt(r_val)} s^-1`) under `spec FixDoubleDeriveSpec`.",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="n_doublings",
        sample_inputs={"r_grow": qty(r_val, "s^-1")}, expected_output=exp,
        dummy_candidates=(d1,), parameters={"mult": mult, "r_grow": r_val},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("bio_logistic_inflection_derive", _DOM, _SUB, "derive_proof", 2, _logistic_inflection_derive),
    make_family("bio_doubling_time_derive", _DOM, _SUB, "derive_proof", 2, _doubling_time_derive, eval_only=True),
    make_family("bio_hardy_weinberg_fn", _DOM, _SUB, "fn_synthesis", 1, _hardy_weinberg_fn),
    make_family("bio_logistic_ode_step", _DOM, _SUB, "fn_synthesis", 3, _logistic_ode_step, eval_only=True),
    make_family("bio_repair_doubling_derive", _DOM, _SUB, "bug_repair", 3, _repair_doubling_derive),
)
