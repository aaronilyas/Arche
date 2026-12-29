"""Compartmental SIR/SIS epidemiology, Lotka-Volterra predator-prey models, and ODE sign repairs.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "biology", "population_epidemiology"


def _sir_epidemic_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    beta = split_uniform(rng, split, (0.3, 0.7), (0.9, 1.8), decimals=2)
    gamma = split_uniform(rng, split, (0.1, 0.25), (0.3, 0.6), decimals=2)
    i0 = split_uniform(rng, split, (0.05, 0.15), (0.18, 0.35), decimals=2)
    s0 = round(1.0 - i0, 2)
    r0_max = round((beta / gamma) + 2.0, 1)
    fld = (
        f"field SIRField {{\n"
        f"    S_frac: 1; I_frac: 1; R_frac: 1; beta_rate: s^-1; gamma_rate: s^-1; R0: 1;\n"
        f"    regime: S_frac >= 0; regime: I_frac >= 0; regime: R_frac >= 0; regime: beta_rate > 0; regime: gamma_rate > 0;\n"
        f"    assume: R0 < {fmt(r0_max)};\n"
        f"}}\n"
    )
    base_p = f"S_frac = {fmt(s0)}, I_frac = {fmt(i0)}, R_frac = 0.0, beta_rate = {fmt(beta)} s^-1, gamma_rate = {fmt(gamma)} s^-1"
    spec = (
        f"spec SIRModelSpec {{\n{fld}"
        f"    system Outbreak : SIRField {{\n"
        f"        params: {base_p};\n"
        f"        eq: R0 * gamma_rate = beta_rate;\n"
        f"        eq: ddt(S_frac) = -beta_rate * S_frac * I_frac;\n"
        f"        eq: ddt(I_frac) = beta_rate * S_frac * I_frac - gamma_rate * I_frac;\n"
        f"        eq: ddt(R_frac) = gamma_rate * I_frac;\n    }}\n"
        f"    invariant: R0 * gamma_rate == beta_rate;\n"
        f"}}\n"
    )
    ref = (
        f"implements SIRModelSpec;\n{fld}"
        f"system Outbreak : SIRField {{\n"
        f"    params: {base_p}, R0 = beta_rate / gamma_rate;\n"
        f"    eq: R0 * gamma_rate = beta_rate;\n"
        f"    eq: ddt(S_frac) = -beta_rate * S_frac * I_frac;\n"
        f"    eq: ddt(I_frac) = beta_rate * S_frac * I_frac - gamma_rate * I_frac;\n"
        f"    eq: ddt(R_frac) = gamma_rate * I_frac;\n}}\n"
    )
    d1 = ref.replace(f"beta_rate = {fmt(beta)} s^-1", f"beta_rate = {fmt(gamma * (r0_max + 2.0))} s^-1")
    d2 = (
        f"implements SIRModelSpec;\n{fld}"
        f"system Outbreak : SIRField {{\n"
        f"    params: S_frac = 0, I_frac = 0, R_frac = 0, beta_rate = 1 s^-1, gamma_rate = 1 s^-1, R0 = 1;\n"
        f"    eq: R0 * gamma_rate = beta_rate;\n"
        f"    eq: ddt(S_frac) = -beta_rate * S_frac * I_frac;\n"
        f"    eq: ddt(I_frac) = beta_rate * S_frac * I_frac - gamma_rate * I_frac;\n"
        f"    eq: ddt(R_frac) = gamma_rate * I_frac;\n}}\n"
    )
    return make_task(
        family_id="bio_sir_epidemic_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Define SIR `system Outbreak` (`S_frac={fmt(s0)}`, `I_frac={fmt(i0)}`, `beta={fmt(beta)}`, `gamma={fmt(gamma)} s^-1`, `assume: R0 < {fmt(r0_max)}`) with `ddt` laws.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"S_frac": s0, "I_frac": i0, "beta_rate": beta, "gamma_rate": gamma, "R0_max": r0_max},
    )


def _sis_endemic_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    beta = split_uniform(rng, split, (0.4, 0.8), (1.0, 2.0), decimals=2)
    gamma = split_uniform(rng, split, (0.1, 0.25), (0.3, 0.5), decimals=2)
    b_max = round(beta + 1.5, 1)
    fld = (
        f"field SISField {{\n"
        f"    beta_rate: s^-1; gamma_rate: s^-1; I_star: 1;\n"
        f"    regime: beta_rate > 0; regime: gamma_rate > 0; regime: I_star > 0;\n"
        f"    assume: I_star < 1; assume: beta_rate < {fmt(b_max)} s^-1;\n"
        f"}}\n"
    )
    base_p = f"beta_rate = {fmt(beta)} s^-1, gamma_rate = {fmt(gamma)} s^-1"
    spec = (
        f"spec SISModelSpec {{\n{fld}"
        f"    system Endemic : SISField {{\n"
        f"        params: {base_p};\n"
        f"        eq: beta_rate * (1 - I_star) = gamma_rate;\n    }}\n"
        f"    invariant: beta_rate * (1 - I_star) == gamma_rate;\n"
        f"}}\n"
    )
    ref = (
        f"implements SISModelSpec;\n{fld}"
        f"system Endemic : SISField {{\n"
        f"    params: {base_p}, I_star = 1 - gamma_rate / beta_rate;\n"
        f"    eq: beta_rate * (1 - I_star) = gamma_rate;\n}}\n"
    )
    d1 = ref.replace("I_star = 1 - gamma_rate / beta_rate", "I_star = -0.1")
    d2 = (
        f"implements SISModelSpec;\n{fld}"
        f"system Endemic : SISField {{\n"
        f"    params: beta_rate = 2 s^-1, gamma_rate = 1 s^-1, I_star = 0.5;\n"
        f"    eq: beta_rate * (1 - I_star) = gamma_rate;\n}}\n"
    )
    return make_task(
        family_id="bio_sis_endemic_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Model SIS endemic equilibrium `system Endemic` (`beta={fmt(beta)} < {fmt(b_max)}`, `gamma={fmt(gamma)} s^-1`) with `0 < I_star < 1`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"beta_rate": beta, "gamma_rate": gamma, "beta_max": b_max},
    )


def _lotka_volterra_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    alpha = split_uniform(rng, split, (0.2, 0.5), (0.7, 1.4), decimals=2)
    beta = split_uniform(rng, split, (0.01, 0.04), (0.06, 0.12), decimals=3)
    delta = split_uniform(rng, split, (0.1, 0.3), (0.4, 0.8), decimals=2)
    gamma = split_uniform(rng, split, (0.005, 0.02), (0.03, 0.08), decimals=3)
    prey_max = round((delta / gamma) * 2.5 + 20.0, 1)
    fld = (
        f"field PredatorPrey {{\n"
        f"    prey: 1; pred: 1; alpha: s^-1; beta: s^-1; delta: s^-1; gamma: s^-1;\n"
        f"    regime: prey > 0; regime: pred > 0; regime: alpha > 0; regime: beta > 0; regime: delta > 0; regime: gamma > 0;\n"
        f"    assume: prey < {fmt(prey_max)};\n"
        f"}}\n"
    )
    base_p = f"alpha = {fmt(alpha)} s^-1, beta = {fmt(beta)} s^-1, delta = {fmt(delta)} s^-1, gamma = {fmt(gamma)} s^-1"
    spec = (
        f"spec LotkaSpec {{\n{fld}"
        f"    system Coexistence : PredatorPrey {{\n"
        f"        params: {base_p};\n"
        f"        eq: ddt(prey) = alpha * prey - beta * prey * pred;\n"
        f"        eq: ddt(pred) = gamma * prey * pred - delta * pred;\n    }}\n"
        f"    invariant: prey * gamma == delta;\n"
        f"    invariant: pred * beta == alpha;\n"
        f"}}\n"
    )
    ref = (
        f"implements LotkaSpec;\n{fld}"
        f"system Coexistence : PredatorPrey {{\n"
        f"    params: {base_p}, prey = delta / gamma, pred = alpha / beta;\n"
        f"    eq: ddt(prey) = alpha * prey - beta * prey * pred;\n"
        f"    eq: ddt(pred) = gamma * prey * pred - delta * pred;\n}}\n"
    )
    d1 = ref.replace("prey = delta / gamma", "prey = -5")
    d2 = (
        f"implements LotkaSpec;\n{fld}"
        f"system Coexistence : PredatorPrey {{\n"
        f"    params: alpha = 1 s^-1, beta = 1 s^-1, delta = 1 s^-1, gamma = 1 s^-1, prey = 1, pred = 1;\n"
        f"    eq: ddt(prey) = alpha * prey - beta * prey * pred;\n"
        f"    eq: ddt(pred) = gamma * prey * pred - delta * pred;\n}}\n"
    )
    return make_task(
        family_id="bio_lotka_volterra_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Define Lotka-Volterra `system Coexistence` (`alpha={fmt(alpha)}`, `beta={fmt(beta)}`, `delta={fmt(delta)}`, `gamma={fmt(gamma)}`, `prey < {fmt(prey_max)}`).",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"alpha": alpha, "beta": beta, "delta": delta, "gamma": gamma, "prey_max": prey_max},
    )


def _repair_sir_ode_step(rng: random.Random, split: Split, idx: int) -> SpecTask:
    gamma = split_uniform(rng, split, (0.15, 0.45), (0.6, 1.3), decimals=2)
    i1 = split_uniform(rng, split, (0.1, 0.35), (0.45, 0.8), decimals=2)
    i2 = split_uniform(rng, split, (0.15, 0.4), (0.5, 0.9), decimals=2)
    y1, y2 = i1 * math.exp(-gamma * 1.0), i2 * math.exp(-gamma * 2.0)
    spec = (
        f"spec FixRecoverySpec {{\n"
        f"    fn step_infected(i0: 1, dt: s, steps: int) -> 1;\n"
        f"    property: abs(step_infected({fmt(i1)}, 0.05 s, 20) - {fmt(y1, 7)}) < 1e-4;\n"
        f"    property: abs(step_infected({fmt(i2)}, 0.05 s, 40) - {fmt(y2, 7)}) < 1e-4;\n"
        f"    property: step_infected({fmt(i1)}, 0.05 s, 0) == {fmt(i1)};\n"
        f"}}\n"
    )
    ref = (
        f"implements FixRecoverySpec;\n"
        f"fn step_infected(i0: 1, dt: s, steps: int) -> 1 {{\n"
        f"    ode_step(|t: s, inf_v: 1| -> s^-1 {{ -{fmt(gamma)} s^-1 * inf_v }}, i0, 0 s, dt, steps)\n"
        f"}}\n"
    )
    starter = ref.replace(f"-{fmt(gamma)}", f"{fmt(gamma)}")
    d1 = "implements FixRecoverySpec;\nfn step_infected(i0: 1, dt: s, steps: int) -> 1 { i0 }\n"
    return make_task(
        family_id="bio_repair_sir_ode_step", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Repair the sign error in post-peak SIR recovery `ode_step` (`gamma = {fmt(gamma)} s^-1`, probes `i1={fmt(i1)}`, `i2={fmt(i2)}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="step_infected",
        sample_inputs={"i0": i1, "dt": qty(0.05, "s"), "steps": 20},
        expected_output=y1, dummy_candidates=(d1,), parameters={"gamma_rate": gamma, "i1": i1, "i2": i2},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("bio_sir_epidemic_model", _DOM, _SUB, "physical_model", 3, _sir_epidemic_model),
    make_family("bio_sis_endemic_model", _DOM, _SUB, "physical_model", 2, _sis_endemic_model, eval_only=True),
    make_family("bio_lotka_volterra_model", _DOM, _SUB, "physical_model", 3, _lotka_volterra_model),
    make_family("bio_repair_sir_ode_step", _DOM, _SUB, "bug_repair", 3, _repair_sir_ode_step, eval_only=True),
)
