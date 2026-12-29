"""Chemical kinetics rate laws, half-life and Arrhenius proofs, ODE integration, and sign repairs.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_log_uniform, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "chemistry", "kinetics_equilibria"
_R_GAS = 8.31446261815324


def _first_order_halflife_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    fold = split_int(rng, split, (2, 8), (9, 20))
    k_val = split_log_uniform(rng, split, (0.02, 0.8), (1.2, 8.0))
    exp = math.log(fold) / k_val
    spec = (
        f"spec FirstOrderFracSpec {{\n"
        f"    derive frac_life(k_rate: s^-1) -> s\n"
        f"        requires: k_rate > 0 s^-1\n"
        f"        ensures: result == ln({fold}) / k_rate;\n"
        f"    property: abs(frac_life({fmt(k_val)} s^-1) - {fmt(exp, 9)} s) < {fmt(max(1e-4, 1e-4 * exp), 4)} s;\n"
        f"}}\n"
    )
    ref = (
        f"implements FirstOrderFracSpec;\n"
        f"derive frac_life(k_rate: s^-1) -> s\n"
        f"    requires: k_rate > 0 s^-1\n"
        f"    ensures: result == ln({fold}) / k_rate\n"
        f"{{\n"
        f"    step t_f = ln({fold}) / k_rate by: definition;\n"
        f"    step exp(k_rate * t_f) == {fold} by: algebra;\n"
        f"    conclude t_f\n"
        f"}}\n"
    )
    d1 = ref.replace(f"ln({fold}) / k_rate", f"ln({fold + 1}) / k_rate")
    d2 = (
        f"implements FirstOrderFracSpec;\n"
        f"derive frac_life(k_rate: s^-1) -> s requires: k_rate > 0 s^-1 {{\n"
        f"    step t_f = ln({fold}) / k_rate by: definition;\n    conclude t_f\n}}\n"
    )
    return make_task(
        family_id="chem_first_order_halflife_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Write a `derive frac_life` proof showing first-order decay drops by 1/{fold} at `t = ln({fold}) / k_rate` (probe `k_rate = {fmt(k_val)} s^-1`).",
        spec_source=spec, reference_source=ref, entry_fn="frac_life",
        sample_inputs={"k_rate": qty(k_val, "s^-1")}, expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"fold": fold, "k_rate": k_val},
    )


def _second_order_halflife_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    fold = split_int(rng, split, (2, 8), (9, 18))
    k2 = split_log_uniform(rng, split, (0.01, 0.2), (0.3, 2.0))
    c0 = split_uniform(rng, split, (0.5, 4.0), (5.0, 12.0), decimals=2)
    exp = (fold - 1) / (k2 * c0)
    spec = (
        f"spec SecondOrderLifeSpec {{\n"
        f"    derive second_order_time(k2: m^3/(mol*s), conc0: mol/m^3) -> s\n"
        f"        requires: k2 > 0 m^3/(mol*s), conc0 > 0 mol/m^3\n"
        f"        ensures: result == {fold - 1} / (k2 * conc0);\n"
        f"    property: abs(second_order_time({fmt(k2)} m^3/(mol*s), {fmt(c0)} mol/m^3) - {fmt(exp, 9)} s) < {fmt(max(1e-4, 1e-4 * exp), 4)} s;\n"
        f"}}\n"
    )
    ref = (
        f"implements SecondOrderLifeSpec;\n"
        f"derive second_order_time(k2: m^3/(mol*s), conc0: mol/m^3) -> s\n"
        f"    requires: k2 > 0 m^3/(mol*s), conc0 > 0 mol/m^3\n"
        f"    ensures: result == {fold - 1} / (k2 * conc0)\n"
        f"{{\n"
        f"    step inv_diff = {fold} / conc0 - 1 / conc0 by: definition;\n"
        f"    step t_m = inv_diff / k2 by: algebra;\n"
        f"    step = {fold - 1} / (k2 * conc0) by: algebra;\n"
        f"    conclude t_m\n"
        f"}}\n"
    )
    d1 = ref.replace(f"{fold - 1} / (k2 * conc0)", f"{fold} / (k2 * conc0)")
    d2 = (
        f"implements SecondOrderLifeSpec;\n"
        f"derive second_order_time(k2: m^3/(mol*s), conc0: mol/m^3) -> s requires: k2 > 0 m^3/(mol*s), conc0 > 0 mol/m^3 {{\n"
        f"    step t_m = {fold - 1} / (k2 * conc0) by: definition;\n    conclude t_m\n}}\n"
    )
    return make_task(
        family_id="chem_second_order_halflife_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Prove via `derive second_order_time` that second-order decay reaches `conc0 / {fold}` at `({fold - 1}) / (k2 * conc0)` (probe `k2 = {fmt(k2)}`, `conc0 = {fmt(c0)}`).",
        spec_source=spec, reference_source=ref, entry_fn="second_order_time",
        sample_inputs={"k2": qty(k2, "m^3/(mol*s)"), "conc0": qty(c0, "mol/m^3")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"fold": fold, "k2": k2, "conc0": c0},
    )


def _arrhenius_ratio_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    ratio = split_int(rng, split, (2, 8), (9, 20))
    t1 = split_uniform(rng, split, (290.0, 315.0), (325.0, 355.0), decimals=1)
    dt = split_uniform(rng, split, (15.0, 45.0), (55.0, 95.0), decimals=1)
    exp = _R_GAS * math.log(ratio) * t1 * (t1 + dt) / dt
    spec = (
        f"spec ArrheniusEaSpec {{\n"
        f"    derive activation_energy(T1: K, dT: K) -> J/mol\n"
        f"        requires: T1 > 0 K, dT > 0 K\n"
        f"        ensures: result == R * ln({ratio}) * T1 * (T1 + dT) / dT;\n"
        f"    property: abs(activation_energy({fmt(t1)} K, {fmt(dt)} K) - {fmt(exp, 9)} J/mol) < {fmt(max(1e-2, 1e-4 * exp), 4)} J/mol;\n"
        f"}}\n"
    )
    ref = (
        f"implements ArrheniusEaSpec;\n"
        f"derive activation_energy(T1: K, dT: K) -> J/mol\n"
        f"    requires: T1 > 0 K, dT > 0 K\n"
        f"    ensures: result == R * ln({ratio}) * T1 * (T1 + dT) / dT\n"
        f"{{\n"
        f"    step T2 = T1 + dT by: definition;\n"
        f"    step Ea = R * ln({ratio}) * (T1 * T2) / dT by: definition;\n"
        f"    step = R * ln({ratio}) * T1 * (T1 + dT) / dT by: algebra;\n"
        f"    conclude Ea\n"
        f"}}\n"
    )
    d1 = ref.replace(f"ln({ratio})", f"ln({ratio + 1})")
    d2 = (
        f"implements ArrheniusEaSpec;\n"
        f"derive activation_energy(T1: K, dT: K) -> J/mol requires: T1 > 0 K, dT > 0 K {{\n"
        f"    step Ea = R * ln({ratio}) * T1 * (T1 + dT) / dT by: definition;\n    conclude Ea\n}}\n"
    )
    return make_task(
        family_id="chem_arrhenius_ratio_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Derive `activation_energy(T1, dT)` in `spec ArrheniusEaSpec` for an Arrhenius rate ratio of {ratio}x across `T2 = T1 + dT` (probe `T1 = {fmt(t1)} K`, `dT = {fmt(dt)} K`).",
        spec_source=spec, reference_source=ref, entry_fn="activation_energy",
        sample_inputs={"T1": qty(t1, "K"), "dT": qty(dt, "K")},
        expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"ratio": ratio, "T1": t1, "dT": dt},
    )


def _ode_decay_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    scale = split_int(rng, split, (2, 8), (9, 18))
    c0 = split_uniform(rng, split, (1.0, 4.0), (5.0, 9.0), decimals=2)
    k_val = split_uniform(rng, split, (0.1, 0.5), (0.6, 1.5), decimals=2)
    t_val = split_uniform(rng, split, (0.5, 2.0), (2.5, 5.0), decimals=2)
    exp = scale * c0 * math.exp(-k_val * t_val)
    spec = (
        f"spec DecayOdeSpec {{\n"
        f"    derive decay_sol(conc0: mol/m^3, k_rate: s^-1, t: s) -> mol/m^3\n"
        f"        requires: conc0 > 0 mol/m^3, k_rate > 0 s^-1\n"
        f"        ensures: result == {scale} * conc0 * exp(-k_rate * t);\n"
        f"    property: abs(decay_sol({fmt(c0)} mol/m^3, {fmt(k_val)} s^-1, {fmt(t_val)} s) - {fmt(exp, 9)} mol/m^3) < {fmt(max(1e-4, 1e-4 * exp), 4)} mol/m^3;\n"
        f"}}\n"
    )
    ref = (
        f"implements DecayOdeSpec;\n"
        f"derive decay_sol(conc0: mol/m^3, k_rate: s^-1, t: s) -> mol/m^3\n"
        f"    requires: conc0 > 0 mol/m^3, k_rate > 0 s^-1\n"
        f"    ensures: result == {scale} * conc0 * exp(-k_rate * t)\n"
        f"{{\n"
        f"    step y = {scale} * conc0 * exp(-k_rate * t) by: definition;\n"
        f"    step ddt(y) == -k_rate * y by: calculus;\n"
        f"    conclude y\n"
        f"}}\n"
    )
    d1 = ref.replace("exp(-k_rate * t)", "exp(k_rate * t)")
    d2 = (
        f"implements DecayOdeSpec;\n"
        f"derive decay_sol(conc0: mol/m^3, k_rate: s^-1, t: s) -> mol/m^3 requires: conc0 > 0 mol/m^3, k_rate > 0 s^-1 {{\n"
        f"    step y = {scale} * conc0 * exp(-k_rate * t) by: definition;\n    conclude y\n}}\n"
    )
    return make_task(
        family_id="chem_ode_decay_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Prove with `by: calculus` (`ddt`) that `{scale} * conc0 * exp(-k_rate * t)` solves first-order decay (probe `conc0 = {fmt(c0)}`, `k_rate = {fmt(k_val)} s^-1`, `t = {fmt(t_val)} s`).",
        spec_source=spec, reference_source=ref, entry_fn="decay_sol",
        sample_inputs={"conc0": qty(c0, "mol/m^3"), "k_rate": qty(k_val, "s^-1"), "t": qty(t_val, "s")},
        expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"scale": scale, "conc0": c0, "k_rate": k_val, "t": t_val},
    )


def _arrhenius_rate_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    a_pre = split_log_uniform(rng, split, (1e4, 5e5), (1e6, 5e7))
    ea = split_uniform(rng, split, (2.5e4, 4.5e4), (5.0e4, 7.5e4), decimals=0)
    temp = split_uniform(rng, split, (295.0, 340.0), (360.0, 420.0), decimals=1)
    exp = a_pre * math.exp(-ea / (_R_GAS * temp))
    spec = (
        f"spec ArrheniusFnSpec {{\n"
        f"    fn rate_const(Ea: J/mol, T: K) -> s^-1\n"
        f"        requires: Ea > 0 J/mol, T > 0 K\n"
        f"        ensures: result * exp(Ea / (R * T)) == {fmt(a_pre)} s^-1;\n"
        f"    property: abs(rate_const({fmt(ea)} J/mol, {fmt(temp)} K) - {fmt(exp, 9)} s^-1) < {fmt(max(1e-7, 1e-4 * exp), 4)} s^-1;\n"
        f"}}\n"
    )
    ref = f"implements ArrheniusFnSpec;\nfn rate_const(Ea: J/mol, T: K) -> s^-1 {{ {fmt(a_pre)} s^-1 * exp(-Ea / (R * T)) }}\n"
    d1 = f"implements ArrheniusFnSpec;\nfn rate_const(Ea: J/mol, T: K) -> s^-1 {{ {fmt(a_pre)} s^-1 * exp(Ea / (R * T)) }}\n"
    d2 = f"implements ArrheniusFnSpec;\nfn rate_const(Ea: J/mol, T: K) -> s^-1 {{ {fmt(a_pre)} s^-1 }}\n"
    return make_task(
        family_id="chem_arrhenius_rate_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Implement `fn rate_const(Ea: J/mol, T: K) -> s^-1` using built-in `R` with pre-exponential factor `{fmt(a_pre)} s^-1` (probe `Ea = {fmt(ea)} J/mol`, `T = {fmt(temp)} K`).",
        spec_source=spec, reference_source=ref, entry_fn="rate_const",
        sample_inputs={"Ea": qty(ea, "J/mol"), "T": qty(temp, "K")},
        expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"A_pre": a_pre, "Ea": ea, "T": temp},
    )


def _first_order_ode_step(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k_val = split_uniform(rng, split, (0.2, 0.7), (0.9, 1.8), decimals=2)
    c1 = split_uniform(rng, split, (1.5, 4.0), (5.0, 9.0), decimals=2)
    c2 = split_uniform(rng, split, (2.0, 5.0), (6.0, 10.0), decimals=2)
    y1, y2 = c1 * math.exp(-k_val * 1.0), c2 * math.exp(-k_val * 2.0)
    spec = (
        f"spec DecayIntegratorSpec {{\n"
        f"    fn integrate_decay(c0: mol/m^3, dt: s, steps: int) -> mol/m^3;\n"
        f"    property: abs(integrate_decay({fmt(c1)} mol/m^3, 0.05 s, 20) - {fmt(y1, 7)} mol/m^3) < 1e-4 mol/m^3;\n"
        f"    property: abs(integrate_decay({fmt(c2)} mol/m^3, 0.05 s, 40) - {fmt(y2, 7)} mol/m^3) < 1e-4 mol/m^3;\n"
        f"    property: integrate_decay({fmt(c1)} mol/m^3, 0.05 s, 0) == {fmt(c1)} mol/m^3;\n"
        f"}}\n"
    )
    ref = (
        f"implements DecayIntegratorSpec;\n"
        f"fn integrate_decay(c0: mol/m^3, dt: s, steps: int) -> mol/m^3 {{\n"
        f"    ode_step(|t: s, y: mol/m^3| -> mol/(m^3*s) {{ -{fmt(k_val)} s^-1 * y }}, c0, 0 s, dt, steps)\n"
        f"}}\n"
    )
    d1 = ref.replace(f"-{fmt(k_val)}", f"{fmt(k_val)}")
    d2 = "implements DecayIntegratorSpec;\nfn integrate_decay(c0: mol/m^3, dt: s, steps: int) -> mol/m^3 { c0 }\n"
    return make_task(
        family_id="chem_first_order_ode_step", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Use `ode_step` in `fn integrate_decay` to integrate `dc/dt = -{fmt(k_val)} s^-1 * c` (probes `c1 = {fmt(c1)}`, `c2 = {fmt(c2)} mol/m^3`) under `spec DecayIntegratorSpec`.",
        spec_source=spec, reference_source=ref, entry_fn="integrate_decay",
        sample_inputs={"c0": qty(c1, "mol/m^3"), "dt": qty(0.05, "s"), "steps": 20},
        expected_output=y1, dummy_candidates=(d1, d2), parameters={"k_rate": k_val, "c1": c1, "c2": c2},
    )


def _repair_arrhenius_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    a_pre = split_log_uniform(rng, split, (1e3, 5e4), (1e5, 5e6))
    ea = split_uniform(rng, split, (2.0e4, 4.0e4), (4.5e4, 6.5e4), decimals=0)
    temp = split_uniform(rng, split, (290.0, 330.0), (350.0, 410.0), decimals=1)
    exp = a_pre * math.exp(-ea / (_R_GAS * temp))
    spec = (
        f"spec FixArrSignSpec {{\n"
        f"    fn arrh_k(Ea: J/mol, T: K) -> s^-1\n"
        f"        requires: Ea > 0 J/mol, T > 0 K\n"
        f"        ensures: result * exp(Ea / (R * T)) == {fmt(a_pre)} s^-1;\n"
        f"    property: abs(arrh_k({fmt(ea)} J/mol, {fmt(temp)} K) - {fmt(exp, 9)} s^-1) < {fmt(max(1e-7, 1e-4 * exp), 4)} s^-1;\n"
        f"}}\n"
    )
    ref = f"implements FixArrSignSpec;\nfn arrh_k(Ea: J/mol, T: K) -> s^-1 {{ {fmt(a_pre)} s^-1 * exp(-Ea / (R * T)) }}\n"
    starter = ref.replace("exp(-Ea", "exp(Ea")
    d1 = f"implements FixArrSignSpec;\nfn arrh_k(Ea: J/mol, T: K) -> s^-1 {{ {fmt(a_pre)} s^-1 }}\n"
    return make_task(
        family_id="chem_repair_arrhenius_sign", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Fix the inverted activation-energy exponent sign in `fn arrh_k` using built-in `R` (`A_pre = {fmt(a_pre)} s^-1`, probe `Ea = {fmt(ea)} J/mol`, `T = {fmt(temp)} K`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="arrh_k",
        sample_inputs={"Ea": qty(ea, "J/mol"), "T": qty(temp, "K")},
        expected_output=exp, dummy_candidates=(d1,),
        parameters={"A_pre": a_pre, "Ea": ea, "T": temp},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("chem_first_order_halflife_derive", _DOM, _SUB, "derive_proof", 2, _first_order_halflife_derive),
    make_family("chem_second_order_halflife_derive", _DOM, _SUB, "derive_proof", 2, _second_order_halflife_derive),
    make_family("chem_arrhenius_ratio_derive", _DOM, _SUB, "derive_proof", 3, _arrhenius_ratio_derive),
    make_family("chem_ode_decay_derive", _DOM, _SUB, "derive_proof", 3, _ode_decay_derive, eval_only=True),
    make_family("chem_arrhenius_rate_fn", _DOM, _SUB, "fn_synthesis", 2, _arrhenius_rate_fn),
    make_family("chem_first_order_ode_step", _DOM, _SUB, "fn_synthesis", 3, _first_order_ode_step),
    make_family("chem_repair_arrhenius_sign", _DOM, _SUB, "bug_repair", 2, _repair_arrhenius_sign),
)
