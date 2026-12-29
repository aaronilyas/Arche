"""Biology enzyme kinetics: Michaelis-Menten, Lineweaver-Burk, Hill proofs, inhibition, and ODE tasks.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "biology", "enzyme_biophysics"


def _rk4_mm(s0: float, vmax: float, km: float, dt: float, steps: int) -> float:
    y = s0
    for _ in range(steps):
        k1 = -vmax * y / (km + y)
        y2 = y + 0.5 * dt * k1
        k2 = -vmax * y2 / (km + y2)
        y3 = y + 0.5 * dt * k2
        k3 = -vmax * y3 / (km + y3)
        y4 = y + dt * k3
        k4 = -vmax * y4 / (km + y4)
        y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def _mm_half_sat_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    mult = split_int(rng, split, (1, 5), (6, 12))
    vmax = split_uniform(rng, split, (1.0, 5.0), (6.0, 14.0), decimals=2)
    km = split_uniform(rng, split, (0.5, 3.0), (4.0, 10.0), decimals=2)
    exp = (mult / (mult + 1)) * vmax
    spec = (
        f"spec MMFractionSpec {{\n"
        f"    derive mm_at_mult(Vmax: mol/(m^3*s), Km: mol/m^3) -> mol/(m^3*s)\n"
        f"        requires: Vmax > 0 mol/(m^3*s), Km > 0 mol/m^3\n"
        f"        ensures: result == ({mult} / {mult + 1}) * Vmax;\n"
        f"    property: abs(mm_at_mult({fmt(vmax)} mol/(m^3*s), {fmt(km)} mol/m^3) - {fmt(exp, 9)} mol/(m^3*s)) < 1e-4 mol/(m^3*s);\n"
        f"}}\n"
    )
    ref = (
        f"implements MMFractionSpec;\n"
        f"derive mm_at_mult(Vmax: mol/(m^3*s), Km: mol/m^3) -> mol/(m^3*s)\n"
        f"    requires: Vmax > 0 mol/(m^3*s), Km > 0 mol/m^3\n"
        f"    ensures: result == ({mult} / {mult + 1}) * Vmax\n"
        f"{{\n"
        f"    step S_val = {mult} * Km by: definition;\n"
        f"    step v_rxn = Vmax * S_val / (Km + S_val) by: definition;\n"
        f"    step = ({mult} / {mult + 1}) * Vmax by: algebra;\n"
        f"    conclude v_rxn\n"
        f"}}\n"
    )
    d1 = ref.replace(f"({mult} / {mult + 1}) * Vmax", f"({mult} / {mult + 2}) * Vmax")
    d2 = f"implements MMFractionSpec;\nderive mm_at_mult(Vmax: mol/(m^3*s), Km: mol/m^3) -> mol/(m^3*s) requires: Vmax > 0 mol/(m^3*s), Km > 0 mol/m^3 {{\n    step v_rxn = ({mult} / {mult + 1}) * Vmax by: definition;\n    conclude v_rxn\n}}\n"
    return make_task(
        family_id="bio_mm_half_sat_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=1,
        prompt=f"Prove via `derive mm_at_mult` that Michaelis-Menten velocity at `S = {mult} * Km` equals `({mult}/{mult + 1}) * Vmax` (sample `Vmax = {fmt(vmax)}`, `Km = {fmt(km)}`).",
        spec_source=spec, reference_source=ref, entry_fn="mm_at_mult",
        sample_inputs={"Vmax": qty(vmax, "mol/(m^3*s)"), "Km": qty(km, "mol/m^3")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"km_mult": mult, "Vmax": vmax, "Km": km},
    )


def _lineweaver_burk_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    km_val = split_uniform(rng, split, (0.4, 2.5), (3.5, 9.0), decimals=2)
    vmax = split_uniform(rng, split, (1.0, 4.0), (5.0, 12.0), decimals=2)
    s_val = split_uniform(rng, split, (0.5, 3.0), (4.0, 10.0), decimals=2)
    exp = (km_val + s_val) / (vmax * s_val)
    spec = (
        f"spec LineweaverBurkSpec {{\n"
        f"    derive inv_velocity(Vmax: mol/(m^3*s), S_conc: mol/m^3) -> m^3*s/mol\n"
        f"        requires: Vmax > 0 mol/(m^3*s), S_conc > 0 mol/m^3\n"
        f"        ensures: result == ({fmt(km_val)} mol/m^3 / Vmax) / S_conc + 1 / Vmax;\n"
        f"    property: abs(inv_velocity({fmt(vmax)} mol/(m^3*s), {fmt(s_val)} mol/m^3) - {fmt(exp, 9)} m^3*s/mol) < 1e-4 m^3*s/mol;\n"
        f"}}\n"
    )
    ref = (
        f"implements LineweaverBurkSpec;\n"
        f"derive inv_velocity(Vmax: mol/(m^3*s), S_conc: mol/m^3) -> m^3*s/mol\n"
        f"    requires: Vmax > 0 mol/(m^3*s), S_conc > 0 mol/m^3\n"
        f"    ensures: result == ({fmt(km_val)} mol/m^3 / Vmax) / S_conc + 1 / Vmax\n"
        f"{{\n"
        f"    step v_mm = Vmax * S_conc / ({fmt(km_val)} mol/m^3 + S_conc) by: definition;\n"
        f"    step inv_v = 1 / v_mm by: algebra;\n"
        f"    step = ({fmt(km_val)} mol/m^3 / Vmax) / S_conc + 1 / Vmax by: algebra;\n"
        f"    conclude inv_v\n"
        f"}}\n"
    )
    d1 = ref.replace("+ 1 / Vmax", "- 1 / Vmax")
    d2 = f"implements LineweaverBurkSpec;\nderive inv_velocity(Vmax: mol/(m^3*s), S_conc: mol/m^3) -> m^3*s/mol requires: Vmax > 0 mol/(m^3*s), S_conc > 0 mol/m^3 {{\n    step inv_v = ({fmt(km_val)} mol/m^3 / Vmax) / S_conc + 1 / Vmax by: definition;\n    conclude inv_v\n}}\n"
    return make_task(
        family_id="bio_lineweaver_burk_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Derive Lineweaver-Burk reciprocal velocity `1 / v` for `Km = {fmt(km_val)} mol/m^3` (probe `Vmax = {fmt(vmax)}`, `S_conc = {fmt(s_val)}`) under `spec LineweaverBurkSpec`.",
        spec_source=spec, reference_source=ref, entry_fn="inv_velocity",
        sample_inputs={"Vmax": qty(vmax, "mol/(m^3*s)"), "S_conc": qty(s_val, "mol/m^3")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"Km": km_val, "Vmax": vmax, "S_conc": s_val},
    )


def _hill_half_sat_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    n_h = split_int(rng, split, (2, 3), (4, 5))
    s_val = split_uniform(rng, split, (0.8, 3.0), (4.0, 9.0), decimals=2)
    k_val = split_uniform(rng, split, (0.6, 2.5), (3.0, 7.0), decimals=2)
    ratio = (s_val / k_val) ** n_h
    exp = ratio / (1.0 + ratio)
    spec = (
        f"spec HillCoopSpec {{\n"
        f"    derive hill_theta(S_conc: mol/m^3, K_half: mol/m^3) -> 1\n"
        f"        requires: S_conc > 0 mol/m^3, K_half > 0 mol/m^3\n"
        f"        ensures: result == (S_conc / K_half)^{n_h} / (1 + (S_conc / K_half)^{n_h});\n"
        f"    property: abs(hill_theta({fmt(s_val)} mol/m^3, {fmt(k_val)} mol/m^3) - {fmt(exp, 9)}) < 1e-4;\n"
        f"}}\n"
    )
    ref = (
        f"implements HillCoopSpec;\n"
        f"derive hill_theta(S_conc: mol/m^3, K_half: mol/m^3) -> 1\n"
        f"    requires: S_conc > 0 mol/m^3, K_half > 0 mol/m^3\n"
        f"    ensures: result == (S_conc / K_half)^{n_h} / (1 + (S_conc / K_half)^{n_h})\n"
        f"{{\n"
        f"    step u = S_conc / K_half by: definition;\n"
        f"    step theta = u^{n_h} / (1 + u^{n_h}) by: algebra;\n"
        f"    step = (S_conc / K_half)^{n_h} / (1 + (S_conc / K_half)^{n_h}) by: algebra;\n"
        f"    conclude theta\n"
        f"}}\n"
    )
    d1 = ref.replace(f"^{n_h}", f"^{n_h + 1}")
    d2 = (
        f"implements HillCoopSpec;\n"
        f"derive hill_theta(S_conc: mol/m^3, K_half: mol/m^3) -> 1 requires: S_conc > 0 mol/m^3, K_half > 0 mol/m^3 {{\n"
        f"    step theta = (S_conc / K_half)^{n_h} / (1 + (S_conc / K_half)^{n_h}) by: definition;\n    conclude theta\n}}\n"
    )
    return make_task(
        family_id="bio_hill_half_sat_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Derive cooperative Hill occupancy `theta` for Hill exponent `n = {n_h}` (sample `S_conc = {fmt(s_val)}`, `K_half = {fmt(k_val)} mol/m^3`) implementing `spec HillCoopSpec`.",
        spec_source=spec, reference_source=ref, entry_fn="hill_theta",
        sample_inputs={"S_conc": qty(s_val, "mol/m^3"), "K_half": qty(k_val, "mol/m^3")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"n_hill": n_h, "S_conc": s_val, "K_half": k_val},
    )


def _competitive_mm_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    ki = split_uniform(rng, split, (0.5, 2.5), (3.5, 8.0), decimals=2)
    vmax = split_uniform(rng, split, (1.5, 5.0), (6.0, 12.0), decimals=2)
    km = split_uniform(rng, split, (0.5, 2.5), (3.0, 7.0), decimals=2)
    s_v = split_uniform(rng, split, (1.0, 4.0), (5.0, 10.0), decimals=2)
    i_v = split_uniform(rng, split, (0.5, 3.0), (4.0, 9.0), decimals=2)
    exp = vmax * s_v / (km * (1.0 + i_v / ki) + s_v)
    spec = (
        f"spec CompInhibSpec {{\n"
        f"    fn comp_rate(Vmax: mol/(m^3*s), Km: mol/m^3, S_conc: mol/m^3, I_conc: mol/m^3) -> mol/(m^3*s)\n"
        f"        requires: Vmax > 0 mol/(m^3*s), Km > 0 mol/m^3, S_conc >= 0 mol/m^3, I_conc >= 0 mol/m^3\n"
        f"        ensures: result * (Km * (1 + I_conc / {fmt(ki)} mol/m^3) + S_conc) == Vmax * S_conc;\n"
        f"    property: abs(comp_rate({fmt(vmax)} mol/(m^3*s), {fmt(km)} mol/m^3, {fmt(s_v)} mol/m^3, {fmt(i_v)} mol/m^3) - {fmt(exp, 9)} mol/(m^3*s)) < 1e-4 mol/(m^3*s);\n"
        f"}}\n"
    )
    ref = (
        f"implements CompInhibSpec;\n"
        f"fn comp_rate(Vmax: mol/(m^3*s), Km: mol/m^3, S_conc: mol/m^3, I_conc: mol/m^3) -> mol/(m^3*s) {{\n"
        f"    Vmax * S_conc / (Km * (1 + I_conc / {fmt(ki)} mol/m^3) + S_conc)\n"
        f"}}\n"
    )
    d1 = "implements CompInhibSpec;\nfn comp_rate(Vmax: mol/(m^3*s), Km: mol/m^3, S_conc: mol/m^3, I_conc: mol/m^3) -> mol/(m^3*s) { Vmax * S_conc / (Km + S_conc) }\n"
    d2 = ref.replace("1 + I_conc", "1 - I_conc")
    return make_task(
        family_id="bio_competitive_mm_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Synthesize `fn comp_rate` for competitive enzyme inhibition with `Ki = {fmt(ki)} mol/m^3` (probe `Vmax = {fmt(vmax)}`, `Km = {fmt(km)}`, `S = {fmt(s_v)}`, `I = {fmt(i_v)}`).",
        spec_source=spec, reference_source=ref, entry_fn="comp_rate",
        sample_inputs={"Vmax": qty(vmax, "mol/(m^3*s)"), "Km": qty(km, "mol/m^3"), "S_conc": qty(s_v, "mol/m^3"), "I_conc": qty(i_v, "mol/m^3")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"Ki": ki, "Vmax": vmax, "Km": km, "S_conc": s_v, "I_conc": i_v},
    )


def _enzyme_ode_step(rng: random.Random, split: Split, idx: int) -> SpecTask:
    vmax = split_uniform(rng, split, (0.4, 1.2), (1.5, 2.8), decimals=2)
    km = split_uniform(rng, split, (0.8, 2.2), (2.8, 5.0), decimals=2)
    s1 = split_uniform(rng, split, (3.0, 6.0), (7.0, 12.0), decimals=2)
    s2 = split_uniform(rng, split, (4.0, 8.0), (9.0, 15.0), decimals=2)
    y1, y2 = _rk4_mm(s1, vmax, km, 0.05, 20), _rk4_mm(s2, vmax, km, 0.05, 30)
    spec = (
        f"spec EnzymeOdeSpec {{\n"
        f"    fn deplete_substrate(s0: mol/m^3, dt: s, steps: int) -> mol/m^3;\n"
        f"    property: abs(deplete_substrate({fmt(s1)} mol/m^3, 0.05 s, 20) - {fmt(y1, 7)} mol/m^3) < 1e-4 mol/m^3;\n"
        f"    property: abs(deplete_substrate({fmt(s2)} mol/m^3, 0.05 s, 30) - {fmt(y2, 7)} mol/m^3) < 1e-4 mol/m^3;\n"
        f"    property: deplete_substrate({fmt(s1)} mol/m^3, 0.05 s, 0) == {fmt(s1)} mol/m^3;\n"
        f"}}\n"
    )
    ref = (
        f"implements EnzymeOdeSpec;\n"
        f"fn deplete_substrate(s0: mol/m^3, dt: s, steps: int) -> mol/m^3 {{\n"
        f"    ode_step(|t: s, s_v: mol/m^3| -> mol/(m^3*s) {{ -{fmt(vmax)} mol/(m^3*s) * s_v / ({fmt(km)} mol/m^3 + s_v) }}, s0, 0 s, dt, steps)\n"
        f"}}\n"
    )
    d1 = ref.replace(f"-{fmt(vmax)}", f"{fmt(vmax)}")
    d2 = "implements EnzymeOdeSpec;\nfn deplete_substrate(s0: mol/m^3, dt: s, steps: int) -> mol/m^3 { s0 }\n"
    return make_task(
        family_id="bio_enzyme_ode_step", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=5,
        prompt=f"Implement `fn deplete_substrate` with `ode_step` for Michaelis-Menten consumption (`Vmax={fmt(vmax)}`, `Km={fmt(km)}`, probes `s1={fmt(s1)}`, `s2={fmt(s2)}`).",
        spec_source=spec, reference_source=ref, entry_fn="deplete_substrate",
        sample_inputs={"s0": qty(s1, "mol/m^3"), "dt": qty(0.05, "s"), "steps": 20},
        expected_output=y1, dummy_candidates=(d1, d2), parameters={"Vmax": vmax, "Km": km, "s1": s1, "s2": s2},
    )


def _mm_enzyme_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    s_max = split_uniform(rng, split, (50.0, 200.0), (300.0, 700.0), decimals=0)
    s_val = split_uniform(rng, split, (5.0, 40.0), (60.0, 200.0), decimals=1)
    km = split_uniform(rng, split, (1.0, 8.0), (10.0, 30.0), decimals=1)
    vmax = split_uniform(rng, split, (2.0, 6.0), (8.0, 18.0), decimals=1)
    fld = (
        f"field EnzymeField {{\n"
        f"    Vmax: mol/(m^3*s); Km: mol/m^3; S_conc: mol/m^3; v_rxn: mol/(m^3*s);\n"
        f"    regime: Vmax > 0; regime: Km > 0; regime: S_conc >= 0; regime: v_rxn >= 0; assume: S_conc < {fmt(s_max)} mol/m^3;\n"
        f"}}\n"
    )
    base_p = f"Vmax = {fmt(vmax)} mol/(m^3*s), Km = {fmt(km)} mol/m^3, S_conc = {fmt(s_val)} mol/m^3"
    spec = (
        f"spec EnzymeModelSpec {{\n{fld}"
        f"    system Catalase : EnzymeField {{\n"
        f"        params: {base_p};\n"
        f"        eq: v_rxn * (Km + S_conc) = Vmax * S_conc;\n    }}\n"
        f"    invariant: v_rxn * (Km + S_conc) == Vmax * S_conc;\n"
        f"}}\n"
    )
    ref = (
        f"implements EnzymeModelSpec;\n{fld}"
        f"system Catalase : EnzymeField {{\n"
        f"    params: {base_p}, v_rxn = Vmax * S_conc / (Km + S_conc);\n"
        f"    eq: v_rxn * (Km + S_conc) = Vmax * S_conc;\n}}\n"
    )
    d1 = ref.replace(f"S_conc = {fmt(s_val)} mol/m^3", f"S_conc = {fmt(s_max + 80.0)} mol/m^3")
    d2 = (
        f"implements EnzymeModelSpec;\n{fld}"
        f"system Catalase : EnzymeField {{\n"
        f"    params: Vmax = 1 mol/(m^3*s), Km = 1 mol/m^3, S_conc = 0 mol/m^3, v_rxn = 0 mol/(m^3*s);\n"
        f"    eq: v_rxn * (Km + S_conc) = Vmax * S_conc;\n}}\n"
    )
    return make_task(
        family_id="bio_mm_enzyme_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Model steady-state enzyme catalysis in `system Catalase` (`Vmax={fmt(vmax)}`, `Km={fmt(km)}`, `S_conc={fmt(s_val)} < {fmt(s_max)} mol/m^3`).",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"S_max": s_max, "Vmax": vmax, "S_conc": s_val, "Km": km},
    )


def _repair_mm_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    km = split_uniform(rng, split, (0.5, 3.0), (4.0, 9.0), decimals=2)
    vmax = split_uniform(rng, split, (1.0, 5.0), (6.0, 12.0), decimals=2)
    s_v = split_uniform(rng, split, (1.0, 4.0), (5.0, 10.0), decimals=2)
    exp = vmax * s_v / (km + s_v)
    spec = (
        f"spec FixMMSignSpec {{\n"
        f"    fn mm_vel(Vmax: mol/(m^3*s), S_conc: mol/m^3) -> mol/(m^3*s)\n"
        f"        requires: Vmax > 0 mol/(m^3*s), S_conc >= 0 mol/m^3\n"
        f"        ensures: result * ({fmt(km)} mol/m^3 + S_conc) == Vmax * S_conc;\n"
        f"    property: abs(mm_vel({fmt(vmax)} mol/(m^3*s), {fmt(s_v)} mol/m^3) - {fmt(exp, 9)} mol/(m^3*s)) < 1e-4 mol/(m^3*s);\n"
        f"}}\n"
    )
    ref = f"implements FixMMSignSpec;\nfn mm_vel(Vmax: mol/(m^3*s), S_conc: mol/m^3) -> mol/(m^3*s) {{ Vmax * S_conc / ({fmt(km)} mol/m^3 + S_conc) }}\n"
    starter = ref.replace("+ S_conc", "- S_conc")
    d1 = "implements FixMMSignSpec;\nfn mm_vel(Vmax: mol/(m^3*s), S_conc: mol/m^3) -> mol/(m^3*s) { Vmax }\n"
    return make_task(
        family_id="bio_repair_mm_sign", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Repair the denominator sign error in `fn mm_vel` (`Km = {fmt(km)} mol/m^3`, probe `Vmax = {fmt(vmax)}`, `S_conc = {fmt(s_v)}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="mm_vel",
        sample_inputs={"Vmax": qty(vmax, "mol/(m^3*s)"), "S_conc": qty(s_v, "mol/m^3")},
        expected_output=exp, dummy_candidates=(d1,),
        parameters={"Km": km, "Vmax": vmax, "S_conc": s_v},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("bio_mm_half_sat_derive", _DOM, _SUB, "derive_proof", 1, _mm_half_sat_derive),
    make_family("bio_lineweaver_burk_derive", _DOM, _SUB, "derive_proof", 2, _lineweaver_burk_derive),
    make_family("bio_hill_half_sat_derive", _DOM, _SUB, "derive_proof", 3, _hill_half_sat_derive, eval_only=True),
    make_family("bio_competitive_mm_fn", _DOM, _SUB, "fn_synthesis", 2, _competitive_mm_fn),
    make_family("bio_enzyme_ode_step", _DOM, _SUB, "fn_synthesis", 5, _enzyme_ode_step),
    make_family("bio_mm_enzyme_model", _DOM, _SUB, "physical_model", 2, _mm_enzyme_model),
    make_family("bio_repair_mm_sign", _DOM, _SUB, "bug_repair", 2, _repair_mm_sign),
)
