"""Membrane Nernst biophysics, Kleiber allometric scaling, PK clearance, and flux unit-repair families.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_choice, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "biology", "enzyme_biophysics"
_R_GAS = 8.31446261815324
_FARADAY = 96485.33212


def _nernst_ratio_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    z_ion = split_choice(rng, split, (1, 2), (3, -1))
    temp = split_uniform(rng, split, (295.0, 312.0), (315.0, 330.0), decimals=1)
    co = split_uniform(rng, split, (80.0, 160.0), (180.0, 300.0), decimals=1)
    ci = split_uniform(rng, split, (5.0, 25.0), (30.0, 60.0), decimals=1)
    exp = (_R_GAS * temp / (z_ion * _FARADAY)) * math.log(co / ci)
    spec = (
        f"spec NernstDeriveSpec {{\n"
        f"    derive nernst_eq(T: K, c_out: mol/m^3, c_in: mol/m^3) -> V\n"
        f"        requires: T > 0 K, c_out > 0 mol/m^3, c_in > 0 mol/m^3\n"
        f"        ensures: result == (R * T / ({z_ion} * 96485.33212 C/mol)) * ln(c_out / c_in);\n"
        f"    property: abs(nernst_eq({fmt(temp)} K, {fmt(co)} mol/m^3, {fmt(ci)} mol/m^3) - ({fmt(exp, 9)} V)) < 1e-4 V;\n"
        f"}}\n"
    )
    ref = (
        f"implements NernstDeriveSpec;\n"
        f"derive nernst_eq(T: K, c_out: mol/m^3, c_in: mol/m^3) -> V\n"
        f"    requires: T > 0 K, c_out > 0 mol/m^3, c_in > 0 mol/m^3\n"
        f"    ensures: result == (R * T / ({z_ion} * 96485.33212 C/mol)) * ln(c_out / c_in)\n"
        f"{{\n"
        f"    step ratio = c_out / c_in by: definition;\n"
        f"    step v_th = R * T / ({z_ion} * 96485.33212 C/mol) by: definition;\n"
        f"    step v_m = v_th * ln(ratio) by: algebra;\n"
        f"    step = (R * T / ({z_ion} * 96485.33212 C/mol)) * ln(c_out / c_in) by: algebra;\n"
        f"    conclude v_m\n"
        f"}}\n"
    )
    d1 = ref.replace("c_out / c_in", "c_in / c_out")
    d2 = (
        f"implements NernstDeriveSpec;\n"
        f"derive nernst_eq(T: K, c_out: mol/m^3, c_in: mol/m^3) -> V requires: T > 0 K, c_out > 0 mol/m^3, c_in > 0 mol/m^3 {{\n"
        f"    step v_m = (R * T / ({z_ion} * 96485.33212 C/mol)) * ln(c_out / c_in) by: definition;\n    conclude v_m\n}}\n"
    )
    return make_task(
        family_id="bio_nernst_ratio_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Derive Nernst equilibrium potential for ion valence `z = {z_ion}` at `T = {fmt(temp)} K` (`c_out = {fmt(co)}`, `c_in = {fmt(ci)} mol/m^3`) using `R` and `ln(c_out / c_in)`.",
        spec_source=spec, reference_source=ref, entry_fn="nernst_eq",
        sample_inputs={"T": qty(temp, "K"), "c_out": qty(co, "mol/m^3"), "c_in": qty(ci, "mol/m^3")},
        expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"z_ion": z_ion, "T": temp, "c_out": co, "c_in": ci},
    )


def _allometric_kleiber_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k_kl = split_uniform(rng, split, (2.5, 4.5), (5.0, 8.5), decimals=2)
    m_b = split_uniform(rng, split, (1.0, 40.0), (60.0, 250.0), decimals=1)
    exp = k_kl * (m_b ** 0.75)
    spec = (
        f"spec KleiberSpec {{\n"
        f"    fn basal_power(m_body: kg) -> W\n"
        f"        requires: m_body > 0 kg\n"
        f"        ensures: result / m_body^(3/4) == {fmt(k_kl)} W/kg^(3/4);\n"
        f"    property: abs(basal_power({fmt(m_b)} kg) - {fmt(exp, 9)} W) < {fmt(max(1e-4, 1e-4 * exp), 4)} W;\n"
        f"}}\n"
    )
    ref = f"implements KleiberSpec;\nfn basal_power(m_body: kg) -> W {{ {fmt(k_kl)} W/kg^(3/4) * m_body^(3/4) }}\n"
    d1 = f"implements KleiberSpec;\nfn basal_power(m_body: kg) -> W {{ {fmt(k_kl)} W/kg * m_body }}\n"
    d2 = f"implements KleiberSpec;\nfn basal_power(m_body: kg) -> W {{ {fmt(k_kl + 1.0)} W/kg^(3/4) * m_body^(3/4) }}\n"
    return make_task(
        family_id="bio_allometric_kleiber_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Synthesize `fn basal_power(m_body: kg) -> W` with fractional unit `kg^(3/4)` and Kleiber factor `{fmt(k_kl)} W/kg^(3/4)` (probe `m_body = {fmt(m_b)} kg`).",
        spec_source=spec, reference_source=ref, entry_fn="basal_power",
        sample_inputs={"m_body": qty(m_b, "kg")}, expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"k_kleiber": k_kl, "m_body": m_b},
    )


def _nernst_potential_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    z_ion = split_choice(rng, split, (1, 2), (-1, -2))
    temp = split_uniform(rng, split, (293.0, 310.0), (312.0, 325.0), decimals=1)
    co = split_uniform(rng, split, (100.0, 150.0), (160.0, 240.0), decimals=1)
    ci = split_uniform(rng, split, (4.0, 18.0), (22.0, 45.0), decimals=1)
    exp = (_R_GAS * temp / (z_ion * _FARADAY)) * math.log(co / ci)
    spec = (
        f"spec NernstFnSpec {{\n"
        f"    fn membrane_v(T: K, c_out: mol/m^3, c_in: mol/m^3) -> V\n"
        f"        requires: T > 0 K, c_out > 0 mol/m^3, c_in > 0 mol/m^3\n"
        f"        ensures: result * ({z_ion} * 96485.33212 C/mol) == R * T * ln(c_out / c_in);\n"
        f"    property: abs(membrane_v({fmt(temp)} K, {fmt(co)} mol/m^3, {fmt(ci)} mol/m^3) - ({fmt(exp, 9)} V)) < 1e-4 V;\n"
        f"}}\n"
    )
    ref = f"implements NernstFnSpec;\nfn membrane_v(T: K, c_out: mol/m^3, c_in: mol/m^3) -> V {{ (R * T / ({z_ion} * 96485.33212 C/mol)) * ln(c_out / c_in) }}\n"
    d1 = ref.replace("c_out / c_in", "c_in / c_out")
    d2 = "implements NernstFnSpec;\nfn membrane_v(T: K, c_out: mol/m^3, c_in: mol/m^3) -> V { 0 V }\n"
    return make_task(
        family_id="bio_nernst_potential_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Implement `fn membrane_v` computing Nernst potential (`V`) with built-in `R` for valence `z = {z_ion}` at `T = {fmt(temp)} K` (`c_out = {fmt(co)}`, `c_in = {fmt(ci)} mol/m^3`).",
        spec_source=spec, reference_source=ref, entry_fn="membrane_v",
        sample_inputs={"T": qty(temp, "K"), "c_out": qty(co, "mol/m^3"), "c_in": qty(ci, "mol/m^3")},
        expected_output=exp,
        dummy_candidates=(d1, d2), parameters={"z_ion": z_ion, "T": temp, "c_out": co, "c_in": ci},
    )


def _pk_clearance_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    v_dist = split_uniform(rng, split, (0.01, 0.04), (0.05, 0.12), decimals=3)
    cl = split_uniform(rng, split, (1e-5, 5e-5), (6e-5, 2e-4), decimals=6)
    c0 = split_uniform(rng, split, (2.0, 8.0), (10.0, 25.0), decimals=2)
    t_val = split_uniform(rng, split, (100.0, 600.0), (800.0, 2000.0), decimals=0)
    exp = c0 * math.exp(-(cl / v_dist) * t_val)
    spec = (
        f"spec PKClearanceSpec {{\n"
        f"    fn plasma_conc(conc0: mol/m^3, cl_rate: m^3/s, t: s) -> mol/m^3\n"
        f"        requires: conc0 > 0 mol/m^3, cl_rate > 0 m^3/s, t >= 0 s\n"
        f"        ensures: result * exp((cl_rate / {fmt(v_dist)} m^3) * t) == conc0;\n"
        f"    property: abs(plasma_conc({fmt(c0)} mol/m^3, {fmt(cl)} m^3/s, {fmt(t_val)} s) - {fmt(exp, 9)} mol/m^3) < {fmt(max(1e-4, 1e-4 * exp), 4)} mol/m^3;\n"
        f"}}\n"
    )
    ref = f"implements PKClearanceSpec;\nfn plasma_conc(conc0: mol/m^3, cl_rate: m^3/s, t: s) -> mol/m^3 {{ conc0 * exp(-(cl_rate / {fmt(v_dist)} m^3) * t) }}\n"
    d1 = ref.replace("-(cl_rate", "(cl_rate")
    d2 = "implements PKClearanceSpec;\nfn plasma_conc(conc0: mol/m^3, cl_rate: m^3/s, t: s) -> mol/m^3 { conc0 }\n"
    return make_task(
        family_id="bio_pk_clearance_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Implement one-compartment PK clearance `fn plasma_conc` for `V_d = {fmt(v_dist)} m^3` (probe `conc0 = {fmt(c0)}`, `cl = {fmt(cl)} m^3/s`, `t = {fmt(t_val)} s`).",
        spec_source=spec, reference_source=ref, entry_fn="plasma_conc",
        sample_inputs={"conc0": qty(c0, "mol/m^3"), "cl_rate": qty(cl, "m^3/s"), "t": qty(t_val, "s")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"v_dist": v_dist, "cl_rate": cl, "conc0": c0, "t": t_val},
    )


def _membrane_nernst_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t_max = split_uniform(rng, split, (320.0, 340.0), (350.0, 380.0), decimals=0)
    t_val = split_uniform(rng, split, (290.0, 310.0), (315.0, 335.0), decimals=1)
    co = split_uniform(rng, split, (100.0, 150.0), (160.0, 220.0), decimals=1)
    ci = split_uniform(rng, split, (10.0, 20.0), (25.0, 45.0), decimals=1)
    fld = (
        f"field AxonMembrane {{\n"
        f"    T: K; c_out: mol/m^3; c_in: mol/m^3; z_ion: 1; F_faraday: C/mol; V_mem: V;\n"
        f"    regime: T > 0; regime: c_out > 0; regime: c_in > 0; regime: F_faraday > 0; assume: T < {fmt(t_max)} K;\n"
        f"}}\n"
    )
    base_p = f"T = {fmt(t_val)} K, c_out = {fmt(co)} mol/m^3, c_in = {fmt(ci)} mol/m^3, z_ion = 1, F_faraday = 96485.33212 C/mol"
    spec = (
        f"spec AxonSpec {{\n{fld}"
        f"    system SodiumEq : AxonMembrane {{\n"
        f"        params: {base_p};\n"
        f"        eq: V_mem * z_ion * F_faraday = R * T * ln(c_out / c_in);\n    }}\n"
        f"    invariant: V_mem * z_ion * F_faraday == R * T * ln(c_out / c_in);\n"
        f"}}\n"
    )
    ref = (
        f"implements AxonSpec;\n{fld}"
        f"system SodiumEq : AxonMembrane {{\n"
        f"    params: {base_p}, V_mem = (R * T / (z_ion * F_faraday)) * ln(c_out / c_in);\n"
        f"    eq: V_mem * z_ion * F_faraday = R * T * ln(c_out / c_in);\n}}\n"
    )
    d1 = ref.replace(f"T = {fmt(t_val)} K", f"T = {fmt(t_max + 40.0)} K")
    d2 = (
        f"implements AxonSpec;\n{fld}"
        f"system SodiumEq : AxonMembrane {{\n"
        f"    params: T = 1 K, c_out = 1 mol/m^3, c_in = 1 mol/m^3, z_ion = 1, F_faraday = 1 C/mol, V_mem = 0 V;\n"
        f"    eq: V_mem * z_ion * F_faraday = R * T * ln(c_out / c_in);\n}}\n"
    )
    return make_task(
        family_id="bio_membrane_nernst_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Model axonal Nernst equilibrium in `system SodiumEq` (`T = {fmt(t_val)} K < {fmt(t_max)} K`, `c_out = {fmt(co)}`, `c_in = {fmt(ci)} mol/m^3`).",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"T_max": t_max, "T": t_val, "c_out": co, "c_in": ci},
    )


def _fick_membrane_flux_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    c_max = split_uniform(rng, split, (120.0, 240.0), (300.0, 500.0), decimals=0)
    co = split_uniform(rng, split, (40.0, 100.0), (120.0, 250.0), decimals=1)
    ci = split_uniform(rng, split, (5.0, 20.0), (25.0, 60.0), decimals=1)
    fld = (
        f"field PassiveMembrane {{\n"
        f"    P_perm: m/s; c_out: mol/m^3; c_in: mol/m^3; J_flux: mol/(m^2*s);\n"
        f"    regime: P_perm > 0; regime: c_out >= 0; regime: c_in >= 0; assume: c_out < {fmt(c_max)} mol/m^3;\n"
        f"}}\n"
    )
    base_p = f"P_perm = 1e-6 m/s, c_out = {fmt(co)} mol/m^3, c_in = {fmt(ci)} mol/m^3"
    spec = (
        f"spec PassiveFluxSpec {{\n{fld}"
        f"    system Bilayer : PassiveMembrane {{\n"
        f"        params: {base_p};\n"
        f"        eq: J_flux = P_perm * (c_out - c_in);\n    }}\n"
        f"    invariant: J_flux == P_perm * (c_out - c_in);\n"
        f"}}\n"
    )
    ref = (
        f"implements PassiveFluxSpec;\n{fld}"
        f"system Bilayer : PassiveMembrane {{\n"
        f"    params: {base_p}, J_flux = P_perm * (c_out - c_in);\n"
        f"    eq: J_flux = P_perm * (c_out - c_in);\n}}\n"
    )
    d1 = ref.replace(f"c_out = {fmt(co)} mol/m^3", f"c_out = {fmt(c_max + 80.0)} mol/m^3")
    d2 = (
        f"implements PassiveFluxSpec;\n{fld}"
        f"system Bilayer : PassiveMembrane {{\n"
        f"    params: P_perm = 1 m/s, c_out = 0 mol/m^3, c_in = 0 mol/m^3, J_flux = 0 mol/(m^2*s);\n"
        f"    eq: J_flux = P_perm * (c_out - c_in);\n}}\n"
    )
    return make_task(
        family_id="bio_fick_membrane_flux_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Define passive bilayer transport `system Bilayer` (`c_out = {fmt(co)} < {fmt(c_max)}`, `c_in = {fmt(ci)} mol/m^3`) enforcing `J_flux = P_perm * (c_out - c_in)`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"c_max": c_max, "c_out": co, "c_in": ci},
    )


def _repair_flux_unit(rng: random.Random, split: Split, idx: int) -> SpecTask:
    p_perm = split_uniform(rng, split, (1e-6, 5e-6), (7e-6, 2e-5), decimals=7)
    dc = split_uniform(rng, split, (10.0, 50.0), (60.0, 150.0), decimals=1)
    exp = p_perm * dc
    spec = (
        f"spec FixFluxUnitSpec {{\n"
        f"    fn membrane_flux(delta_c: mol/m^3) -> mol/(m^2*s)\n"
        f"        requires: delta_c > 0 mol/m^3\n"
        f"        ensures: result / delta_c == {fmt(p_perm)} m/s;\n"
        f"    property: abs(membrane_flux({fmt(dc)} mol/m^3) - {fmt(exp, 9)} mol/(m^2*s)) < {fmt(max(1e-9, 1e-4 * exp), 4)} mol/(m^2*s);\n"
        f"}}\n"
    )
    ref = f"implements FixFluxUnitSpec;\nfn membrane_flux(delta_c: mol/m^3) -> mol/(m^2*s) {{ {fmt(p_perm)} m/s * delta_c }}\n"
    starter = f"implements FixFluxUnitSpec;\nfn membrane_flux(delta_c: mol/m^2) -> mol/(m^2*s) {{ {fmt(p_perm)} m/s * delta_c }}\n"
    d1 = "implements FixFluxUnitSpec;\nfn membrane_flux(delta_c: mol/m^3) -> mol/(m^2*s) { 0 mol/(m^2*s) }\n"
    return make_task(
        family_id="bio_repair_flux_unit", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Repair the parameter unit mismatch (`mol/m^2` -> `mol/m^3`) in `fn membrane_flux` (`P = {fmt(p_perm)} m/s`, probe `delta_c = {fmt(dc)} mol/m^3`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="membrane_flux",
        sample_inputs={"delta_c": qty(dc, "mol/m^3")}, expected_output=exp, dummy_candidates=(d1,),
        parameters={"P_perm": p_perm, "delta_c": dc},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("bio_nernst_ratio_derive", _DOM, _SUB, "derive_proof", 3, _nernst_ratio_derive),
    make_family("bio_allometric_kleiber_fn", _DOM, _SUB, "fn_synthesis", 2, _allometric_kleiber_fn),
    make_family("bio_nernst_potential_fn", _DOM, _SUB, "fn_synthesis", 2, _nernst_potential_fn, eval_only=True),
    make_family("bio_pk_clearance_fn", _DOM, _SUB, "fn_synthesis", 2, _pk_clearance_fn),
    make_family("bio_membrane_nernst_model", _DOM, _SUB, "physical_model", 3, _membrane_nernst_model),
    make_family("bio_fick_membrane_flux_model", _DOM, _SUB, "physical_model", 2, _fick_membrane_flux_model, eval_only=True),
    make_family("bio_repair_flux_unit", _DOM, _SUB, "bug_repair", 2, _repair_flux_unit),
)
