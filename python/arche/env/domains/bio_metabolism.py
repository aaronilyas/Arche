"""Enzyme conformational Wegscheider cycles, allometric models, and biophysical bug-repair families.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "biology", "enzyme_biophysics"


def _enzyme_wegscheider_net(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k1 = split_int(rng, split, (2, 14), (15, 34))
    k2 = split_int(rng, split, (2, 12), (13, 30))
    kr3 = k1 * k2
    spec = (
        f"spec EnzymeCycleSpec {{\n"
        f"    network CatalyticCycle {{\n        species E_free, ES_complex, EP_complex;\n"
        f"        rxn bind: E_free <-> ES_complex [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"        rxn cat: ES_complex <-> EP_complex [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"        require: detailed_balance;\n    }}\n"
        f"    fn cat_stoich() -> List<List<rat>>;\n"
        f"    property: len(cat_stoich()[0]) == 3;\n"
        f"    property: cat_stoich()[2][2] == -1;\n"
        f"    property: cat_stoich()[0][2] == 1;\n"
        f"}}\n"
    )
    ref = (
        f"implements EnzymeCycleSpec;\nnetwork CatalyticCycle {{\n    species E_free, ES_complex, EP_complex;\n"
        f"    rxn bind: E_free <-> ES_complex [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"    rxn cat: ES_complex <-> EP_complex [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"    rxn rel: EP_complex <-> E_free [kf = 1 s^-1, kr = {kr3} s^-1];\n"
        f"    require: detailed_balance;\n}}\nfn cat_stoich() -> List<List<rat>> {{ CatalyticCycle.stoichiometry }}\n"
    )
    d1 = ref.replace(f"kr = {kr3} s^-1", f"kr = {kr3 + 1} s^-1")
    d2 = ref.replace(f"    rxn rel: EP_complex <-> E_free [kf = 1 s^-1, kr = {kr3} s^-1];\n", "")
    return make_task(
        family_id="bio_enzyme_wegscheider_net", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Complete reversible enzyme cycle `network CatalyticCycle` (`k1={k1}`, `k2={k2}` s^-1) with `rxn rel` obeying `detailed_balance`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"k1": k1, "k2": k2, "kr3": kr3},
    )


def _allometric_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m_max = split_uniform(rng, split, (200.0, 800.0), (1500.0, 5000.0), decimals=0)
    m_val = split_uniform(rng, split, (10.0, 120.0), (200.0, 900.0), decimals=1)
    k_kl = split_uniform(rng, split, (2.8, 4.2), (4.6, 7.2), decimals=2)
    fld = (
        f"field MetabolicField {{\n"
        f"    k_kleiber: W/kg^(3/4); m_body: kg; P_met: W;\n"
        f"    regime: k_kleiber > 0; regime: m_body > 0; regime: P_met > 0; assume: m_body < {fmt(m_max)} kg;\n"
        f"}}\n"
    )
    base_p = f"k_kleiber = {fmt(k_kl)} W/kg^(3/4), m_body = {fmt(m_val)} kg"
    spec = (
        f"spec MetabolicModelSpec {{\n{fld}"
        f"    system Mammal : MetabolicField {{\n"
        f"        params: {base_p};\n"
        f"        eq: P_met = k_kleiber * m_body^(3/4);\n    }}\n"
        f"    invariant: P_met == k_kleiber * m_body^(3/4);\n"
        f"}}\n"
    )
    ref = (
        f"implements MetabolicModelSpec;\n{fld}"
        f"system Mammal : MetabolicField {{\n"
        f"    params: {base_p}, P_met = k_kleiber * m_body^(3/4);\n"
        f"    eq: P_met = k_kleiber * m_body^(3/4);\n}}\n"
    )
    d1 = ref.replace(f"m_body = {fmt(m_val)} kg", f"m_body = {fmt(m_max + 200.0)} kg")
    d2 = (
        f"implements MetabolicModelSpec;\n{fld}"
        f"system Mammal : MetabolicField {{\n"
        f"    params: k_kleiber = 1 W/kg^(3/4), m_body = 1 kg, P_met = 1 W;\n"
        f"    eq: P_met = k_kleiber * m_body^(3/4);\n}}\n"
    )
    return make_task(
        family_id="bio_allometric_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Build `system Mammal : MetabolicField` (`k_kleiber = {fmt(k_kl)} W/kg^(3/4)`, `m_body = {fmt(m_val)} < {fmt(m_max)} kg`) obeying Kleiber's 3/4 law.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"m_max": m_max, "m_body": m_val, "k_kleiber": k_kl},
    )


def _repair_enzyme_cycle(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k1 = split_int(rng, split, (2, 12), (13, 28))
    k2 = split_int(rng, split, (3, 13), (14, 30))
    err = split_int(rng, split, (1, 7), (8, 18))
    kr3 = k1 * k2
    spec = (
        f"spec FixEnzCycleSpec {{\n"
        f"    network ConformCycle {{\n        species E1, E2, E3;\n"
        f"        rxn r1: E1 <-> E2 [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"        rxn r2: E2 <-> E3 [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"        require: detailed_balance;\n    }}\n"
        f"    fn enz_s() -> List<List<rat>>;\n"
        f"    property: len(enz_s()[0]) == 3;\n"
        f"    property: enz_s()[2][2] == -1;\n"
        f"}}\n"
    )
    ref = (
        f"implements FixEnzCycleSpec;\nnetwork ConformCycle {{\n    species E1, E2, E3;\n"
        f"    rxn r1: E1 <-> E2 [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"    rxn r2: E2 <-> E3 [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"    rxn r3: E3 <-> E1 [kf = 1 s^-1, kr = {kr3} s^-1];\n"
        f"    require: detailed_balance;\n}}\nfn enz_s() -> List<List<rat>> {{ ConformCycle.stoichiometry }}\n"
    )
    starter = ref.replace(f"kr = {kr3} s^-1", f"kr = {kr3 + err} s^-1")
    d1 = ref.replace(f"kr = {kr3} s^-1", f"kr = {kr3 - 1} s^-1")
    return make_task(
        family_id="bio_repair_enzyme_cycle", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Fix the broken detailed-balance rate `kr` (off by +{err}) in 3-state enzyme `network ConformCycle` (`k1={k1}`, `k2={k2}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn=None, dummy_candidates=(d1,),
        parameters={"k1": k1, "k2": k2, "kr3": kr3, "err": err},
    )


def _repair_enzyme_regime(rng: random.Random, split: Split, idx: int) -> SpecTask:
    s_max = split_uniform(rng, split, (60.0, 180.0), (250.0, 500.0), decimals=0)
    vmax = split_uniform(rng, split, (2.0, 5.0), (6.0, 14.0), decimals=1)
    km = split_uniform(rng, split, (2.0, 8.0), (10.0, 25.0), decimals=1)
    s_good, s_bad = round(s_max * 0.5, 1), round(s_max + 90.0, 1)
    fld = (
        f"field AssayField {{\n"
        f"    Vmax: mol/(m^3*s); Km: mol/m^3; S_conc: mol/m^3; v_rxn: mol/(m^3*s);\n"
        f"    regime: Vmax > 0; regime: Km > 0; regime: S_conc >= 0; assume: S_conc < {fmt(s_max)} mol/m^3;\n"
        f"}}\n"
    )
    spec = (
        f"spec FixAssaySpec {{\n{fld}"
        f"    system AssaySys : AssayField {{\n"
        f"        params: Vmax = {fmt(vmax)} mol/(m^3*s), Km = {fmt(km)} mol/m^3;\n"
        f"        eq: v_rxn * (Km + S_conc) = Vmax * S_conc;\n    }}\n"
        f"    invariant: S_conc == {fmt(s_good)} mol/m^3;\n"
        f"    invariant: v_rxn * (Km + S_conc) == Vmax * S_conc;\n"
        f"}}\n"
    )
    ref = (
        f"implements FixAssaySpec;\n{fld}"
        f"system AssaySys : AssayField {{\n"
        f"    params: Vmax = {fmt(vmax)} mol/(m^3*s), Km = {fmt(km)} mol/m^3, S_conc = {fmt(s_good)} mol/m^3, v_rxn = Vmax * S_conc / (Km + S_conc);\n"
        f"    eq: v_rxn * (Km + S_conc) = Vmax * S_conc;\n}}\n"
    )
    starter = ref.replace(f"S_conc = {fmt(s_good)} mol/m^3", f"S_conc = {fmt(s_bad)} mol/m^3")
    d1 = (
        f"implements FixAssaySpec;\n{fld}"
        f"system AssaySys : AssayField {{\n"
        f"    params: Vmax = 1 mol/(m^3*s), Km = 1 mol/m^3, S_conc = 0 mol/m^3, v_rxn = 0 mol/(m^3*s);\n"
        f"    eq: v_rxn * (Km + S_conc) = Vmax * S_conc;\n}}\n"
    )
    return make_task(
        family_id="bio_repair_enzyme_regime", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Repair `system AssaySys` (`Vmax={fmt(vmax)}`, `Km={fmt(km)}`) where `S_conc = {fmt(s_bad)} mol/m^3` violates `assume: S_conc < {fmt(s_max)} mol/m^3` (target `S_conc = {fmt(s_good)} mol/m^3`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn=None, dummy_candidates=(d1,),
        parameters={"S_max": s_max, "Vmax": vmax, "Km": km, "S_bad": s_bad, "S_good": s_good},
    )


def _repair_pk_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k_el = split_uniform(rng, split, (1e-4, 4e-4), (6e-4, 2e-3), decimals=5)
    c0 = split_uniform(rng, split, (2.0, 9.0), (12.0, 30.0), decimals=1)
    t_val = split_uniform(rng, split, (200.0, 800.0), (1000.0, 2400.0), decimals=0)
    exp = c0 * math.exp(-k_el * t_val)
    spec = (
        f"spec FixPKSignSpec {{\n"
        f"    fn drug_conc(conc0: mol/m^3, t: s) -> mol/m^3\n"
        f"        requires: conc0 > 0 mol/m^3, t >= 0 s\n"
        f"        ensures: result * exp({fmt(k_el)} s^-1 * t) == conc0;\n"
        f"    property: abs(drug_conc({fmt(c0)} mol/m^3, {fmt(t_val)} s) - {fmt(exp, 9)} mol/m^3) < {fmt(max(1e-4, 1e-4 * exp), 4)} mol/m^3;\n"
        f"}}\n"
    )
    ref = f"implements FixPKSignSpec;\nfn drug_conc(conc0: mol/m^3, t: s) -> mol/m^3 {{ conc0 * exp(-{fmt(k_el)} s^-1 * t) }}\n"
    starter = ref.replace(f"-{fmt(k_el)}", f"{fmt(k_el)}")
    d1 = "implements FixPKSignSpec;\nfn drug_conc(conc0: mol/m^3, t: s) -> mol/m^3 { conc0 }\n"
    return make_task(
        family_id="bio_repair_pk_sign", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Fix the positive elimination-exponent sign bug in `fn drug_conc` (`k_el = {fmt(k_el)} s^-1`, probe `conc0 = {fmt(c0)}`, `t = {fmt(t_val)} s`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="drug_conc",
        sample_inputs={"conc0": qty(c0, "mol/m^3"), "t": qty(t_val, "s")},
        expected_output=exp, dummy_candidates=(d1,),
        parameters={"k_el": k_el, "conc0": c0, "t": t_val},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("bio_enzyme_wegscheider_net", _DOM, _SUB, "physical_model", 3, _enzyme_wegscheider_net),
    make_family("bio_allometric_model", _DOM, _SUB, "physical_model", 2, _allometric_model),
    make_family("bio_repair_enzyme_cycle", _DOM, _SUB, "bug_repair", 3, _repair_enzyme_cycle, eval_only=True),
    make_family("bio_repair_enzyme_regime", _DOM, _SUB, "bug_repair", 2, _repair_enzyme_regime),
    make_family("bio_repair_pk_sign", _DOM, _SUB, "bug_repair", 2, _repair_pk_sign),
)
