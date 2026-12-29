"""Chemical equilibria, Henderson-Hasselbalch buffers, Gibbs energy, and regime/derive repairs.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "chemistry", "kinetics_equilibria"
_R_GAS = 8.31446261815324


def _henderson_hasselbalch_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    pka = split_uniform(rng, split, (3.2, 5.4), (6.2, 9.2), decimals=2)
    cb = split_uniform(rng, split, (10.0, 50.0), (60.0, 120.0), decimals=1)
    ca = split_uniform(rng, split, (10.0, 40.0), (50.0, 100.0), decimals=1)
    exp = pka + math.log10(cb / ca)
    spec = (
        f"spec BufferPhSpec {{\n"
        f"    derive buffer_ph(c_base: mol/m^3, c_acid: mol/m^3) -> 1\n"
        f"        requires: c_base > 0 mol/m^3, c_acid > 0 mol/m^3\n"
        f"        ensures: result == {fmt(pka)} + ln(c_base / c_acid) / ln(10);\n"
        f"    property: abs(buffer_ph({fmt(cb)} mol/m^3, {fmt(ca)} mol/m^3) - {fmt(exp, 9)}) < 1e-4;\n"
        f"}}\n"
    )
    ref = (
        f"implements BufferPhSpec;\n"
        f"derive buffer_ph(c_base: mol/m^3, c_acid: mol/m^3) -> 1\n"
        f"    requires: c_base > 0 mol/m^3, c_acid > 0 mol/m^3\n"
        f"    ensures: result == {fmt(pka)} + ln(c_base / c_acid) / ln(10)\n"
        f"{{\n"
        f"    step ratio = c_base / c_acid by: definition;\n"
        f"    step pH = {fmt(pka)} + log10(ratio) by: definition;\n"
        f"    step = {fmt(pka)} + ln(c_base / c_acid) / ln(10) by: algebra;\n"
        f"    conclude pH\n"
        f"}}\n"
    )
    d1 = ref.replace("c_base / c_acid", "c_acid / c_base")
    d2 = (
        f"implements BufferPhSpec;\n"
        f"derive buffer_ph(c_base: mol/m^3, c_acid: mol/m^3) -> 1 requires: c_base > 0 mol/m^3, c_acid > 0 mol/m^3 {{\n"
        f"    step pH = {fmt(pka)} + ln(c_base / c_acid) / ln(10) by: definition;\n    conclude pH\n}}\n"
    )
    return make_task(
        family_id="chem_henderson_hasselbalch_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Prove Henderson-Hasselbalch `buffer_ph` for `pKa = {fmt(pka)}` (probe `c_base = {fmt(cb)}`, `c_acid = {fmt(ca)} mol/m^3`) relating `log10(c_base / c_acid)` and `ln`.",
        spec_source=spec, reference_source=ref, entry_fn="buffer_ph",
        sample_inputs={"c_base": qty(cb, "mol/m^3"), "c_acid": qty(ca, "mol/m^3")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"pKa": pka, "c_base": cb, "c_acid": ca},
    )


def _gibbs_quotient_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    dg0 = split_uniform(rng, split, (-30000.0, -5000.0), (5000.0, 25000.0), decimals=0)
    temp = split_uniform(rng, split, (290.0, 330.0), (350.0, 420.0), decimals=1)
    q_val = split_uniform(rng, split, (0.2, 2.5), (3.0, 12.0), decimals=2)
    exp = dg0 + _R_GAS * temp * math.log(q_val)
    spec = (
        f"spec GibbsSpec {{\n"
        f"    fn reaction_dg(T: K, Q_rxn: 1) -> J/mol\n"
        f"        requires: T > 0 K, Q_rxn > 0\n"
        f"        ensures: result - R * T * ln(Q_rxn) == {fmt(dg0)} J/mol;\n"
        f"    property: abs(reaction_dg({fmt(temp)} K, {fmt(q_val)}) - ({fmt(exp, 9)} J/mol)) < {fmt(max(1e-2, 1e-4 * abs(exp)), 4)} J/mol;\n"
        f"}}\n"
    )
    ref = f"implements GibbsSpec;\nfn reaction_dg(T: K, Q_rxn: 1) -> J/mol {{ {fmt(dg0)} J/mol + R * T * ln(Q_rxn) }}\n"
    d1 = f"implements GibbsSpec;\nfn reaction_dg(T: K, Q_rxn: 1) -> J/mol {{ {fmt(dg0)} J/mol - R * T * ln(Q_rxn) }}\n"
    d2 = f"implements GibbsSpec;\nfn reaction_dg(T: K, Q_rxn: 1) -> J/mol {{ {fmt(dg0)} J/mol }}\n"
    return make_task(
        family_id="chem_gibbs_quotient_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Implement `fn reaction_dg(T: K, Q_rxn: 1) -> J/mol` using built-in `R` for standard free energy `{fmt(dg0)} J/mol` (probe `T = {fmt(temp)} K`, `Q_rxn = {fmt(q_val)}`).",
        spec_source=spec, reference_source=ref, entry_fn="reaction_dg",
        sample_inputs={"T": qty(temp, "K"), "Q_rxn": q_val},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"dG0": dg0, "T": temp, "Q_rxn": q_val},
    )


def _consecutive_rxn_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t_max = split_uniform(rng, split, (600.0, 900.0), (1100.0, 1500.0), decimals=0)
    t_val = split_uniform(rng, split, (300.0, 450.0), (500.0, 800.0), decimals=1)
    ea = split_uniform(rng, split, (3.0e4, 4.5e4), (5.0e4, 7.0e4), decimals=0)
    fld = (
        f"field KineticCell {{\n"
        f"    T: K; A_pre: s^-1; Ea: J/mol; k_rate: s^-1; t_half: s;\n"
        f"    regime: T > 0; regime: A_pre > 0; regime: Ea > 0; regime: k_rate > 0; regime: t_half > 0; assume: T < {fmt(t_max)} K;\n"
        f"}}\n"
    )
    base_p = f"T = {fmt(t_val)} K, A_pre = 1e6 s^-1, Ea = {fmt(ea)} J/mol"
    spec = (
        f"spec KineticCellSpec {{\n{fld}"
        f"    system Reactor : KineticCell {{\n"
        f"        params: {base_p};\n"
        f"        eq: k_rate = A_pre * exp(-Ea / (R * T));\n"
        f"        eq: t_half * k_rate = ln(2);\n    }}\n"
        f"    invariant: k_rate == A_pre * exp(-Ea / (R * T));\n"
        f"    invariant: t_half * k_rate == ln(2);\n"
        f"}}\n"
    )
    ref = (
        f"implements KineticCellSpec;\n{fld}"
        f"system Reactor : KineticCell {{\n"
        f"    params: {base_p}, k_rate = A_pre * exp(-Ea / (R * T)), t_half = ln(2) / k_rate;\n"
        f"    eq: k_rate = A_pre * exp(-Ea / (R * T));\n"
        f"    eq: t_half * k_rate = ln(2);\n}}\n"
    )
    d1 = ref.replace(f"T = {fmt(t_val)} K", f"T = {fmt(t_max + 200.0)} K")
    d2 = (
        f"implements KineticCellSpec;\n{fld}"
        f"system Reactor : KineticCell {{\n"
        f"    params: T = 1 K, A_pre = 1 s^-1, Ea = 1 J/mol, k_rate = A_pre * exp(-Ea / (R * T)), t_half = ln(2) / k_rate;\n"
        f"    eq: k_rate = A_pre * exp(-Ea / (R * T));\n"
        f"    eq: t_half * k_rate = ln(2);\n}}\n"
    )
    return make_task(
        family_id="chem_consecutive_rxn_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Instantiate `field KineticCell` and `system Reactor` (`T = {fmt(t_val)} K < {fmt(t_max)} K`, `Ea = {fmt(ea)} J/mol`) linking Arrhenius `k_rate` and `t_half`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"T_max": t_max, "T": t_val, "Ea": ea},
    )


def _equilibrium_system(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t_max = split_uniform(rng, split, (500.0, 800.0), (1000.0, 1400.0), decimals=0)
    t_val = split_uniform(rng, split, (290.0, 380.0), (420.0, 650.0), decimals=1)
    k_eq = split_uniform(rng, split, (1.5, 12.0), (15.0, 80.0), decimals=2)
    fld = (
        f"field ChemEqField {{\n"
        f"    T: K; K_eq: 1; dG0: J/mol;\n"
        f"    regime: T > 0; regime: K_eq > 0; assume: T < {fmt(t_max)} K;\n"
        f"}}\n"
    )
    base_p = f"T = {fmt(t_val)} K, K_eq = {fmt(k_eq)}"
    spec = (
        f"spec ChemEqSpec {{\n{fld}"
        f"    system EqVessel : ChemEqField {{\n"
        f"        params: {base_p};\n"
        f"        eq: dG0 = -R * T * ln(K_eq);\n    }}\n"
        f"    invariant: dG0 == -R * T * ln(K_eq);\n"
        f"}}\n"
    )
    ref = (
        f"implements ChemEqSpec;\n{fld}"
        f"system EqVessel : ChemEqField {{\n"
        f"    params: {base_p}, dG0 = -R * T * ln(K_eq);\n"
        f"    eq: dG0 = -R * T * ln(K_eq);\n}}\n"
    )
    d1 = ref.replace(f"T = {fmt(t_val)} K", f"T = {fmt(t_max + 150.0)} K")
    d2 = (
        f"implements ChemEqSpec;\n{fld}"
        f"system EqVessel : ChemEqField {{\n"
        f"    params: T = 1 K, K_eq = 1, dG0 = 0 J/mol;\n"
        f"    eq: dG0 = -R * T * ln(K_eq);\n}}\n"
    )
    return make_task(
        family_id="chem_equilibrium_system", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Build `field ChemEqField` and `system EqVessel` (`T = {fmt(t_val)} K < {fmt(t_max)} K`, `K_eq = {fmt(k_eq)}`) enforcing `dG0 = -R * T * ln(K_eq)`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"T_max": t_max, "T": t_val, "K_eq": k_eq},
    )


def _repair_decay_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k_val = split_uniform(rng, split, (0.15, 0.55), (0.7, 1.4), decimals=2)
    c0 = split_uniform(rng, split, (1.0, 4.0), (5.0, 10.0), decimals=2)
    t_val = split_uniform(rng, split, (1.0, 3.0), (3.5, 6.0), decimals=2)
    exp = c0 * math.exp(-k_val * t_val)
    spec = (
        f"spec FixDecaySpec {{\n"
        f"    fn reactant_conc(conc0: mol/m^3, t: s) -> mol/m^3\n"
        f"        requires: conc0 > 0 mol/m^3, t >= 0 s\n"
        f"        ensures: result * exp({fmt(k_val)} s^-1 * t) == conc0;\n"
        f"    property: abs(reactant_conc({fmt(c0)} mol/m^3, {fmt(t_val)} s) - {fmt(exp, 9)} mol/m^3) < {fmt(max(1e-4, 1e-4 * exp), 4)} mol/m^3;\n"
        f"}}\n"
    )
    ref = f"implements FixDecaySpec;\nfn reactant_conc(conc0: mol/m^3, t: s) -> mol/m^3 {{ conc0 * exp(-{fmt(k_val)} s^-1 * t) }}\n"
    starter = ref.replace(f"-{fmt(k_val)}", f"{fmt(k_val)}")
    d1 = "implements FixDecaySpec;\nfn reactant_conc(conc0: mol/m^3, t: s) -> mol/m^3 { conc0 }\n"
    return make_task(
        family_id="chem_repair_decay_sign", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Repair the exponential growth sign bug in `fn reactant_conc` (`k = {fmt(k_val)} s^-1`, probe `conc0 = {fmt(c0)} mol/m^3`, `t = {fmt(t_val)} s`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="reactant_conc",
        sample_inputs={"conc0": qty(c0, "mol/m^3"), "t": qty(t_val, "s")},
        expected_output=exp, dummy_candidates=(d1,),
        parameters={"k_rate": k_val, "conc0": c0, "t": t_val},
    )


def _repair_temp_regime(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t_max = split_uniform(rng, split, (450.0, 700.0), (800.0, 1100.0), decimals=0)
    k_eq = split_uniform(rng, split, (2.0, 8.0), (10.0, 30.0), decimals=1)
    t_good, t_bad = round(t_max * 0.7, 1), round(t_max + 120.0, 1)
    fld = (
        f"field IdealEqField {{\n"
        f"    T: K; K_eq: 1; dG0: J/mol;\n"
        f"    regime: T > 0; regime: K_eq > 0; assume: T < {fmt(t_max)} K;\n"
        f"}}\n"
    )
    spec = (
        f"spec FixTempSpec {{\n{fld}"
        f"    system ReactorEq : IdealEqField {{\n"
        f"        params: K_eq = {fmt(k_eq)};\n"
        f"        eq: dG0 = -R * T * ln(K_eq);\n    }}\n"
        f"    invariant: T == {fmt(t_good)} K;\n"
        f"    invariant: dG0 == -R * T * ln(K_eq);\n"
        f"}}\n"
    )
    ref = (
        f"implements FixTempSpec;\n{fld}"
        f"system ReactorEq : IdealEqField {{\n"
        f"    params: T = {fmt(t_good)} K, K_eq = {fmt(k_eq)}, dG0 = -R * T * ln(K_eq);\n"
        f"    eq: dG0 = -R * T * ln(K_eq);\n}}\n"
    )
    starter = ref.replace(f"T = {fmt(t_good)} K", f"T = {fmt(t_bad)} K")
    d1 = (
        f"implements FixTempSpec;\n{fld}"
        f"system ReactorEq : IdealEqField {{\n"
        f"    params: T = 1 K, K_eq = 1, dG0 = 0 J/mol;\n"
        f"    eq: dG0 = -R * T * ln(K_eq);\n}}\n"
    )
    return make_task(
        family_id="chem_repair_temp_regime", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Repair `system ReactorEq` (`K_eq = {fmt(k_eq)}`) where `T = {fmt(t_bad)} K` violates `assume: T < {fmt(t_max)} K` (target `T = {fmt(t_good)} K`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn=None, dummy_candidates=(d1,),
        parameters={"T_max": t_max, "K_eq": k_eq, "T_bad": t_bad, "T_good": t_good},
    )


def _repair_halflife_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    mult = split_int(rng, split, (2, 8), (9, 18))
    k_val = split_uniform(rng, split, (0.1, 0.8), (1.0, 4.0), decimals=2)
    exp = mult * math.log(2.0) / k_val
    spec = (
        f"spec FixDeriveSpec {{\n"
        f"    derive n_half_lives(k_rate: s^-1) -> s\n"
        f"        requires: k_rate > 0 s^-1\n"
        f"        ensures: result == {mult} * ln(2) / k_rate;\n"
        f"    property: abs(n_half_lives({fmt(k_val)} s^-1) - {fmt(exp, 9)} s) < {fmt(max(1e-4, 1e-4 * exp), 4)} s;\n"
        f"}}\n"
    )
    ref = (
        f"implements FixDeriveSpec;\n"
        f"derive n_half_lives(k_rate: s^-1) -> s\n"
        f"    requires: k_rate > 0 s^-1\n"
        f"    ensures: result == {mult} * ln(2) / k_rate\n"
        f"{{\n"
        f"    step t1 = ln(2) / k_rate by: definition;\n"
        f"    step tn = {mult} * t1 by: algebra;\n"
        f"    step = {mult} * ln(2) / k_rate by: algebra;\n"
        f"    conclude tn\n"
        f"}}\n"
    )
    starter = ref.replace(f"step = {mult} * ln(2) / k_rate by: algebra;", f"step = {mult + 1} * ln(2) / k_rate by: algebra;")
    d1 = (
        f"implements FixDeriveSpec;\n"
        f"derive n_half_lives(k_rate: s^-1) -> s requires: k_rate > 0 s^-1 {{\n"
        f"    step tn = {mult} * ln(2) / k_rate by: definition;\n    conclude tn\n}}\n"
    )
    return make_task(
        family_id="chem_repair_halflife_derive", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Repair the broken algebra step in `derive n_half_lives` for {mult} half-lives (probe `k_rate = {fmt(k_val)} s^-1`) under `spec FixDeriveSpec`.",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="n_half_lives",
        sample_inputs={"k_rate": qty(k_val, "s^-1")}, expected_output=exp,
        dummy_candidates=(d1,), parameters={"mult": mult, "k_rate": k_val},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("chem_henderson_hasselbalch_derive", _DOM, _SUB, "derive_proof", 3, _henderson_hasselbalch_derive, eval_only=True),
    make_family("chem_gibbs_quotient_fn", _DOM, _SUB, "fn_synthesis", 2, _gibbs_quotient_fn, eval_only=True),
    make_family("chem_consecutive_rxn_model", _DOM, _SUB, "physical_model", 3, _consecutive_rxn_model),
    make_family("chem_equilibrium_system", _DOM, _SUB, "physical_model", 3, _equilibrium_system),
    make_family("chem_repair_decay_sign", _DOM, _SUB, "bug_repair", 2, _repair_decay_sign),
    make_family("chem_repair_temp_regime", _DOM, _SUB, "bug_repair", 2, _repair_temp_regime),
    make_family("chem_repair_halflife_derive", _DOM, _SUB, "bug_repair", 3, _repair_halflife_derive, eval_only=True),
)
