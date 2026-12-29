"""Chemical reaction-network stoichiometry, Wegscheider detailed-balance cycles, and network repairs.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import random

from arche.env.domains._helpers import fmt, make_family, make_task, split_choice, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "chemistry", "stoichiometry_networks"

_COMBUSTION_TRAIN = (
    ("MethaneBurn", "CH4: Methane, O2: Dioxygen, CO2: CarbonDioxide, H2O: Water", (1, "CH4", 2, "O2", 1, "CO2", 2, "H2O"), -1, -2, 1),
    ("HydrogenBurn", "H2: Dihydrogen, O2: Dioxygen, H2O: Water", (2, "H2", 1, "O2", 2, "H2O", 0, ""), -2, -1, 2),
)
_COMBUSTION_EVAL = (
    ("AmmoniaOx", "NH3: Ammonia, O2: Dioxygen, H2O: Water, N2: Dinitrogen", (4, "NH3", 3, "O2", 2, "N2", 6, "H2O"), -4, -3, 6),
    ("SabatierRxn", "CO2: CarbonDioxide, H2: Dihydrogen, CH4: Methane, H2O: Water", (1, "CO2", 4, "H2", 1, "CH4", 2, "H2O"), -1, -4, 1),
)
_IONIC_TRAIN = (
    ("WaterNeut", "molecule SaltA { formula: Na; charge: +1; }", "Hp: Proton, OHm: Hydroxide, H2O: Water", ("Hp", "OHm", "H2O"), -1, -1, 1),
    ("AmmoniumForm", "molecule Ammonium { formula: NH4; charge: +1; }", "NH3: Ammonia, Hp: Proton, NH4p: Ammonium", ("NH3", "Hp", "NH4p"), -1, -1, 1),
)
_IONIC_EVAL = (
    ("CarbProt", "molecule Bicarb { formula: HCO3; charge: -1; }\nmolecule CarbAcid { formula: H2CO3; charge: 0; }", "HCO3m: Bicarb, Hp: Proton, H2CO3: CarbAcid", ("HCO3m", "Hp", "H2CO3"), -1, -1, 1),
    ("SulfProt", "molecule Bisulf { formula: HSO4; charge: -1; }\nmolecule SulfAcid { formula: H2SO4; charge: 0; }", "HSO4m: Bisulf, Hp: Proton, H2SO4: SulfAcid", ("HSO4m", "Hp", "H2SO4"), -1, -1, 1),
)


def _fmt_term(coeff: int, sp: str) -> str:
    return sp if coeff == 1 else f"{coeff} {sp}"


def _combustion_net(rng: random.Random, split: Split, idx: int) -> SpecTask:
    name, full_sp, (c1, s1, c2, s2, p1, sp1, p2, sp2), n0, n1, n2 = split_choice(rng, split, _COMBUSTION_TRAIN, _COMBUSTION_EVAL)
    mult = split_int(rng, split, (1, 18), (20, 50))
    t_k = split_uniform(rng, split, (320.0, 580.0), (620.0, 980.0), decimals=1)
    lhs_ok = f"{_fmt_term(c1 * mult, s1)} + {_fmt_term(c2 * mult, s2)}"
    lhs_bad = f"{_fmt_term(c1 * mult, s1)} + {_fmt_term(c2 * mult + 1, s2)}"
    rhs_ok = _fmt_term(p1 * mult, sp1) if not sp2 else f"{_fmt_term(p1 * mult, sp1)} + {_fmt_term(p2 * mult, sp2)}"
    rxn_ok, rxn_bad = f"{lhs_ok} -> {rhs_ok}", f"{lhs_bad} -> {rhs_ok}"
    extra_mol = "molecule Dinitrogen { formula: N2; charge: 0; }\n" if "N2" in full_sp else ""
    spec = (
        f"import chemistry::stoichiometry;\n{extra_mol}"
        f"spec {name}Spec {{\n"
        f"    network {name} {{\n        species {full_sp};\n        require: element_balance, charge_balance;\n    }}\n"
        f"    fn stoich_matrix() -> List<List<rat>>;\n"
        f"    property: len(stoich_matrix()[0]) == 1;\n"
        f"    property: stoich_matrix()[0][0] == {n0 * mult};\n"
        f"    property: stoich_matrix()[1][0] == {n1 * mult};\n"
        f"    property: stoich_matrix()[2][0] == {n2 * mult};\n"
        f"}}\n"
    )
    ref = (
        f"implements {name}Spec;\nimport chemistry::stoichiometry;\n"
        f"network {name} {{\n    species {full_sp};\n    rxn main: {rxn_ok};\n    require: element_balance, charge_balance;\n}}\n"
        f"fn stoich_matrix() -> List<List<rat>> {{ {name}.stoichiometry }}\n"
    )
    d1 = ref.replace(rxn_ok, rxn_bad)
    d2 = ref.replace(f"    rxn main: {rxn_ok};\n", "")
    return make_task(
        family_id="chem_combustion_net", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Model {mult}x-scaled balanced reaction `network {name}` (at {fmt(t_k)} K) with `require: element_balance, charge_balance;` and expose `{name}.stoichiometry`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"network": name, "scale_mult": mult, "T_K": t_k, "s0": n0 * mult, "s1": n1 * mult, "s2": n2 * mult},
    )


def _acid_base_charge_net(rng: random.Random, split: Split, idx: int) -> SpecTask:
    name, mols, sp_decl, (r1, r2, prod), n0, n1, n2 = split_choice(rng, split, _IONIC_TRAIN, _IONIC_EVAL)
    mult = split_int(rng, split, (1, 16), (18, 45))
    t_k = split_uniform(rng, split, (285.0, 315.0), (325.0, 375.0), decimals=1)
    rxn_ok = f"{_fmt_term(mult, r1)} + {_fmt_term(mult, r2)} -> {_fmt_term(mult, prod)}"
    rxn_bad = f"{_fmt_term(mult, r1)} + {_fmt_term(mult + 1, r2)} -> {_fmt_term(mult, prod)}"
    spec = (
        f"import chemistry::stoichiometry;\n{mols}\n"
        f"spec {name}Spec {{\n"
        f"    network {name} {{\n        species {sp_decl};\n        require: element_balance, charge_balance;\n    }}\n"
        f"    fn ion_stoich() -> List<List<rat>>;\n"
        f"    property: len(ion_stoich()[0]) == 1;\n"
        f"    property: ion_stoich()[0][0] == {n0 * mult};\n"
        f"    property: ion_stoich()[2][0] == {n2 * mult};\n"
        f"}}\n"
    )
    ref = (
        f"implements {name}Spec;\nimport chemistry::stoichiometry;\n"
        f"network {name} {{\n    species {sp_decl};\n    rxn neut: {rxn_ok};\n    require: element_balance, charge_balance;\n}}\n"
        f"fn ion_stoich() -> List<List<rat>> {{ {name}.stoichiometry }}\n"
    )
    d1 = ref.replace(rxn_ok, rxn_bad)
    d2 = ref.replace(f"    rxn neut: {rxn_ok};\n", "")
    return make_task(
        family_id="chem_acid_base_charge_net", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Define {mult}x-scaled charge- and element-balanced ionic `network {name}` (at {fmt(t_k)} K) implementing `spec {name}Spec`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"network": name, "scale_mult": mult, "T_K": t_k, "s0": n0 * mult, "s1": n1 * mult, "s2": n2 * mult},
    )


def _wegscheider_triangle(rng: random.Random, split: Split, idx: int) -> SpecTask:
    kf1 = split_int(rng, split, (2, 12), (13, 28))
    kr1 = split_int(rng, split, (1, 7), (8, 16))
    kf2 = split_int(rng, split, (2, 11), (12, 25))
    kr2 = split_int(rng, split, (1, 6), (7, 15))
    kf3, kr3 = kr1 * kr2, kf1 * kf2
    spec = (
        f"spec TriCycleSpec {{\n"
        f"    network IsoTri {{\n        species A, B, C;\n"
        f"        rxn r1: A <-> B [kf = {kf1} s^-1, kr = {kr1} s^-1];\n"
        f"        rxn r2: B <-> C [kf = {kf2} s^-1, kr = {kr2} s^-1];\n"
        f"        require: detailed_balance;\n    }}\n"
        f"    fn tri_stoich() -> List<List<rat>>;\n"
        f"    property: len(tri_stoich()[0]) == 3;\n"
        f"    property: tri_stoich()[2][2] == -1;\n"
        f"    property: tri_stoich()[0][2] == 1;\n"
        f"}}\n"
    )
    ref = (
        f"implements TriCycleSpec;\nnetwork IsoTri {{\n    species A, B, C;\n"
        f"    rxn r1: A <-> B [kf = {kf1} s^-1, kr = {kr1} s^-1];\n"
        f"    rxn r2: B <-> C [kf = {kf2} s^-1, kr = {kr2} s^-1];\n"
        f"    rxn r3: C <-> A [kf = {kf3} s^-1, kr = {kr3} s^-1];\n"
        f"    require: detailed_balance;\n}}\nfn tri_stoich() -> List<List<rat>> {{ IsoTri.stoichiometry }}\n"
    )
    d1 = ref.replace(f"kr = {kr3} s^-1", f"kr = {kr3 + 1} s^-1")
    d2 = ref.replace(f"    rxn r3: C <-> A [kf = {kf3} s^-1, kr = {kr3} s^-1];\n", "")
    return make_task(
        family_id="chem_wegscheider_triangle", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=5,
        prompt=f"Close reversible triangle `network IsoTri` (`r1` {kf1}/{kr1}, `r2` {kf2}/{kr2} s^-1) with `r3: C <-> A` under `detailed_balance`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"kf1": kf1, "kr1": kr1, "kf2": kf2, "kr2": kr2, "kf3": kf3, "kr3": kr3},
    )


def _wegscheider_square(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k1 = split_int(rng, split, (2, 7), (8, 16))
    k2 = split_int(rng, split, (2, 8), (9, 17))
    k3 = split_int(rng, split, (1, 5), (6, 13))
    kr4 = k1 * k2 * k3
    spec = (
        f"spec SqCycleSpec {{\n"
        f"    network IsoSquare {{\n        species A, B, C, D;\n"
        f"        rxn r1: A <-> B [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"        rxn r2: B <-> C [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"        rxn r3: C <-> D [kf = {k3} s^-1, kr = 1 s^-1];\n"
        f"        require: detailed_balance;\n    }}\n"
        f"    fn sq_stoich() -> List<List<rat>>;\n"
        f"    property: len(sq_stoich()[0]) == 4;\n"
        f"    property: sq_stoich()[3][3] == -1;\n"
        f"    property: sq_stoich()[0][3] == 1;\n"
        f"}}\n"
    )
    ref = (
        f"implements SqCycleSpec;\nnetwork IsoSquare {{\n    species A, B, C, D;\n"
        f"    rxn r1: A <-> B [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"    rxn r2: B <-> C [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"    rxn r3: C <-> D [kf = {k3} s^-1, kr = 1 s^-1];\n"
        f"    rxn r4: D <-> A [kf = 1 s^-1, kr = {kr4} s^-1];\n"
        f"    require: detailed_balance;\n}}\nfn sq_stoich() -> List<List<rat>> {{ IsoSquare.stoichiometry }}\n"
    )
    d1 = ref.replace(f"kr = {kr4} s^-1", f"kr = {kr4 + 2} s^-1")
    d2 = ref.replace(f"    rxn r4: D <-> A [kf = 1 s^-1, kr = {kr4} s^-1];\n", "")
    return make_task(
        family_id="chem_wegscheider_square", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=5,
        prompt=f"Complete 4-species Wegscheider cycle `network IsoSquare` (`k1={k1}`, `k2={k2}`, `k3={k3}` s^-1) with `r4: D <-> A`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"k1": k1, "k2": k2, "k3": k3, "kr4": kr4},
    )


def _beer_lambert_cell_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    a_max = split_uniform(rng, split, (1.2, 2.0), (2.5, 4.0), decimals=1)
    eps = split_uniform(rng, split, (8.0, 20.0), (22.0, 40.0), decimals=1)
    path_m = split_uniform(rng, split, (0.005, 0.012), (0.015, 0.025), decimals=4)
    conc = split_uniform(rng, split, (0.5, 2.5), (3.0, 5.0), decimals=2)
    # Guarantee absorb = eps * path_m * conc < a_max comfortably.
    a_max = round(max(a_max, eps * path_m * conc + 0.5), 2)
    fld = (
        f"field CuvetteField {{\n"
        f"    eps_mol: m^2/mol; path_len: m; conc: mol/m^3; absorb: 1;\n"
        f"    regime: eps_mol > 0; regime: path_len > 0; regime: conc >= 0; assume: absorb < {fmt(a_max)};\n"
        f"}}\n"
    )
    base_p = f"eps_mol = {fmt(eps)} m^2/mol, path_len = {fmt(path_m)} m, conc = {fmt(conc)} mol/m^3"
    spec = (
        f"spec CuvetteSpec {{\n{fld}"
        f"    system Spectrophotometer : CuvetteField {{\n"
        f"        params: {base_p};\n"
        f"        eq: absorb = eps_mol * path_len * conc;\n    }}\n"
        f"    invariant: absorb == eps_mol * path_len * conc;\n"
        f"}}\n"
    )
    ref = (
        f"implements CuvetteSpec;\n{fld}"
        f"system Spectrophotometer : CuvetteField {{\n"
        f"    params: {base_p}, absorb = eps_mol * path_len * conc;\n"
        f"    eq: absorb = eps_mol * path_len * conc;\n}}\n"
    )
    d1 = ref.replace(f"path_len = {fmt(path_m)} m", "path_len = 1.0 m")
    d2 = (
        f"implements CuvetteSpec;\n{fld}"
        f"system Spectrophotometer : CuvetteField {{\n"
        f"    params: eps_mol = 1 m^2/mol, path_len = 1 m, conc = 0 mol/m^3, absorb = 0;\n"
        f"    eq: absorb = eps_mol * path_len * conc;\n}}\n"
    )
    return make_task(
        family_id="chem_beer_lambert_cell_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Define `field CuvetteField` and `system Spectrophotometer` (`eps_mol = {fmt(eps)} m^2/mol`, `path_len = {fmt(path_m)} m`, `conc = {fmt(conc)} mol/m^3`, `assume: absorb < {fmt(a_max)}`).",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"a_max": a_max, "eps_mol": eps, "path_len": path_m, "conc": conc},
    )


def _repair_stoich_coeff(rng: random.Random, split: Split, idx: int) -> SpecTask:
    mult = split_int(rng, split, (1, 25), (30, 80))
    o2_err = split_int(rng, split, (1, 8), (9, 20))
    t_k = split_uniform(rng, split, (350.0, 600.0), (650.0, 1000.0), decimals=1)
    spec = (
        f"import chemistry::stoichiometry;\nspec FixBurnSpec {{\n"
        f"    network BurnNet {{\n"
        f"        species CH4: Methane, O2: Dioxygen, CO2: CarbonDioxide, H2O: Water;\n"
        f"        require: element_balance, charge_balance;\n    }}\n"
        f"    fn net_s() -> List<List<rat>>;\n"
        f"    property: net_s()[0][0] == {-mult};\n"
        f"    property: net_s()[2][0] == {mult};\n"
        f"}}\n"
    )
    ref = (
        f"implements FixBurnSpec;\nimport chemistry::stoichiometry;\nnetwork BurnNet {{\n"
        f"    species CH4: Methane, O2: Dioxygen, CO2: CarbonDioxide, H2O: Water;\n"
        f"    rxn burn: {mult} CH4 + {2 * mult} O2 -> {mult} CO2 + {2 * mult} H2O;\n"
        f"    require: element_balance, charge_balance;\n}}\nfn net_s() -> List<List<rat>> {{ BurnNet.stoichiometry }}\n"
    )
    starter = ref.replace(f"+ {2 * mult} O2", f"+ {2 * mult + o2_err} O2")
    d1 = ref.replace(f"+ {2 * mult} H2O", f"+ {mult} H2O")
    return make_task(
        family_id="chem_repair_stoich_coeff", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Repair the unbalanced O2 coefficient (off by +{o2_err} at {fmt(t_k)} K) in `network BurnNet` (scale {mult}x) under `element_balance, charge_balance`.",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn=None, dummy_candidates=(d1,),
        parameters={"scale_mult": mult, "o2_err": o2_err, "T_K": t_k},
    )


def _repair_wegscheider(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k1 = split_int(rng, split, (2, 12), (13, 28))
    k2 = split_int(rng, split, (2, 10), (11, 24))
    err = split_int(rng, split, (1, 7), (8, 18))
    kr3 = k1 * k2
    spec = (
        f"spec FixCycleSpec {{\n"
        f"    network FixIso {{\n        species A, B, C;\n"
        f"        rxn r1: A <-> B [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"        rxn r2: B <-> C [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"        require: detailed_balance;\n    }}\n"
        f"    fn cyc_s() -> List<List<rat>>;\n"
        f"    property: len(cyc_s()[0]) == 3;\n"
        f"    property: cyc_s()[2][2] == -1;\n"
        f"}}\n"
    )
    ref = (
        f"implements FixCycleSpec;\nnetwork FixIso {{\n    species A, B, C;\n"
        f"    rxn r1: A <-> B [kf = {k1} s^-1, kr = 1 s^-1];\n"
        f"    rxn r2: B <-> C [kf = {k2} s^-1, kr = 1 s^-1];\n"
        f"    rxn r3: C <-> A [kf = 1 s^-1, kr = {kr3} s^-1];\n"
        f"    require: detailed_balance;\n}}\nfn cyc_s() -> List<List<rat>> {{ FixIso.stoichiometry }}\n"
    )
    starter = ref.replace(f"kr = {kr3} s^-1", f"kr = {kr3 + err} s^-1")
    d1 = ref.replace(f"kr = {kr3} s^-1", f"kr = {kr3 - 1} s^-1")
    return make_task(
        family_id="chem_repair_wegscheider", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=3,
        prompt=f"Fix the Wegscheider `detailed_balance` mismatch in `network FixIso` (`k1={k1}`, `k2={k2}`, starter `kr` off by +{err}).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn=None, dummy_candidates=(d1,),
        parameters={"k1": k1, "k2": k2, "kr3": kr3, "err": err},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("chem_combustion_net", _DOM, _SUB, "physical_model", 2, _combustion_net),
    make_family("chem_acid_base_charge_net", _DOM, _SUB, "physical_model", 2, _acid_base_charge_net),
    make_family("chem_wegscheider_triangle", _DOM, _SUB, "physical_model", 5, _wegscheider_triangle),
    make_family("chem_wegscheider_square", _DOM, _SUB, "physical_model", 5, _wegscheider_square, eval_only=True),
    make_family("chem_beer_lambert_cell_model", _DOM, _SUB, "physical_model", 2, _beer_lambert_cell_model, eval_only=True),
    make_family("chem_repair_stoich_coeff", _DOM, _SUB, "bug_repair", 2, _repair_stoich_coeff),
    make_family("chem_repair_wegscheider", _DOM, _SUB, "bug_repair", 3, _repair_wegscheider),
)
