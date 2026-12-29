"""Chemistry solution composition, ideal-gas stoichiometry, Beer-Lambert, and unit-repair families.
Inputs: seeded `random.Random`, `Split`, `instance_idx`; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`."""

from __future__ import annotations

import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_DOM, _SUB = "chemistry", "stoichiometry_networks"
_R_GAS = 8.31446261815324


def _molarity_conc(rng: random.Random, split: Split, idx: int) -> SpecTask:
    dil = split_int(rng, split, (2, 6), (7, 12))
    n_s = split_uniform(rng, split, (0.5, 4.0), (5.0, 9.0), decimals=2)
    v_s = split_uniform(rng, split, (0.01, 0.08), (0.1, 0.25), decimals=3)
    exp = n_s / (dil * v_s)
    spec = (
        f"spec DiluteMolaritySpec {{\n"
        f"    fn diluted_molarity(n_mol: mol, vol: m^3) -> mol/m^3\n"
        f"        requires: n_mol > 0 mol, vol > 0 m^3\n"
        f"        ensures: result * ({dil} * vol) == n_mol;\n"
        f"    property: abs(diluted_molarity({fmt(n_s)} mol, {fmt(v_s)} m^3) - {fmt(exp, 9)} mol/m^3) < {fmt(max(1e-4, 1e-4 * exp), 4)} mol/m^3;\n"
        f"}}\n"
    )
    ref = f"implements DiluteMolaritySpec;\nfn diluted_molarity(n_mol: mol, vol: m^3) -> mol/m^3 {{ n_mol / ({dil} * vol) }}\n"
    d1 = f"implements DiluteMolaritySpec;\nfn diluted_molarity(n_mol: mol, vol: m^3) -> mol/m^3 {{ {dil} * n_mol / vol }}\n"
    d2 = "implements DiluteMolaritySpec;\nfn diluted_molarity(n_mol: mol, vol: m^3) -> mol/m^3 { n_mol / vol }\n"
    return make_task(
        family_id="chem_molarity_conc", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=1,
        prompt=f"Implement `fn diluted_molarity(n_mol: mol, vol: m^3) -> mol/m^3` under `spec DiluteMolaritySpec` for a {dil}x dilution (probe `n_mol = {fmt(n_s)} mol`, `vol = {fmt(v_s)} m^3`).",
        spec_source=spec, reference_source=ref, entry_fn="diluted_molarity",
        sample_inputs={"n_mol": qty(n_s, "mol"), "vol": qty(v_s, "m^3")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"dilution_factor": dil, "n_mol": n_s, "vol": v_s},
    )


def _dilution_volume(rng: random.Random, split: Split, idx: int) -> SpecTask:
    c_hi = split_uniform(rng, split, (100.0, 400.0), (500.0, 900.0), decimals=1)
    c_lo = split_uniform(rng, split, (10.0, 60.0), (70.0, 120.0), decimals=1)
    v_t = split_uniform(rng, split, (0.02, 0.1), (0.15, 0.4), decimals=3)
    spec = (
        f"spec StockDilutionSpec {{\n"
        f"    fn stock_volume(c_stock: mol/m^3, c_target: mol/m^3, v_target: m^3) -> m^3\n"
        f"        requires: c_stock > 0 mol/m^3, c_target > 0 mol/m^3, v_target > 0 m^3\n"
        f"        ensures: result * c_stock == c_target * v_target;\n"
        f"    property: stock_volume({fmt(c_hi)} mol/m^3, {fmt(c_lo)} mol/m^3, {fmt(v_t)} m^3) > 0 m^3;\n"
        f"}}\n"
    )
    ref = "implements StockDilutionSpec;\nfn stock_volume(c_stock: mol/m^3, c_target: mol/m^3, v_target: m^3) -> m^3 { c_target * v_target / c_stock }\n"
    d1 = "implements StockDilutionSpec;\nfn stock_volume(c_stock: mol/m^3, c_target: mol/m^3, v_target: m^3) -> m^3 { c_stock * v_target / c_target }\n"
    d2 = "implements StockDilutionSpec;\nfn stock_volume(c_stock: mol/m^3, c_target: mol/m^3, v_target: m^3) -> m^3 { 0 m^3 }\n"
    return make_task(
        family_id="chem_dilution_volume", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=1,
        prompt=f"Synthesize `fn stock_volume` implementing `spec StockDilutionSpec` (stock {fmt(c_hi)} -> target {fmt(c_lo)} mol/m^3 in {fmt(v_t)} m^3).",
        spec_source=spec, reference_source=ref, entry_fn="stock_volume",
        sample_inputs={"c_stock": qty(c_hi, "mol/m^3"), "c_target": qty(c_lo, "mol/m^3"), "v_target": qty(v_t, "m^3")},
        expected_output=c_lo * v_t / c_hi, dummy_candidates=(d1, d2),
        parameters={"c_stock": c_hi, "c_target": c_lo, "v_target": v_t},
    )


def _ideal_gas_moles(rng: random.Random, split: Split, idx: int) -> SpecTask:
    eta = split_uniform(rng, split, (0.55, 0.85), (0.88, 0.99), decimals=2)
    p_val = split_uniform(rng, split, (8e4, 1.5e5), (1.8e5, 3.0e5), decimals=0)
    v_val = split_uniform(rng, split, (0.01, 0.05), (0.06, 0.12), decimals=3)
    t_val = split_uniform(rng, split, (280.0, 340.0), (360.0, 440.0), decimals=1)
    exp = eta * p_val * v_val / (_R_GAS * t_val)
    spec = (
        f"spec IdealGasYieldSpec {{\n"
        f"    fn product_moles(P_gas: Pa, V_gas: m^3, T_gas: K) -> mol\n"
        f"        requires: P_gas > 0 Pa, V_gas > 0 m^3, T_gas > 0 K\n"
        f"        ensures: result * R * T_gas == {fmt(eta)} * P_gas * V_gas;\n"
        f"    property: abs(product_moles({fmt(p_val)} Pa, {fmt(v_val)} m^3, {fmt(t_val)} K) - {fmt(exp, 9)} mol) < {fmt(max(1e-4, 1e-4 * exp), 4)} mol;\n"
        f"}}\n"
    )
    ref = f"implements IdealGasYieldSpec;\nfn product_moles(P_gas: Pa, V_gas: m^3, T_gas: K) -> mol {{ {fmt(eta)} * P_gas * V_gas / (R * T_gas) }}\n"
    d1 = "implements IdealGasYieldSpec;\nfn product_moles(P_gas: Pa, V_gas: m^3, T_gas: K) -> mol { P_gas * V_gas / (R * T_gas) }\n"
    d2 = f"implements IdealGasYieldSpec;\nfn product_moles(P_gas: Pa, V_gas: m^3, T_gas: K) -> mol {{ {fmt(eta)} * P_gas * V_gas / (8.0 J/(mol*K) * T_gas) }}\n"
    return make_task(
        family_id="chem_ideal_gas_moles", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Write `fn product_moles` using built-in `R` to satisfy `spec IdealGasYieldSpec` at fractional yield {fmt(eta)} (probe P={fmt(p_val)} Pa, V={fmt(v_val)} m^3, T={fmt(t_val)} K).",
        spec_source=spec, reference_source=ref, entry_fn="product_moles",
        sample_inputs={"P_gas": qty(p_val, "Pa"), "V_gas": qty(v_val, "m^3"), "T_gas": qty(t_val, "K")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"yield_eta": eta, "P_gas": p_val, "V_gas": v_val, "T_gas": t_val},
    )


def _osmotic_pressure_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    vh = split_int(rng, split, (1, 2), (3, 4))
    conc = split_uniform(rng, split, (5.0, 50.0), (60.0, 150.0), decimals=1)
    temp = split_uniform(rng, split, (285.0, 315.0), (325.0, 360.0), decimals=1)
    exp = vh * conc * _R_GAS * temp
    spec = (
        f"spec OsmoticSpec {{\n"
        f"    fn osmotic_p(conc: mol/m^3, T: K) -> Pa\n"
        f"        requires: conc > 0 mol/m^3, T > 0 K\n"
        f"        ensures: result / (R * T) == {vh} * conc;\n"
        f"    property: abs(osmotic_p({fmt(conc)} mol/m^3, {fmt(temp)} K) - {fmt(exp, 9)} Pa) < {fmt(max(1e-2, 1e-4 * exp), 4)} Pa;\n"
        f"}}\n"
    )
    ref = f"implements OsmoticSpec;\nfn osmotic_p(conc: mol/m^3, T: K) -> Pa {{ {vh} * conc * R * T }}\n"
    d1 = f"implements OsmoticSpec;\nfn osmotic_p(conc: mol/m^3, T: K) -> Pa {{ {vh + 1} * conc * R * T }}\n"
    d2 = "implements OsmoticSpec;\nfn osmotic_p(conc: mol/m^3, T: K) -> Pa { 0 Pa }\n"
    return make_task(
        family_id="chem_osmotic_pressure_fn", domain=_DOM, subdomain=_SUB, archetype="fn_synthesis",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Synthesize `fn osmotic_p(conc: mol/m^3, T: K) -> Pa` using built-in `R` for van 't Hoff factor `i = {vh}` (probe `conc = {fmt(conc)} mol/m^3`, `T = {fmt(temp)} K`).",
        spec_source=spec, reference_source=ref, entry_fn="osmotic_p",
        sample_inputs={"conc": qty(conc, "mol/m^3"), "T": qty(temp, "K")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"vant_hoff": vh, "conc": conc, "T": temp},
    )


def _beer_lambert_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    path_mm = split_int(rng, split, (5, 15), (20, 40))
    eps_v = split_uniform(rng, split, (5.0, 20.0), (25.0, 60.0), decimals=1)
    abs_v = split_uniform(rng, split, (0.2, 0.9), (1.0, 2.2), decimals=2)
    path_m = path_mm * 1e-3
    exp = abs_v / (eps_v * path_m)
    spec = (
        f"spec BeerLambertSpec {{\n"
        f"    derive sample_conc(absorb: 1, eps_mol: m^2/mol) -> mol/m^3\n"
        f"        requires: absorb > 0, eps_mol > 0 m^2/mol\n"
        f"        ensures: result == absorb / (eps_mol * {fmt(path_m)} m);\n"
        f"    property: abs(sample_conc({fmt(abs_v)}, {fmt(eps_v)} m^2/mol) - {fmt(exp, 9)} mol/m^3) < {fmt(max(1e-4, 1e-4 * exp), 4)} mol/m^3;\n"
        f"}}\n"
    )
    ref = (
        f"implements BeerLambertSpec;\n"
        f"derive sample_conc(absorb: 1, eps_mol: m^2/mol) -> mol/m^3\n"
        f"    requires: absorb > 0, eps_mol > 0 m^2/mol\n"
        f"    ensures: result == absorb / (eps_mol * {fmt(path_m)} m)\n"
        f"{{\n"
        f"    step L_cell = {fmt(path_m)} m by: definition;\n"
        f"    step conc = absorb / (eps_mol * L_cell) by: algebra;\n"
        f"    step = absorb / (eps_mol * {fmt(path_m)} m) by: algebra;\n"
        f"    conclude conc\n"
        f"}}\n"
    )
    d1 = ref.replace(f"{fmt(path_m)} m", f"{fmt(path_m * 2.0)} m")
    d2 = (
        f"implements BeerLambertSpec;\n"
        f"derive sample_conc(absorb: 1, eps_mol: m^2/mol) -> mol/m^3\n"
        f"    requires: absorb > 0, eps_mol > 0 m^2/mol\n"
        f"{{\n    step conc = absorb / (eps_mol * {fmt(path_m)} m) by: definition;\n    conclude conc\n}}\n"
    )
    return make_task(
        family_id="chem_beer_lambert_derive", domain=_DOM, subdomain=_SUB, archetype="derive_proof",
        split=split, instance_idx=idx, difficulty=1,
        prompt=f"Derive concentration from Beer-Lambert absorbance (`absorb = {fmt(abs_v)}`, `eps_mol = {fmt(eps_v)} m^2/mol`) in a {path_mm} mm cuvette implementing `spec BeerLambertSpec`.",
        spec_source=spec, reference_source=ref, entry_fn="sample_conc",
        sample_inputs={"absorb": abs_v, "eps_mol": qty(eps_v, "m^2/mol")},
        expected_output=exp, dummy_candidates=(d1, d2),
        parameters={"path_mm": path_mm, "eps_mol": eps_v, "absorb": abs_v},
    )


def _dilute_solution_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    c_max = split_uniform(rng, split, (100.0, 300.0), (400.0, 800.0), decimals=0)
    conc = split_uniform(rng, split, (10.0, 80.0), (100.0, 250.0), decimals=1)
    t_k = split_uniform(rng, split, (288.0, 308.0), (312.0, 345.0), decimals=1)
    vh = split_int(rng, split, (1, 2), (3, 4))
    fld = (
        f"field OsmoticField {{\n"
        f"    T: K; conc: mol/m^3; vant_hoff: 1; Pi_osm: Pa;\n"
        f"    regime: T > 0; regime: conc > 0; regime: vant_hoff > 0; assume: conc < {fmt(c_max)} mol/m^3;\n"
        f"}}\n"
    )
    base_p = f"T = {fmt(t_k)} K, conc = {fmt(conc)} mol/m^3, vant_hoff = {vh}"
    spec = (
        f"spec OsmoticModelSpec {{\n{fld}"
        f"    system DiluteCell : OsmoticField {{\n"
        f"        params: {base_p};\n"
        f"        eq: Pi_osm = vant_hoff * conc * R * T;\n"
        f"    }}\n"
        f"    invariant: Pi_osm == vant_hoff * conc * R * T;\n"
        f"}}\n"
    )
    ref = (
        f"implements OsmoticModelSpec;\n{fld}"
        f"system DiluteCell : OsmoticField {{\n"
        f"    params: {base_p}, Pi_osm = vant_hoff * conc * R * T;\n"
        f"    eq: Pi_osm = vant_hoff * conc * R * T;\n"
        f"}}\n"
    )
    d1 = ref.replace(f"conc = {fmt(conc)} mol/m^3", f"conc = {fmt(c_max + 50.0)} mol/m^3")
    d2 = (
        f"implements OsmoticModelSpec;\n{fld}"
        f"system DiluteCell : OsmoticField {{\n"
        f"    params: T = 1 K, conc = 1 mol/m^3, vant_hoff = 1, Pi_osm = vant_hoff * conc * R * T;\n"
        f"    eq: Pi_osm = vant_hoff * conc * R * T;\n"
        f"}}\n"
    )
    return make_task(
        family_id="chem_dilute_solution_model", domain=_DOM, subdomain=_SUB, archetype="physical_model",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Model dilute aqueous osmotic pressure in `system DiluteCell` at `T = {fmt(t_k)} K`, `conc = {fmt(conc)} mol/m^3` (`assume: conc < {fmt(c_max)} mol/m^3`), `vant_hoff = {vh}`.",
        spec_source=spec, reference_source=ref, entry_fn=None, dummy_candidates=(d1, d2),
        parameters={"c_max": c_max, "conc": conc, "T": t_k, "vant_hoff": vh},
    )


def _repair_conc_unit(rng: random.Random, split: Split, idx: int) -> SpecTask:
    base_c = split_uniform(rng, split, (1.5, 6.0), (8.0, 15.0), decimals=2)
    c_in = split_uniform(rng, split, (2.0, 9.0), (12.0, 25.0), decimals=2)
    spec = (
        f"spec ConcUnitSpec {{\n"
        f"    fn total_conc(c_sol: mol/m^3) -> mol/m^3\n"
        f"        requires: c_sol >= 0 mol/m^3\n"
        f"        ensures: result - c_sol == {fmt(base_c)} mol/m^3;\n"
        f"    property: abs(total_conc({fmt(c_in)} mol/m^3) - {fmt(c_in + base_c, 9)} mol/m^3) < 1e-4 mol/m^3;\n"
        f"}}\n"
    )
    ref = f"implements ConcUnitSpec;\nfn total_conc(c_sol: mol/m^3) -> mol/m^3 {{ c_sol + {fmt(base_c)} mol/m^3 }}\n"
    starter = f"implements ConcUnitSpec;\nfn total_conc(c_sol: mol/m^3) -> mol/m^3 {{ c_sol + {fmt(base_c)} mol/m^2 }}\n"
    d1 = "implements ConcUnitSpec;\nfn total_conc(c_sol: mol/m^3) -> mol/m^3 { c_sol }\n"
    return make_task(
        family_id="chem_repair_conc_unit", domain=_DOM, subdomain=_SUB, archetype="bug_repair",
        split=split, instance_idx=idx, difficulty=2,
        prompt=f"Repair the surface-density unit mismatch (`mol/m^2` -> `mol/m^3`) in `fn total_conc` with offset {fmt(base_c)} mol/m^3 (probe `c_sol = {fmt(c_in)} mol/m^3`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="total_conc",
        sample_inputs={"c_sol": qty(c_in, "mol/m^3")}, expected_output=c_in + base_c, dummy_candidates=(d1,),
        parameters={"base_c": base_c, "c_in": c_in},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("chem_molarity_conc", _DOM, _SUB, "fn_synthesis", 1, _molarity_conc),
    make_family("chem_dilution_volume", _DOM, _SUB, "fn_synthesis", 1, _dilution_volume),
    make_family("chem_ideal_gas_moles", _DOM, _SUB, "fn_synthesis", 2, _ideal_gas_moles),
    make_family("chem_osmotic_pressure_fn", _DOM, _SUB, "fn_synthesis", 2, _osmotic_pressure_fn),
    make_family("chem_beer_lambert_derive", _DOM, _SUB, "derive_proof", 1, _beer_lambert_derive),
    make_family("chem_dilute_solution_model", _DOM, _SUB, "physical_model", 2, _dilute_solution_model),
    make_family("chem_repair_conc_unit", _DOM, _SUB, "bug_repair", 2, _repair_conc_unit, eval_only=True),
)
