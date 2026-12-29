"""Thermodynamics STEM RLVR task families (`derive_proof`, `fn_synthesis`, `physical_model`, `bug_repair`).
Inputs: seeded `random.Random`, `Split`, `int` index; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, qty, split_uniform
from arche.env.domains._physics_common import DomainPack, fmt10, tol
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_PACK = DomainPack("thermodynamics", "thermodynamics")
_KB = 1.380649e-23
_NA = 6.02214076e23
_R = _KB * _NA
_SIG_SB = 5.670374419e-8


def _carnot_efficiency_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    tc = split_uniform(rng, split, (250.0, 320.0), (340.0, 420.0))
    th = split_uniform(rng, split, (450.0, 750.0), (850.0, 1400.0))
    exp = 1.0 - tc / th
    return _PACK.derive_task(
        "thermo_carnot_efficiency_derive", split, idx, 2, "CarnotSpec", "carnot_eta", "carnot_eta(T_h: K, T_c: K) -> 1",
        "T_h > 0 K, T_c > 0 K, T_h > T_c", "1 - T_c / T_h",
        f"abs(carnot_eta({fmt(th)} K, {fmt(tc)} K) - {fmt10(exp)}) < 1e-5",
        "  step dT = T_h - T_c by: definition;\n  step eta = dT / T_h by: algebra;\n  step = 1 - T_c / T_h by: algebra;\n  conclude eta",
        "  step dT = T_h - T_c by: definition;\n  step eta = dT / T_h by: algebra;\n  step = 1 + T_c / T_h by: algebra;\n  conclude eta",
        f"Write an Arche `derive carnot_eta(T_h: K, T_c: K) -> 1` proving Carnot efficiency under `CarnotSpec` (T_h={fmt(th)} K, T_c={fmt(tc)} K).",
        {"T_h": qty(th, "K"), "T_c": qty(tc, "K")}, exp, {"T_h": th, "T_c": tc},
    )


def _newton_cooling_ode_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t_env = split_uniform(rng, split, (280.0, 305.0), (310.0, 340.0))
    t0 = split_uniform(rng, split, (350.0, 420.0), (450.0, 600.0))
    alpha = split_uniform(rng, split, (0.02, 0.15), (0.2, 0.6))
    tm = split_uniform(rng, split, (1.0, 6.0), (8.0, 20.0))
    exp = t_env + (t0 - t_env) * math.exp(-alpha * tm)
    return _PACK.derive_task(
        "thermo_newton_cooling_ode_derive", split, idx, 5, "CoolingOdeSpec", "cool_curve",
        "cool_curve(T0: K, T_env: K, alpha: Hz, t: s) -> K", "T0 > 0 K, T_env > 0 K, alpha > 0 Hz",
        "T_env + (T0 - T_env) * exp(-alpha * t)",
        f"abs(cool_curve({fmt(t0)} K, {fmt(t_env)} K, {fmt(alpha)} Hz, {fmt(tm)} s) - {fmt10(exp)} K) < {tol(exp)} K",
        "  step T_t = T_env + (T0 - T_env) * exp(-alpha * t) by: definition;\n  step ddt(T_t) == -alpha * (T_t - T_env) by: calculus;\n  conclude T_t",
        "  step T_t = T_env + (T0 - T_env) * exp(-alpha * t) by: definition;\n  step ddt(T_t) == alpha * (T_t - T_env) by: calculus;\n  conclude T_t",
        f"Prove Newton's law of cooling via `ddt` in `derive cool_curve(T0: K, T_env: K, alpha: Hz, t: s) -> K` for `CoolingOdeSpec` (T0={fmt(t0)} K, T_env={fmt(t_env)} K, alpha={fmt(alpha)} Hz, t={fmt(tm)} s).",
        {"T0": qty(t0, "K"), "T_env": qty(t_env, "K"), "alpha": qty(alpha, "Hz"), "t": qty(tm, "s")}, exp,
        {"T0": t0, "T_env": t_env, "alpha": alpha, "t": tm},
    )


def _ideal_gas_rms_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t_g = split_uniform(rng, split, (260.0, 380.0), (420.0, 900.0))
    mm = split_uniform(rng, split, (0.016, 0.044), (0.05, 0.14))
    exp = math.sqrt(3.0 * _R * t_g / mm)
    return _PACK.derive_task(
        "thermo_ideal_gas_rms_derive", split, idx, 3, "RmsSpeedSpec", "v_rms", "v_rms(T_gas: K, M_mol: kg/mol) -> m/s",
        "T_gas > 0 K, M_mol > 0 kg/mol", "sqrt(3 * R * T_gas / M_mol)",
        f"abs(v_rms({fmt(t_g)} K, {fmt(mm)} kg/mol) - {fmt10(exp)} m/s) < {tol(exp)} m/s",
        "  step v_sq = 3 * R * T_gas / M_mol by: definition;\n  step v_out = sqrt(v_sq) by: algebra;\n  step = sqrt(3 * R * T_gas / M_mol) by: algebra;\n  conclude v_out",
        "  step v_sq = 2 * R * T_gas / M_mol by: definition;\n  step v_out = sqrt(v_sq) by: algebra;\n  conclude v_out",
        f"Author an Arche `derive v_rms(T_gas: K, M_mol: kg/mol) -> m/s` using built-in `R` for `RmsSpeedSpec` (T_gas={fmt(t_g)} K, M_mol={fmt(mm)} kg/mol).",
        {"T_gas": qty(t_g, "K"), "M_mol": qty(mm, "kg/mol")}, exp, {"T_gas": t_g, "M_mol": mm},
    )


def _affine_temp_delta_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_uniform(rng, split, (0.5, 4.0), (5.0, 15.0))
    cs = split_uniform(rng, split, (400.0, 1200.0), (2000.0, 4200.0))
    tc = split_uniform(rng, split, (40.0, 95.0), (110.0, 220.0))
    tf = split_uniform(rng, split, (32.0, 75.0), (80.0, 120.0))
    q_exp = m0 * cs * ((tc + 273.15) - ((tf - 32.0) * 5.0 / 9.0 + 273.15))
    return _PACK.fn_task(
        "thermo_affine_temp_delta_fn", split, idx, 2, "AffineHeatSpec", "heat_absorbed",
        "heat_absorbed(mass: kg, c_spec: J/(kg*K), t_hi: K, t_lo: K) -> J",
        "mass > 0 kg, c_spec > 0 J/(kg*K), t_hi > t_lo", "result / (mass * c_spec) == t_hi - t_lo",
        f"abs(heat_absorbed({fmt(m0)} kg, {fmt(cs)} J/(kg*K), {fmt(tc)} degC, {fmt(tf)} degF) - {fmt10(q_exp)} J) < {tol(q_exp)} J",
        "mass * c_spec * (t_hi - t_lo)", "mass * c_spec * (t_hi + t_lo)", "0.5 * mass * c_spec * (t_hi - t_lo)",
        f"Implement `fn heat_absorbed(mass: kg, c_spec: J/(kg*K), t_hi: K, t_lo: K) -> J` handling affine `degC`/`degF` temperatures under `AffineHeatSpec` (mass={fmt(m0)} kg, c_spec={fmt(cs)} J/(kg*K), t_hi={fmt(tc)} degC, t_lo={fmt(tf)} degF).",
        {"mass": qty(m0, "kg"), "c_spec": qty(cs, "J/(kg*K)"), "t_hi": qty(tc, "degC"), "t_lo": qty(tf, "degF")},
        q_exp, {"mass": m0, "c_spec": cs, "t_hi_degC": tc, "t_lo_degF": tf},
    )


def _isothermal_work_integrate(rng: random.Random, split: Split, idx: int) -> SpecTask:
    n0 = split_uniform(rng, split, (0.5, 2.5), (3.0, 8.0))
    t0 = split_uniform(rng, split, (280.0, 360.0), (400.0, 650.0))
    v1 = split_uniform(rng, split, (0.01, 0.05), (0.08, 0.25))
    v2 = round(v1 * split_uniform(rng, split, (1.5, 2.5), (2.8, 4.0)), 6)
    w1, w2 = n0 * _R * t0 * math.log(v2 / v1), 2.0 * n0 * _R * t0 * math.log(v2 / v1)
    spec = (
        "spec IsoWorkSpec {\n  fn iso_work(n_mol: mol, T_gas: K, V1: m^3, V2: m^3) -> J;\n"
        f"  property: abs(iso_work({fmt(n0)} mol, {fmt(t0)} K, {fmt(v1)} m^3, {fmt(v2)} m^3) - {fmt10(w1)} J) < {tol(w1)} J;\n"
        f"  property: abs(iso_work({fmt(2.0 * n0)} mol, {fmt(t0)} K, {fmt(v1)} m^3, {fmt(v2)} m^3) - {fmt10(w2)} J) < {tol(w2)} J;\n"
        f"  property: abs(iso_work({fmt(n0)} mol, {fmt(t0)} K, {fmt(v1)} m^3, {fmt(v1)} m^3) - 0 J) < 1e-4 J;\n}}"
    )
    ref = "implements IsoWorkSpec;\nfn iso_work(n_mol: mol, T_gas: K, V1: m^3, V2: m^3) -> J { integrate(|vol: m^3| -> Pa { n_mol * R * T_gas / vol }, V1, V2, 8) }"
    d1 = "implements IsoWorkSpec;\nfn iso_work(n_mol: mol, T_gas: K, V1: m^3, V2: m^3) -> J { n_mol * R * T_gas * (V2 - V1) / V1 }"
    d2 = "implements IsoWorkSpec;\nfn iso_work(n_mol: mol, T_gas: K, V1: m^3, V2: m^3) -> J { 0 J }"
    return _PACK.task(
        "thermo_isothermal_work_integrate", "fn_synthesis", split, idx, 3,
        f"Implement `fn iso_work(n_mol: mol, T_gas: K, V1: m^3, V2: m^3) -> J` using Arche `integrate` and `R` for `IsoWorkSpec` (n_mol={fmt(n0)} mol, T_gas={fmt(t0)} K, V1={fmt(v1)} m^3, V2={fmt(v2)} m^3).",
        spec, ref, entry_fn="iso_work",
        sample_inputs={"n_mol": qty(n0, "mol"), "T_gas": qty(t0, "K"), "V1": qty(v1, "m^3"), "V2": qty(v2, "m^3")},
        expected_output=w1, dummy_candidates=(d1, d2), parameters={"n_mol": n0, "T_gas": t0, "V1": v1, "V2": v2},
    )


def _newton_cooling_ode_step(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t_env = split_uniform(rng, split, (285.0, 305.0), (310.0, 330.0))
    t0 = split_uniform(rng, split, (350.0, 420.0), (450.0, 560.0))
    alpha = split_uniform(rng, split, (0.2, 0.6), (0.8, 1.5))
    dt = split_uniform(rng, split, (0.02, 0.04), (0.05, 0.08))
    tf1 = t_env + (t0 - t_env) * math.exp(-alpha * 10.0 * dt)
    tf2 = t_env + (t0 + 20.0 - t_env) * math.exp(-alpha * 10.0 * dt)
    spec = (
        "spec CoolOdeStepSpec {\n  fn cool_temp(T0: K, T_env: K, alpha: Hz, dt: s) -> K;\n"
        f"  property: abs(cool_temp({fmt(t0)} K, {fmt(t_env)} K, {fmt(alpha)} Hz, {fmt(dt)} s) - {fmt10(tf1)} K) < {tol(tf1, floor=1e-2, rel=5e-4)} K;\n"
        f"  property: abs(cool_temp({fmt(t0 + 20.0)} K, {fmt(t_env)} K, {fmt(alpha)} Hz, {fmt(dt)} s) - {fmt10(tf2)} K) < {tol(tf2, floor=1e-2, rel=5e-4)} K;\n"
        f"  property: abs(cool_temp({fmt(t_env)} K, {fmt(t_env)} K, {fmt(alpha)} Hz, {fmt(dt)} s) - {fmt(t_env)} K) < 1e-4 K;\n}}"
    )
    ref = "implements CoolOdeStepSpec;\nfn cool_temp(T0: K, T_env: K, alpha: Hz, dt: s) -> K { ode_step(|t: s, T_cur: K| -> K/s { -alpha * (T_cur - T_env) }, T0, 0 s, dt, 10) }"
    d1 = "implements CoolOdeStepSpec;\nfn cool_temp(T0: K, T_env: K, alpha: Hz, dt: s) -> K { T0 }"
    d2 = "implements CoolOdeStepSpec;\nfn cool_temp(T0: K, T_env: K, alpha: Hz, dt: s) -> K { T0 - 10 * alpha * (T0 - T_env) * dt }"
    return _PACK.task(
        "thermo_newton_cooling_ode_step", "fn_synthesis", split, idx, 4,
        f"Implement `fn cool_temp(T0: K, T_env: K, alpha: Hz, dt: s) -> K` using Arche `ode_step` (10 RK4 steps) under `CoolOdeStepSpec` (T0={fmt(t0)} K, T_env={fmt(t_env)} K, alpha={fmt(alpha)} Hz, dt={fmt(dt)} s).",
        spec, ref, entry_fn="cool_temp",
        sample_inputs={"T0": qty(t0, "K"), "T_env": qty(t_env, "K"), "alpha": qty(alpha, "Hz"), "dt": qty(dt, "s")},
        expected_output=tf1, dummy_candidates=(d1, d2), parameters={"T0": t0, "T_env": t_env, "alpha": alpha, "dt": dt},
    )


def _radiative_eq_root(rng: random.Random, split: Split, idx: int) -> SpecTask:
    em = split_uniform(rng, split, (0.3, 0.7), (0.75, 0.98))
    flx = split_uniform(rng, split, (200.0, 1200.0), (1500.0, 8000.0))
    teq1 = (flx / (em * _SIG_SB)) ** 0.25
    teq2 = (2.0 * flx / (em * _SIG_SB)) ** 0.25
    teq3 = (0.5 * flx / (em * _SIG_SB)) ** 0.25
    spec = (
        "spec RadEqSpec {\n  fn rad_eq_temp(emiss: 1, flux_in: W/m^2) -> K;\n"
        f"  property: abs(rad_eq_temp({fmt(em)}, {fmt(flx)} W/m^2) - {fmt10(teq1)} K) < {tol(teq1, floor=1e-2)} K;\n"
        f"  property: abs(rad_eq_temp({fmt(em)}, {fmt(2.0 * flx)} W/m^2) - {fmt10(teq2)} K) < {tol(teq2, floor=1e-2)} K;\n"
        f"  property: abs(rad_eq_temp({fmt(em)}, {fmt(0.5 * flx)} W/m^2) - {fmt10(teq3)} K) < {tol(teq3, floor=1e-2)} K;\n}}"
    )
    ref = "implements RadEqSpec;\nfn rad_eq_temp(emiss: 1, flux_in: W/m^2) -> K { solve_root(|T_eq: K| emiss * 5.670374419e-8 W/(m^2*K^4) * T_eq^4 - flux_in, 50 K, 2000 K, 1e-6 K) }"
    d1 = "implements RadEqSpec;\nfn rad_eq_temp(emiss: 1, flux_in: W/m^2) -> K { 300 K }"
    d2 = "implements RadEqSpec;\nfn rad_eq_temp(emiss: 1, flux_in: W/m^2) -> K { sqrt(flux_in / (emiss * 5.670374419e-8 W/(m^2*K^4)))^(1/2) * 1.1 }"
    return _PACK.task(
        "thermo_radiative_eq_root", "fn_synthesis", split, idx, 4,
        f"Synthesize `fn rad_eq_temp(emiss: 1, flux_in: W/m^2) -> K` via Arche `solve_root` on Stefan-Boltzmann balance for `RadEqSpec` (emiss={fmt(em)}, flux_in={fmt(flx)} W/m^2).",
        spec, ref, entry_fn="rad_eq_temp", sample_inputs={"emiss": em, "flux_in": qty(flx, "W/m^2")},
        expected_output=teq1, dummy_candidates=(d1, d2), parameters={"emiss": em, "flux_in": flx},
    )


def _ideal_gas_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    n0 = split_uniform(rng, split, (0.5, 3.0), (4.0, 12.0))
    t0 = split_uniform(rng, split, (280.0, 380.0), (420.0, 700.0))
    v0 = split_uniform(rng, split, (0.02, 0.1), (0.15, 0.6))
    fld = "field IdealVessel { P: Pa; V: m^3; n_mol: mol; T: K; regime: P > 0; regime: V > 0; regime: n_mol > 0; regime: T > 0; assume: P < 1e7 Pa; }\n"
    pvals = f"n_mol = {fmt(n0)} mol, T = {fmt(t0)} K, V = {fmt(v0)} m^3, P = n_mol * R * T / V"
    eqs = "  eq: P * V = n_mol * R * T;"
    inv = f"  invariant: n_mol == {fmt(n0)} mol;\n  invariant: T == {fmt(t0)} K;\n  invariant: V == {fmt(v0)} m^3;\n  invariant: abs(P - n_mol * R * T / V) < 1e-1 Pa;"
    ref = f"implements IdealGasSpec;\n{fld}system GasTank : IdealVessel {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "thermo_ideal_gas_model", split, idx, 1, "IdealGasSpec", fld, "GasTank", "IdealVessel",
        "P: Pa, V: m^3, n_mol: mol, T: K", pvals, eqs, inv,
        f"Model `field IdealVessel` and `system GasTank` under `IdealGasSpec` (`P < 1e7 Pa`) at n_mol={fmt(n0)} mol, T={fmt(t0)} K, V={fmt(v0)} m^3.",
        ref.replace(f"V = {fmt(v0)} m^3", "V = 1e-5 m^3"), ref.replace("assume: P < 1e7 Pa;", ""),
        {"n_mol": n0, "T": t0, "V": v0},
    )


def _entropy_relaxation_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t0 = split_uniform(rng, split, (340.0, 420.0), (450.0, 620.0))
    t_env = split_uniform(rng, split, (285.0, 305.0), (310.0, 330.0))
    alpha = split_uniform(rng, split, (0.02, 0.1), (0.15, 0.5))
    cth = split_uniform(rng, split, (15.0, 30.0), (40.0, 90.0))
    fld = "field EntropyFlow { T: K; T_env: K; alpha: 1/s; C_th: J/K; n_mol: mol; V: m^3; P: Pa; sigma: W/K; regime: T > 0; regime: T_env > 0; regime: sigma >= 0; assume: P < 1e7 Pa; }\n"
    pvals = f"T = {fmt(t0)} K, T_env = {fmt(t_env)} K, alpha = {fmt(alpha)} s^-1, C_th = {fmt(cth)} J/K, n_mol = 1 mol, V = 0.05 m^3, P = n_mol * R * T / V, sigma = C_th * alpha * (T - T_env)^2 / (T * T_env)"
    eqs = "  eq: P * V = n_mol * R * T;\n  eq: sigma * T * T_env = C_th * alpha * (T - T_env)^2;"
    inv = f"  invariant: T == {fmt(t0)} K;\n  invariant: T_env == {fmt(t_env)} K;\n  invariant: alpha == {fmt(alpha)} s^-1;\n  invariant: abs(sigma - C_th * alpha * (T - T_env)^2 / (T * T_env)) < 1e-5 W/K;"
    ref = f"implements EntropyModelSpec;\n{fld}system ThermalBath : EntropyFlow {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "thermo_entropy_relaxation_model", split, idx, 3, "EntropyModelSpec", fld, "ThermalBath", "EntropyFlow",
        "T: K, T_env: K, alpha: 1/s, C_th: J/K, n_mol: mol, V: m^3, P: Pa, sigma: W/K", pvals, eqs, inv,
        f"Build `field EntropyFlow` and `system ThermalBath` satisfying `EntropyModelSpec` (`sigma >= 0`, `P < 1e7 Pa`) for T={fmt(t0)} K, T_env={fmt(t_env)} K, alpha={fmt(alpha)} s^-1, C_th={fmt(cth)} J/K.",
        ref.replace("sigma = C_th * alpha", "sigma = -C_th * alpha"), ref.replace("regime: sigma >= 0;", "regime: sigma >= -1;"),
        {"T": t0, "T_env": t_env, "alpha": alpha, "C_th": cth},
    )


def _adiabatic_process_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    n0 = split_uniform(rng, split, (0.5, 2.0), (3.0, 10.0))
    t0 = split_uniform(rng, split, (290.0, 400.0), (450.0, 750.0))
    v0 = split_uniform(rng, split, (0.03, 0.12), (0.2, 0.8))
    fld = "field MonatomicGas { n_mol: mol; T: K; V: m^3; P_gas: Pa; U_int: J; regime: T > 0; regime: V > 0; regime: U_int > 0; assume: P_gas < 1e7 Pa; }\n"
    pvals = f"n_mol = {fmt(n0)} mol, T = {fmt(t0)} K, V = {fmt(v0)} m^3, P_gas = n_mol * R * T / V, U_int = 1.5 * n_mol * R * T"
    eqs = "  eq: P_gas * V = n_mol * R * T;\n  eq: U_int = 1.5 * n_mol * R * T;"
    inv = f"  invariant: n_mol == {fmt(n0)} mol;\n  invariant: T == {fmt(t0)} K;\n  invariant: V == {fmt(v0)} m^3;\n  invariant: abs(U_int - 1.5 * n_mol * R * T) < 1e-2 J;"
    ref = f"implements MonatomicSpec;\n{fld}system GasChamber : MonatomicGas {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "thermo_adiabatic_process_model", split, idx, 3, "MonatomicSpec", fld, "GasChamber", "MonatomicGas",
        "n_mol: mol, T: K, V: m^3, P_gas: Pa, U_int: J", pvals, eqs, inv,
        f"Construct `field MonatomicGas` and `system GasChamber` for `MonatomicSpec` (`P_gas < 1e7 Pa`) with n_mol={fmt(n0)} mol, T={fmt(t0)} K, V={fmt(v0)} m^3.",
        ref.replace("U_int = 1.5 * n_mol * R * T", "U_int = 2.5 * n_mol * R * T", 1), ref.replace("eq: U_int = 1.5 * n_mol * R * T;", "eq: U_int = U_int;"),
        {"n_mol": n0, "T": t0, "V": v0},
    )


def _repair_carnot_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    tc = split_uniform(rng, split, (260.0, 320.0), (350.0, 440.0))
    th = split_uniform(rng, split, (480.0, 720.0), (850.0, 1500.0))
    exp = 1.0 - tc / th
    return _PACK.fn_task(
        "thermo_repair_carnot_sign", split, idx, 2, "CarnotRepairSpec", "carnot_eff",
        "carnot_eff(T_h: K, T_c: K) -> 1", "T_h > 0 K, T_c > 0 K, T_h > T_c", "(1 - result) * T_h == T_c",
        f"abs(carnot_eff({fmt(th)} K, {fmt(tc)} K) - {fmt10(exp)}) < 1e-5",
        "1 - T_c / T_h", "1 + T_c / T_h", "T_c / T_h",
        f"Repair the sign error in `fn carnot_eff(T_h: K, T_c: K) -> 1` against `CarnotRepairSpec` (T_h={fmt(th)} K, T_c={fmt(tc)} K).",
        {"T_h": qty(th, "K"), "T_c": qty(tc, "K")}, exp, {"T_h": th, "T_c": tc}, is_repair=True,
    )


def _repair_ideal_gas_pressure(rng: random.Random, split: Split, idx: int) -> SpecTask:
    n0 = split_uniform(rng, split, (1.0, 3.0), (4.0, 9.0))
    t0 = split_uniform(rng, split, (290.0, 360.0), (400.0, 580.0))
    v_ok = split_uniform(rng, split, (0.04, 0.12), (0.2, 0.5))
    fld = "field GasCell { n_mol: mol; T: K; V: m^3; P: Pa; regime: P > 0; regime: V > 0; assume: P < 1e7 Pa; }\n"
    pvals = f"n_mol = {fmt(n0)} mol, T = {fmt(t0)} K, V = {fmt(v_ok)} m^3, P = n_mol * R * T / V"
    eqs = "  eq: P * V = n_mol * R * T;"
    inv = f"  invariant: n_mol == {fmt(n0)} mol;\n  invariant: T == {fmt(t0)} K;\n  invariant: V == {fmt(v_ok)} m^3;\n  invariant: abs(P - n_mol * R * T / V) < 1e-1 Pa;"
    ref = f"implements PressureRepairSpec;\n{fld}system Tank : GasCell {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "thermo_repair_ideal_gas_pressure", split, idx, 3, "PressureRepairSpec", fld, "Tank", "GasCell",
        "n_mol: mol, T: K, V: m^3, P: Pa", pvals, eqs, inv,
        f"Repair the over-pressurized volume violating `assume: P < 1e7 Pa` in `system Tank : GasCell` for `PressureRepairSpec` (n_mol={fmt(n0)} mol, T={fmt(t0)} K, target V={fmt(v_ok)} m^3).",
        ref.replace(f"V = {fmt(v_ok)} m^3", "V = 1e-5 m^3"), ref.replace("assume: P < 1e7 Pa;", "assume: P < 1e10 Pa;"),
        {"n_mol": n0, "T": t0, "V": v_ok}, is_repair=True,
    )


def _repair_entropy_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t0 = split_uniform(rng, split, (340.0, 410.0), (440.0, 600.0))
    t_env = split_uniform(rng, split, (285.0, 305.0), (310.0, 330.0))
    cth = split_uniform(rng, split, (10.0, 25.0), (35.0, 80.0))
    fld = "field SecondLaw { T: K; T_env: K; alpha: 1/s; C_th: J/K; sigma: W/K; regime: T > 0; regime: T_env > 0; regime: sigma >= 0; }\n"
    pvals = f"T = {fmt(t0)} K, T_env = {fmt(t_env)} K, alpha = 0.05 s^-1, C_th = {fmt(cth)} J/K, sigma = C_th * alpha * (T - T_env)^2 / (T * T_env)"
    eqs = "  eq: sigma * T * T_env = C_th * alpha * (T - T_env)^2;"
    inv = f"  invariant: T == {fmt(t0)} K;\n  invariant: T_env == {fmt(t_env)} K;\n  invariant: C_th == {fmt(cth)} J/K;\n  invariant: abs(sigma - C_th * alpha * (T - T_env)^2 / (T * T_env)) < 1e-5 W/K;"
    ref = f"implements EntropyRepairSpec;\n{fld}system HeatExchange : SecondLaw {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "thermo_repair_entropy_sign", split, idx, 3, "EntropyRepairSpec", fld, "HeatExchange", "SecondLaw",
        "T: K, T_env: K, alpha: 1/s, C_th: J/K, sigma: W/K", pvals, eqs, inv,
        f"Repair the negative entropy production violating `regime: sigma >= 0` in `system HeatExchange : SecondLaw` under `EntropyRepairSpec` (T={fmt(t0)} K, T_env={fmt(t_env)} K, C_th={fmt(cth)} J/K).",
        ref.replace("sigma = C_th * alpha", "sigma = -C_th * alpha"), ref.replace("regime: sigma >= 0;", ""),
        {"T": t0, "T_env": t_env, "C_th": cth}, is_repair=True,
    )


def _repair_boltzmann_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    t0 = split_uniform(rng, split, (250.0, 450.0), (500.0, 1200.0))
    exp = 1.5 * _KB * t0
    return _PACK.derive_task(
        "thermo_repair_boltzmann_derive", split, idx, 3, "BoltzmannRepairSpec", "avg_ke", "avg_ke(T_gas: K) -> J",
        "T_gas > 0 K", "1.5 * k_B * T_gas",
        f"abs(avg_ke({fmt(t0)} K) - {fmt10(exp)} J) < {tol(exp, floor=1e-26)} J",
        "  step e_dof = 0.5 * k_B * T_gas by: definition;\n  step e_tot = 3 * e_dof by: algebra;\n  step = 1.5 * k_B * T_gas by: algebra;\n  conclude e_tot",
        "  step e_dof = 0.5 * k_B * T_gas by: definition;\n  step e_tot = e_dof by: algebra;\n  step = 1.5 * k_B * T_gas by: algebra;\n  conclude e_tot",
        f"Repair the faulty equipartition step in `derive avg_ke(T_gas: K) -> J` using built-in `k_B` under `BoltzmannRepairSpec` (T_gas={fmt(t0)} K).",
        {"T_gas": qty(t0, "K")}, exp, {"T_gas": t0}, is_repair=True,
    )


FAMILIES: tuple[TaskFamily, ...] = (
    _PACK.fam("thermo_carnot_efficiency_derive", "derive_proof", 2, _carnot_efficiency_derive),
    _PACK.fam("thermo_newton_cooling_ode_derive", "derive_proof", 5, _newton_cooling_ode_derive),
    _PACK.fam("thermo_ideal_gas_rms_derive", "derive_proof", 3, _ideal_gas_rms_derive),
    _PACK.fam("thermo_affine_temp_delta_fn", "fn_synthesis", 2, _affine_temp_delta_fn),
    _PACK.fam("thermo_isothermal_work_integrate", "fn_synthesis", 3, _isothermal_work_integrate),
    _PACK.fam("thermo_newton_cooling_ode_step", "fn_synthesis", 4, _newton_cooling_ode_step),
    _PACK.fam("thermo_radiative_eq_root", "fn_synthesis", 4, _radiative_eq_root, eval_only=True),
    _PACK.fam("thermo_ideal_gas_model", "physical_model", 1, _ideal_gas_model),
    _PACK.fam("thermo_entropy_relaxation_model", "physical_model", 3, _entropy_relaxation_model),
    _PACK.fam("thermo_adiabatic_process_model", "physical_model", 3, _adiabatic_process_model, eval_only=True),
    _PACK.fam("thermo_repair_carnot_sign", "bug_repair", 2, _repair_carnot_sign),
    _PACK.fam("thermo_repair_ideal_gas_pressure", "bug_repair", 3, _repair_ideal_gas_pressure),
    _PACK.fam("thermo_repair_entropy_sign", "bug_repair", 3, _repair_entropy_sign),
    _PACK.fam("thermo_repair_boltzmann_derive", "bug_repair", 3, _repair_boltzmann_derive, eval_only=True),
)
