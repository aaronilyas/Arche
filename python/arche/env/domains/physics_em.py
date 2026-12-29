"""Electromagnetism STEM RLVR task families (`derive_proof`, `fn_synthesis`, `physical_model`, `bug_repair`).
Inputs: seeded `random.Random`, `Split`, `int` index; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, qty, split_log_uniform, split_uniform
from arche.env.domains._physics_common import DomainPack, fmt10, tol, vec_qty
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_PACK = DomainPack("electromagnetism", "electromagnetism")
_C = 299_792_458.0
_MU0 = 1.256_637_062_12e-6
_EPS0 = 1.0 / (_MU0 * _C * _C)


def _rlc_resonance_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    l0 = split_log_uniform(rng, split, (1e-3, 2e-2), (5e-2, 5e-1))
    c0 = split_log_uniform(rng, split, (1e-6, 2e-5), (5e-5, 5e-4))
    exp = 1.0 / (2.0 * math.pi * math.sqrt(l0 * c0))
    return _PACK.derive_task(
        "em_rlc_resonance_derive", split, idx, 2, "RlcResSpec", "res_freq", "res_freq(L_ind: H, C_cap: F) -> Hz",
        "L_ind > 0 H, C_cap > 0 F", "1 / (2 * pi * sqrt(L_ind * C_cap))",
        f"abs(res_freq({fmt(l0)} H, {fmt(c0)} F) - {fmt10(exp)} Hz) < {tol(exp)} Hz",
        "  step omega_0 = 1 / sqrt(L_ind * C_cap) by: definition;\n  step f_0 = omega_0 / (2 * pi) by: algebra;\n  step = 1 / (2 * pi * sqrt(L_ind * C_cap)) by: algebra;\n  conclude f_0",
        "  step omega_0 = 1 / sqrt(L_ind * C_cap) by: definition;\n  step f_0 = omega_0 / pi by: algebra;\n  conclude f_0",
        f"Write an Arche `derive res_freq(L_ind: H, C_cap: F) -> Hz` for series RLC resonance under `RlcResSpec` (L_ind={fmt(l0)} H, C_cap={fmt(c0)} F).",
        {"L_ind": qty(l0, "H"), "C_cap": qty(c0, "F")}, exp, {"L_ind": l0, "C_cap": c0},
    )


def _wave_speed_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    er = split_uniform(rng, split, (1.5, 4.5), (5.5, 12.0))
    exp = 1.0 / math.sqrt(er * _EPS0 * _MU0)
    return _PACK.derive_task(
        "em_wave_speed_derive", split, idx, 3, "EmWaveSpeedSpec", "medium_speed", "medium_speed(eps_r: 1) -> m/s",
        "eps_r >= 1", "1 / sqrt(eps_r * eps_0 * mu_0)",
        f"abs(medium_speed({fmt(er)}) - {fmt10(exp)} m/s) < {tol(exp)} m/s",
        "  step c_vac = 1 / sqrt(eps_0 * mu_0) by: definition;\n  step v_med = c_vac / sqrt(eps_r) by: algebra;\n  step = 1 / sqrt(eps_r * eps_0 * mu_0) by: algebra;\n  conclude v_med",
        "  step c_vac = 1 / sqrt(eps_0 * mu_0) by: definition;\n  step v_med = c_vac / eps_r by: algebra;\n  conclude v_med",
        f"Author an Arche `derive medium_speed(eps_r: 1) -> m/s` using `eps_0` and `mu_0` for `EmWaveSpeedSpec` (eps_r={fmt(er)}).",
        {"eps_r": er}, exp, {"eps_r": er},
    )


def _rc_discharge_ode_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    v0 = split_uniform(rng, split, (3.0, 12.0), (15.0, 48.0))
    r0 = split_uniform(rng, split, (100.0, 500.0), (800.0, 3000.0))
    c0 = split_log_uniform(rng, split, (1e-4, 1e-3), (2e-3, 1e-2))
    t0 = split_uniform(rng, split, (0.05, 0.4), (0.6, 2.5))
    exp = v0 * math.exp(-t0 / (r0 * c0))
    return _PACK.derive_task(
        "em_rc_discharge_ode_derive", split, idx, 5, "RcOdeSpec", "rc_voltage",
        "rc_voltage(V0: V, R_ohm: Ohm, C_cap: F, t: s) -> V", "V0 > 0 V, R_ohm > 0 Ohm, C_cap > 0 F",
        "V0 * exp(-t / (R_ohm * C_cap))",
        f"abs(rc_voltage({fmt(v0)} V, {fmt(r0)} Ohm, {fmt(c0)} F, {fmt(t0)} s) - {fmt10(exp)} V) < {tol(exp)} V",
        "  step tau = R_ohm * C_cap by: definition;\n  step v_t = V0 * exp(-t / tau) by: definition;\n  step ddt(v_t) == -v_t / tau by: calculus;\n  conclude v_t",
        "  step tau = R_ohm * C_cap by: definition;\n  step v_t = V0 * exp(-t / tau) by: definition;\n  step ddt(v_t) == v_t / tau by: calculus;\n  conclude v_t",
        f"Prove the RC discharge ODE with `ddt` inside `derive rc_voltage(V0: V, R_ohm: Ohm, C_cap: F, t: s) -> V` for `RcOdeSpec` (V0={fmt(v0)} V, R_ohm={fmt(r0)} Ohm, C_cap={fmt(c0)} F, t={fmt(t0)} s).",
        {"V0": qty(v0, "V"), "R_ohm": qty(r0, "Ohm"), "C_cap": qty(c0, "F"), "t": qty(t0, "s")}, exp,
        {"V0": v0, "R_ohm": r0, "C_cap": c0, "t": t0},
    )


def _cyclotron_radius_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_log_uniform(rng, split, (1e-27, 5e-26), (1e-25, 2e-24))
    v0 = split_log_uniform(rng, split, (1e4, 5e5), (8e5, 2e6))
    q0 = split_log_uniform(rng, split, (1e-19, 5e-19), (8e-19, 5e-18))
    b0 = split_uniform(rng, split, (0.2, 1.5), (2.0, 8.0))
    exp = m0 * v0 / (q0 * b0)
    return _PACK.derive_task(
        "em_cyclotron_radius_derive", split, idx, 3, "CyclotronSpec", "gyroradius",
        "gyroradius(mass: kg, v_p: m/s, q_c: C, B_mag: T) -> m",
        "mass > 0 kg, v_p > 0 m/s, q_c > 0 C, B_mag > 0 T", "mass * v_p / (q_c * B_mag)",
        f"abs(gyroradius({fmt(m0)} kg, {fmt(v0)} m/s, {fmt(q0)} C, {fmt(b0)} T) - {fmt10(exp)} m) < {tol(exp)} m",
        "  step p_mag = mass * v_p by: definition;\n  step r_c = p_mag / (q_c * B_mag) by: algebra;\n  step = mass * v_p / (q_c * B_mag) by: algebra;\n  conclude r_c",
        "  step p_mag = mass * v_p by: definition;\n  step r_c = 2 * p_mag / (q_c * B_mag) by: algebra;\n  conclude r_c",
        f"Author an Arche `derive gyroradius(mass: kg, v_p: m/s, q_c: C, B_mag: T) -> m` for `CyclotronSpec` (mass={fmt(m0)} kg, v_p={fmt(v0)} m/s, q_c={fmt(q0)} C, B_mag={fmt(b0)} T).",
        {"mass": qty(m0, "kg"), "v_p": qty(v0, "m/s"), "q_c": qty(q0, "C"), "B_mag": qty(b0, "T")}, exp,
        {"mass": m0, "v_p": v0, "q_c": q0, "B_mag": b0},
    )


def _lorentz_vec3_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    q0 = split_uniform(rng, split, (1.0, 4.0), (5.0, 12.0))
    ex = split_uniform(rng, split, (2.0, 8.0), (10.0, 25.0))
    vx = split_uniform(rng, split, (1.0, 5.0), (6.0, 15.0))
    bz = split_uniform(rng, split, (0.5, 2.0), (3.0, 8.0))
    fx1, fy1, f2 = q0 * ex, -q0 * vx * bz, q0 * vx * bz
    t1 = tol(math.hypot(fx1, fy1))
    spec = (
        "spec LorentzSpec {\n  fn lorentz(q_c: C, E_vec: vec3<V/m>, v_vec: vec3<m/s>, B_vec: vec3<T>) -> vec3<N>;\n"
        f"  property: norm(lorentz({fmt(q0)} C, [{fmt(ex)} V/m, 0 V/m, 0 V/m], [{fmt(vx)} m/s, 0 m/s, 0 m/s], [0 T, 0 T, {fmt(bz)} T]) - [{fmt10(fx1)} N, {fmt10(fy1)} N, 0 N]) < {t1} N;\n"
        f"  property: norm(lorentz({fmt(q0)} C, [0 V/m, 0 V/m, 0 V/m], [0 m/s, {fmt(vx)} m/s, 0 m/s], [0 T, 0 T, {fmt(bz)} T]) - [{fmt10(f2)} N, 0 N, 0 N]) < {tol(f2)} N;\n"
        f"  property: norm(lorentz({fmt(q0)} C, [{fmt(ex)} V/m, 0 V/m, 0 V/m], [0 m/s, 0 m/s, 0 m/s], [0 T, 0 T, {fmt(bz)} T]) - [{fmt10(fx1)} N, 0 N, 0 N]) < {tol(fx1)} N;\n}}"
    )
    ref = "implements LorentzSpec;\nfn lorentz(q_c: C, E_vec: vec3<V/m>, v_vec: vec3<m/s>, B_vec: vec3<T>) -> vec3<N> { q_c * (E_vec + cross(v_vec, B_vec)) }"
    d1 = "implements LorentzSpec;\nfn lorentz(q_c: C, E_vec: vec3<V/m>, v_vec: vec3<m/s>, B_vec: vec3<T>) -> vec3<N> { q_c * (E_vec + cross(B_vec, v_vec)) }"
    d2 = "implements LorentzSpec;\nfn lorentz(q_c: C, E_vec: vec3<V/m>, v_vec: vec3<m/s>, B_vec: vec3<T>) -> vec3<N> { q_c * E_vec }"
    return _PACK.task(
        "em_lorentz_vec3_fn", "fn_synthesis", split, idx, 3,
        f"Implement `fn lorentz(q_c: C, E_vec: vec3<V/m>, v_vec: vec3<m/s>, B_vec: vec3<T>) -> vec3<N>` using `cross` under `LorentzSpec` (q_c={fmt(q0)} C, Ex={fmt(ex)} V/m, vx={fmt(vx)} m/s, Bz={fmt(bz)} T).",
        spec, ref, entry_fn="lorentz",
        sample_inputs={"q_c": qty(q0, "C"), "E_vec": vec_qty([ex, 0.0, 0.0], "V/m"), "v_vec": vec_qty([vx, 0.0, 0.0], "m/s"), "B_vec": vec_qty([0.0, 0.0, bz], "T")},
        expected_output=[fx1, fy1, 0.0], dummy_candidates=(d1, d2), parameters={"q_c": q0, "Ex": ex, "vx": vx, "Bz": bz},
    )


def _rlc_impedance_complex_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    r0 = split_uniform(rng, split, (10.0, 60.0), (80.0, 250.0))
    w0 = split_uniform(rng, split, (100.0, 400.0), (600.0, 2000.0))
    l0 = split_uniform(rng, split, (0.02, 0.1), (0.15, 0.5))
    c0 = split_log_uniform(rng, split, (1e-5, 5e-5), (8e-5, 4e-4))
    im1, im2 = w0 * l0 - 1.0 / (w0 * c0), 2.0 * w0 * l0 - 1.0 / (2.0 * w0 * c0)
    spec = (
        "spec RlcImpedanceSpec {\n  fn rlc_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm>;\n"
        f"  property: abs(rlc_z({fmt(r0)} Ohm, {fmt(w0)} rad/s, {fmt(l0)} H, {fmt(c0)} F) - complex({fmt(r0)} Ohm, {fmt10(im1)} Ohm)) < {tol(math.hypot(r0, im1))} Ohm;\n"
        f"  property: abs(rlc_z({fmt(r0)} Ohm, {fmt(2.0 * w0)} rad/s, {fmt(l0)} H, {fmt(c0)} F) - complex({fmt(r0)} Ohm, {fmt10(im2)} Ohm)) < {tol(math.hypot(r0, im2))} Ohm;\n"
        f"  property: abs(rlc_z(0 Ohm, {fmt(w0)} rad/s, {fmt(l0)} H, {fmt(c0)} F) - complex(0 Ohm, {fmt10(im1)} Ohm)) < {tol(im1)} Ohm;\n}}"
    )
    ref = "implements RlcImpedanceSpec;\nfn rlc_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm> { complex(R_ohm, omega * L_ind - 1 / (omega * C_cap)) }"
    d1 = "implements RlcImpedanceSpec;\nfn rlc_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm> { complex(R_ohm, omega * L_ind + 1 / (omega * C_cap)) }"
    d2 = "implements RlcImpedanceSpec;\nfn rlc_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm> { complex(R_ohm, omega * L_ind) }"
    return _PACK.task(
        "em_rlc_impedance_complex_fn", "fn_synthesis", split, idx, 3,
        f"Synthesize `fn rlc_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm>` for series AC impedance under `RlcImpedanceSpec` (R_ohm={fmt(r0)} Ohm, omega={fmt(w0)} rad/s, L_ind={fmt(l0)} H, C_cap={fmt(c0)} F).",
        spec, ref, entry_fn="rlc_z",
        sample_inputs={"R_ohm": qty(r0, "Ohm"), "omega": qty(w0, "rad/s"), "L_ind": qty(l0, "H"), "C_cap": qty(c0, "F")},
        expected_output=complex(r0, im1), dummy_candidates=(d1, d2),
        parameters={"R_ohm": r0, "omega": w0, "L_ind": l0, "C_cap": c0},
    )


def _magnetic_flux_fn(rng: random.Random, split: Split, idx: int) -> SpecTask:
    b0 = split_uniform(rng, split, (0.1, 1.5), (2.0, 8.0))
    a0 = split_uniform(rng, split, (0.05, 0.5), (0.8, 3.0))
    th = split_uniform(rng, split, (0.1, 0.7), (0.8, 1.3))
    phi = b0 * a0 * math.cos(th)
    return _PACK.fn_task(
        "em_magnetic_flux_fn", split, idx, 1, "FluxFnSpec", "loop_flux", "loop_flux(B_mag: T, area: m^2, theta: rad) -> Wb",
        "B_mag >= 0 T, area > 0 m^2", "result / area == B_mag * cos(theta)",
        f"abs(loop_flux({fmt(b0)} T, {fmt(a0)} m^2, {fmt(th)} rad) - {fmt10(phi)} Wb) < {tol(phi)} Wb",
        "B_mag * area * cos(theta)", "B_mag * area * sin(theta)", "B_mag * area",
        f"Implement `fn loop_flux(B_mag: T, area: m^2, theta: rad) -> Wb` in Arche for `FluxFnSpec` (B_mag={fmt(b0)} T, area={fmt(a0)} m^2, theta={fmt(th)} rad).",
        {"B_mag": qty(b0, "T"), "area": qty(a0, "m^2"), "theta": qty(th, "rad")}, phi, {"B_mag": b0, "area": a0, "theta": th},
    )


def _coulomb_static_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    q1 = split_log_uniform(rng, split, (1e-6, 5e-6), (8e-6, 3e-5))
    q2 = split_log_uniform(rng, split, (1e-6, 4e-6), (6e-6, 2e-5))
    r0 = split_uniform(rng, split, (0.2, 0.8), (1.0, 3.0))
    fld = "field StaticPair { q1: C; q2: C; r_sep: m; v_drift: m/s; F_c: N; regime: r_sep > 0; regime: F_c >= 0; assume: v_drift < 0.01 * c; }\n"
    pvals = f"q1 = {fmt(q1)} C, q2 = {fmt(q2)} C, r_sep = {fmt(r0)} m, v_drift = 0.001 m/s, F_c = q1 * q2 / (4 * pi * eps_0 * r_sep^2)"
    eqs = "  eq: F_c * 4 * pi * eps_0 * r_sep^2 = q1 * q2;"
    inv = f"  invariant: q1 == {fmt(q1)} C;\n  invariant: q2 == {fmt(q2)} C;\n  invariant: r_sep == {fmt(r0)} m;\n  invariant: abs(F_c - q1 * q2 / (4 * pi * eps_0 * r_sep^2)) < 1e-4 N;"
    ref = f"implements CoulombModelSpec;\n{fld}system ChargePair : StaticPair {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "em_coulomb_static_model", split, idx, 2, "CoulombModelSpec", fld, "ChargePair", "StaticPair",
        "q1: C, q2: C, r_sep: m, v_drift: m/s, F_c: N", pvals, eqs, inv,
        f"Model `field StaticPair` and `system ChargePair` under `CoulombModelSpec` (`v_drift < 0.01 * c`) for q1={fmt(q1)} C, q2={fmt(q2)} C, r_sep={fmt(r0)} m.",
        ref.replace("v_drift = 0.001 m/s", "v_drift = 0.05 * c"), ref.replace("r_sep^2", "r_sep * 1 m", 1),
        {"q1": q1, "q2": q2, "r_sep": r0},
    )


def _rlc_power_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    r0 = split_uniform(rng, split, (5.0, 40.0), (50.0, 200.0))
    l0 = split_uniform(rng, split, (0.05, 0.3), (0.5, 2.0))
    c0 = split_log_uniform(rng, split, (1e-5, 1e-4), (2e-4, 2e-3))
    i0 = split_uniform(rng, split, (0.5, 3.0), (4.0, 12.0))
    v0 = split_uniform(rng, split, (5.0, 24.0), (30.0, 120.0))
    fld = "field CircuitNode { R_ohm: Ohm; L_ind: H; C_cap: F; I_cur: A; V_cap: V; P_diss: W; U_mag: J; U_elec: J; regime: R_ohm > 0; regime: L_ind > 0; regime: C_cap > 0; regime: P_diss >= 0; }\n"
    pvals = f"R_ohm = {fmt(r0)} Ohm, L_ind = {fmt(l0)} H, C_cap = {fmt(c0)} F, I_cur = {fmt(i0)} A, V_cap = {fmt(v0)} V, P_diss = I_cur^2 * R_ohm, U_mag = 0.5 * L_ind * I_cur^2, U_elec = 0.5 * C_cap * V_cap^2"
    eqs = "  eq: P_diss = I_cur^2 * R_ohm;\n  eq: U_mag = 0.5 * L_ind * I_cur^2;\n  eq: U_elec = 0.5 * C_cap * V_cap^2;"
    inv = f"  invariant: R_ohm == {fmt(r0)} Ohm;\n  invariant: I_cur == {fmt(i0)} A;\n  invariant: V_cap == {fmt(v0)} V;\n  invariant: abs(P_diss - I_cur^2 * R_ohm) < 1e-3 W;\n  invariant: abs(U_mag - 0.5 * L_ind * I_cur^2) < 1e-4 J;"
    ref = f"implements CircuitEnergySpec;\n{fld}system RlcLoad : CircuitNode {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "em_rlc_power_model", split, idx, 3, "CircuitEnergySpec", fld, "RlcLoad", "CircuitNode",
        "R_ohm: Ohm, L_ind: H, C_cap: F, I_cur: A, V_cap: V, P_diss: W, U_mag: J, U_elec: J", pvals, eqs, inv,
        f"Build `field CircuitNode` and `system RlcLoad` for `CircuitEnergySpec` with R_ohm={fmt(r0)} Ohm, L_ind={fmt(l0)} H, C_cap={fmt(c0)} F, I_cur={fmt(i0)} A, V_cap={fmt(v0)} V.",
        ref.replace("U_mag = 0.5 * L_ind * I_cur^2,", "U_mag = L_ind * I_cur^2,"), ref.replace("P_diss >= 0;", "P_diss >= -10;"),
        {"R_ohm": r0, "L_ind": l0, "C_cap": c0, "I_cur": i0, "V_cap": v0},
    )


def _magnetic_flux_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    b0 = split_uniform(rng, split, (0.2, 1.8), (2.5, 9.0))
    a0 = split_uniform(rng, split, (0.04, 0.4), (0.6, 2.5))
    th = split_uniform(rng, split, (0.1, 0.6), (0.7, 1.2))
    fld = "field FluxLoop { B_mag: T; area: m^2; theta: rad; Phi_B: Wb; regime: B_mag > 0; regime: area > 0; regime: Phi_B >= 0; }\n"
    pvals = f"B_mag = {fmt(b0)} T, area = {fmt(a0)} m^2, theta = {fmt(th)} rad, Phi_B = B_mag * area * cos(theta)"
    eqs = "  eq: Phi_B = B_mag * area * cos(theta);"
    inv = f"  invariant: B_mag == {fmt(b0)} T;\n  invariant: area == {fmt(a0)} m^2;\n  invariant: theta == {fmt(th)} rad;\n  invariant: abs(Phi_B - B_mag * area * cos(theta)) < 1e-4 Wb;"
    ref = f"implements FluxModelSpec;\n{fld}system Coil : FluxLoop {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "em_magnetic_flux_model", split, idx, 2, "FluxModelSpec", fld, "Coil", "FluxLoop",
        "B_mag: T, area: m^2, theta: rad, Phi_B: Wb", pvals, eqs, inv,
        f"Construct `field FluxLoop` and `system Coil` satisfying `FluxModelSpec` at B_mag={fmt(b0)} T, area={fmt(a0)} m^2, theta={fmt(th)} rad.",
        ref.replace("Phi_B = B_mag * area * cos(theta)", "Phi_B = B_mag * area * sin(theta)", 1), ref.replace("regime: B_mag > 0;", ""),
        {"B_mag": b0, "area": a0, "theta": th},
    )


def _solenoid_energy_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    nt = split_uniform(rng, split, (200.0, 1000.0), (1500.0, 5000.0))
    i0 = split_uniform(rng, split, (1.0, 5.0), (6.0, 20.0))
    fld = "field SolenoidField { n_turns: 1/m; I_cur: A; B_mag: T; u_B: J/m^3; regime: n_turns > 0; regime: I_cur > 0; regime: u_B >= 0; }\n"
    pvals = f"n_turns = {fmt(nt)} m^-1, I_cur = {fmt(i0)} A, B_mag = mu_0 * n_turns * I_cur, u_B = B_mag^2 / (2 * mu_0)"
    eqs = "  eq: B_mag = mu_0 * n_turns * I_cur;\n  eq: u_B = B_mag^2 / (2 * mu_0);"
    inv = f"  invariant: n_turns == {fmt(nt)} m^-1;\n  invariant: I_cur == {fmt(i0)} A;\n  invariant: abs(u_B - B_mag^2 / (2 * mu_0)) < 1e-4 J/m^3;"
    ref = f"implements SolenoidSpec;\n{fld}system Core : SolenoidField {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "em_solenoid_energy_model", split, idx, 3, "SolenoidSpec", fld, "Core", "SolenoidField",
        "n_turns: 1/m, I_cur: A, B_mag: T, u_B: J/m^3", pvals, eqs, inv,
        f"Model `field SolenoidField` and `system Core` using `mu_0` for `SolenoidSpec` with n_turns={fmt(nt)} m^-1, I_cur={fmt(i0)} A.",
        ref.replace("u_B = B_mag^2 / (2 * mu_0)", "u_B = B_mag^2 / mu_0", 1), ref.replace("eq: B_mag = mu_0 * n_turns * I_cur;", "eq: B_mag = B_mag;"),
        {"n_turns": nt, "I_cur": i0},
    )


def _repair_cap_energy_factor(rng: random.Random, split: Split, idx: int) -> SpecTask:
    c0 = split_log_uniform(rng, split, (1e-5, 2e-4), (5e-4, 5e-3))
    v0 = split_uniform(rng, split, (5.0, 25.0), (30.0, 120.0))
    exp = 0.5 * c0 * v0 * v0
    return _PACK.fn_task(
        "em_repair_cap_energy_factor", split, idx, 2, "CapEnergyRepairSpec", "cap_energy",
        "cap_energy(C_cap: F, V_cap: V) -> J", "C_cap > 0 F", "2 * result == C_cap * V_cap^2",
        f"abs(cap_energy({fmt(c0)} F, {fmt(v0)} V) - {fmt10(exp)} J) < {tol(exp)} J",
        "0.5 * C_cap * V_cap^2", "C_cap * V_cap^2", "2 * C_cap * V_cap^2",
        f"Repair the missing 0.5 factor in `fn cap_energy(C_cap: F, V_cap: V) -> J` against `CapEnergyRepairSpec` (C_cap={fmt(c0)} F, V_cap={fmt(v0)} V).",
        {"C_cap": qty(c0, "F"), "V_cap": qty(v0, "V")}, exp, {"C_cap": c0, "V_cap": v0}, is_repair=True,
    )


def _repair_ohmic_unit(rng: random.Random, split: Split, idx: int) -> SpecTask:
    v0 = split_uniform(rng, split, (5.0, 24.0), (30.0, 120.0))
    r0 = split_uniform(rng, split, (10.0, 100.0), (150.0, 600.0))
    exp = v0 * v0 / r0
    return _PACK.fn_task(
        "em_repair_ohmic_unit", split, idx, 2, "OhmicRepairSpec", "resistor_power",
        "resistor_power(V_src: V, R_ohm: Ohm) -> W", "R_ohm > 0 Ohm", "result * R_ohm == V_src^2",
        f"abs(resistor_power({fmt(v0)} V, {fmt(r0)} Ohm) - {fmt10(exp)} W) < {tol(exp)} W",
        "V_src^2 / R_ohm", "V_src * R_ohm", "0.5 * V_src^2 / R_ohm",
        f"Fix the unit mismatch in `fn resistor_power(V_src: V, R_ohm: Ohm) -> W` for `OhmicRepairSpec` (V_src={fmt(v0)} V, R_ohm={fmt(r0)} Ohm).",
        {"V_src": qty(v0, "V"), "R_ohm": qty(r0, "Ohm")}, exp, {"V_src": v0, "R_ohm": r0}, is_repair=True,
    )


def _repair_rlc_reactance_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    r0 = split_uniform(rng, split, (15.0, 50.0), (60.0, 200.0))
    w0 = split_uniform(rng, split, (120.0, 350.0), (500.0, 1500.0))
    l0 = split_uniform(rng, split, (0.04, 0.12), (0.2, 0.6))
    c0 = split_log_uniform(rng, split, (1e-5, 4e-5), (6e-5, 3e-4))
    im1, im2 = w0 * l0 - 1.0 / (w0 * c0), 0.5 * w0 * l0 - 1.0 / (0.5 * w0 * c0)
    spec = (
        "spec ReactanceRepairSpec {\n  fn series_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm>;\n"
        f"  property: abs(series_z({fmt(r0)} Ohm, {fmt(w0)} rad/s, {fmt(l0)} H, {fmt(c0)} F) - complex({fmt(r0)} Ohm, {fmt10(im1)} Ohm)) < {tol(math.hypot(r0, im1))} Ohm;\n"
        f"  property: abs(series_z({fmt(r0)} Ohm, {fmt(0.5 * w0)} rad/s, {fmt(l0)} H, {fmt(c0)} F) - complex({fmt(r0)} Ohm, {fmt10(im2)} Ohm)) < {tol(math.hypot(r0, im2))} Ohm;\n"
        f"  property: abs(series_z(0 Ohm, {fmt(w0)} rad/s, {fmt(l0)} H, {fmt(c0)} F) - complex(0 Ohm, {fmt10(im1)} Ohm)) < {tol(im1)} Ohm;\n}}"
    )
    starter = "implements ReactanceRepairSpec;\nfn series_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm> { complex(R_ohm, omega * L_ind + 1 / (omega * C_cap)) }"
    ref = "implements ReactanceRepairSpec;\nfn series_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm> { complex(R_ohm, omega * L_ind - 1 / (omega * C_cap)) }"
    d1 = "implements ReactanceRepairSpec;\nfn series_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm> { complex(R_ohm, 0 Ohm) }"
    return _PACK.task(
        "em_repair_rlc_reactance_sign", "bug_repair", split, idx, 3,
        f"Fix the capacitive reactance sign bug in `fn series_z(R_ohm: Ohm, omega: rad/s, L_ind: H, C_cap: F) -> complex<Ohm>` under `ReactanceRepairSpec` (R_ohm={fmt(r0)} Ohm, omega={fmt(w0)} rad/s, L_ind={fmt(l0)} H, C_cap={fmt(c0)} F).",
        spec, ref, starter_source=starter, entry_fn="series_z",
        sample_inputs={"R_ohm": qty(r0, "Ohm"), "omega": qty(w0, "rad/s"), "L_ind": qty(l0, "H"), "C_cap": qty(c0, "F")},
        expected_output=complex(r0, im1), dummy_candidates=(d1,),
        parameters={"R_ohm": r0, "omega": w0, "L_ind": l0, "C_cap": c0},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    _PACK.fam("em_rlc_resonance_derive", "derive_proof", 2, _rlc_resonance_derive),
    _PACK.fam("em_wave_speed_derive", "derive_proof", 3, _wave_speed_derive),
    _PACK.fam("em_rc_discharge_ode_derive", "derive_proof", 5, _rc_discharge_ode_derive),
    _PACK.fam("em_cyclotron_radius_derive", "derive_proof", 3, _cyclotron_radius_derive, eval_only=True),
    _PACK.fam("em_lorentz_vec3_fn", "fn_synthesis", 3, _lorentz_vec3_fn),
    _PACK.fam("em_rlc_impedance_complex_fn", "fn_synthesis", 3, _rlc_impedance_complex_fn),
    _PACK.fam("em_magnetic_flux_fn", "fn_synthesis", 1, _magnetic_flux_fn),
    _PACK.fam("em_coulomb_static_model", "physical_model", 2, _coulomb_static_model),
    _PACK.fam("em_rlc_power_model", "physical_model", 3, _rlc_power_model),
    _PACK.fam("em_magnetic_flux_model", "physical_model", 2, _magnetic_flux_model),
    _PACK.fam("em_solenoid_energy_model", "physical_model", 3, _solenoid_energy_model, eval_only=True),
    _PACK.fam("em_repair_cap_energy_factor", "bug_repair", 2, _repair_cap_energy_factor),
    _PACK.fam("em_repair_ohmic_unit", "bug_repair", 2, _repair_ohmic_unit),
    _PACK.fam("em_repair_rlc_reactance_sign", "bug_repair", 3, _repair_rlc_reactance_sign, eval_only=True),
)
