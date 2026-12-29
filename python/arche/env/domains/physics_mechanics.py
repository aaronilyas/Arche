"""Mechanics STEM RLVR task families (`derive_proof`, `fn_synthesis`, `physical_model`, `bug_repair`).
Inputs: seeded `random.Random`, `Split`, `int` index; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, qty, split_log_uniform, split_uniform
from arche.env.domains._physics_common import DomainPack, fmt10, tol, vec_qty
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_PACK = DomainPack("physics", "mechanics")
_G = 6.67430e-11
_C = 299792458.0


def _pendulum_period(rng: random.Random, split: Split, idx: int) -> SpecTask:
    l0 = split_uniform(rng, split, (0.2, 4.0), (5.0, 20.0))
    g0 = split_uniform(rng, split, (8.5, 10.5), (1.5, 6.0))
    exp = 2 * math.pi * math.sqrt(l0 / g0)
    return _PACK.derive_task(
        "phys_mech_pendulum_period", split, idx, 2, "PendulumSpec", "period", "period(l: m, g: m/s^2) -> s",
        "l > 0 m, g > 0 m/s^2", "2 * pi * sqrt(l / g)",
        f"abs(period({fmt(l0)} m, {fmt(g0)} m/s^2) - {fmt10(exp)} s) < {tol(exp)} s",
        "  step omega = sqrt(g / l) by: definition;\n  step T = 2 * pi / omega by: algebra;\n  step = 2 * pi * sqrt(l / g) by: algebra;\n  conclude T",
        "  step omega = sqrt(g / l) by: definition;\n  step T = pi / omega by: algebra;\n  step = pi * sqrt(l / g) by: algebra;\n  conclude T",
        f"Write an Arche `derive period(l: m, g: m/s^2) -> s` proving small-angle pendulum period for `PendulumSpec` (probe l={fmt(l0)} m, g={fmt(g0)} m/s^2).",
        {"l": qty(l0, "m"), "g": qty(g0, "m/s^2")}, exp, {"l": l0, "g": g0},
    )


def _escape_velocity(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_log_uniform(rng, split, (1e22, 1e25), (1e26, 5e27))
    r0 = split_log_uniform(rng, split, (1e6, 2e7), (5e7, 5e8))
    exp = math.sqrt(2 * _G * m0 / r0)
    return _PACK.derive_task(
        "phys_mech_escape_velocity", split, idx, 3, "EscapeSpec", "v_escape", "v_escape(mass: kg, rad_p: m) -> m/s",
        "mass > 0 kg, rad_p > 0 m", "sqrt(2 * G * mass / rad_p)",
        f"abs(v_escape({fmt(m0)} kg, {fmt(r0)} m) - {fmt10(exp)} m/s) < {tol(exp)} m/s",
        "  step v_sq = 2 * G * mass / rad_p by: definition;\n  step v_esc = sqrt(v_sq) by: algebra;\n  step = sqrt(2 * G * mass / rad_p) by: algebra;\n  conclude v_esc",
        "  step v_sq = G * mass / rad_p by: definition;\n  step v_esc = sqrt(v_sq) by: algebra;\n  conclude v_esc",
        f"Write an Arche `derive v_escape(mass: kg, rad_p: m) -> m/s` using built-in `G` to satisfy `EscapeSpec` (probe mass={fmt(m0)} kg, rad_p={fmt(r0)} m).",
        {"mass": qty(m0, "kg"), "rad_p": qty(r0, "m")}, exp, {"mass": m0, "rad_p": r0},
    )


def _kepler_orbital_period(rng: random.Random, split: Split, idx: int) -> SpecTask:
    r0 = split_log_uniform(rng, split, (1e6, 5e6), (1e7, 5e8))
    m0 = split_log_uniform(rng, split, (1e22, 1e24), (1e25, 2e27))
    exp = 2 * math.pi * (r0 ** 1.5) / math.sqrt(_G * m0)
    return _PACK.derive_task(
        "phys_mech_kepler_orbital_period", split, idx, 3, "KeplerSpec", "orbital_period", "orbital_period(r_orb: m, mass: kg) -> s",
        "r_orb > 0 m, mass > 0 kg", "2 * pi * r_orb^(3/2) / sqrt(G * mass)",
        f"abs(orbital_period({fmt(r0)} m, {fmt(m0)} kg) - {fmt10(exp)} s) < {tol(exp)} s",
        "  step v_orb = sqrt(G * mass / r_orb) by: definition;\n  step T_orb = 2 * pi * r_orb / v_orb by: algebra;\n  step = 2 * pi * r_orb^(3/2) / sqrt(G * mass) by: algebra;\n  conclude T_orb",
        "  step v_orb = sqrt(G * mass / r_orb) by: definition;\n  step T_orb = pi * r_orb / v_orb by: algebra;\n  conclude T_orb",
        f"Author an Arche `derive orbital_period(r_orb: m, mass: kg) -> s` proving Kepler's `m^(3/2)` law under `KeplerSpec` (probe r_orb={fmt(r0)} m, mass={fmt(m0)} kg).",
        {"r_orb": qty(r0, "m"), "mass": qty(m0, "kg")}, exp, {"r_orb": r0, "mass": m0},
    )


def _harmonic_ode(rng: random.Random, split: Split, idx: int) -> SpecTask:
    amp = split_uniform(rng, split, (0.1, 2.0), (3.0, 10.0))
    w0 = split_uniform(rng, split, (1.0, 8.0), (10.0, 25.0))
    t0 = split_uniform(rng, split, (0.1, 1.5), (2.0, 5.0))
    exp = amp * math.cos(w0 * t0)
    return _PACK.derive_task(
        "phys_mech_harmonic_ode", split, idx, 5, "HarmonicOdeSpec", "sho_pos", "sho_pos(amp: m, omega: rad/s, t: s) -> m",
        "amp > 0 m, omega > 0 rad/s", "amp * cos(omega * t)",
        f"abs(sho_pos({fmt(amp)} m, {fmt(w0)} rad/s, {fmt(t0)} s) - {fmt10(exp)} m) < {tol(exp)} m",
        "  step x = amp * cos(omega * t) by: definition;\n  step v = -amp * omega * sin(omega * t) by: definition;\n  step ddt(x) == v by: calculus;\n  step ddt(v) == -omega^2 * x by: calculus;\n  conclude x",
        "  step x = amp * cos(omega * t) by: definition;\n  step v = -amp * omega * sin(omega * t) by: definition;\n  step ddt(v) == omega^2 * x by: calculus;\n  conclude x",
        f"Author an Arche `derive sho_pos(amp: m, omega: rad/s, t: s) -> m` verifying the harmonic oscillator ODE with `ddt` for `HarmonicOdeSpec` (amp={fmt(amp)} m, omega={fmt(w0)} rad/s, t={fmt(t0)} s).",
        {"amp": qty(amp, "m"), "omega": qty(w0, "rad/s"), "t": qty(t0, "s")}, exp, {"amp": amp, "omega": w0, "t": t0},
    )


def _vec3_torque(rng: random.Random, split: Split, idx: int) -> SpecTask:
    rx = split_uniform(rng, split, (1.0, 4.0), (5.0, 12.0))
    ry = split_uniform(rng, split, (0.5, 3.0), (4.0, 9.0))
    fy = split_uniform(rng, split, (2.0, 6.0), (8.0, 20.0))
    fz = split_uniform(rng, split, (1.0, 5.0), (6.0, 15.0))
    tx1, ty1, tz1 = ry * fz, -rx * fz, rx * fy
    t1 = tol(math.sqrt(tx1 * tx1 + ty1 * ty1 + tz1 * tz1))
    spec = (
        "spec TorqueSpec {\n  fn torque(r: vec3<m>, f: vec3<N>) -> vec3<N*m>;\n"
        f"  property: norm(torque([{fmt(rx)} m, {fmt(ry)} m, 0 m], [0 N, {fmt(fy)} N, {fmt(fz)} N]) - [{fmt10(tx1)} N*m, {fmt10(ty1)} N*m, {fmt10(tz1)} N*m]) < {t1} N*m;\n"
        f"  property: norm(torque([0 m, {fmt(ry)} m, 0 m], [0 N, 0 N, {fmt(fz)} N]) - [{fmt10(ry * fz)} N*m, 0 N*m, 0 N*m]) < {tol(ry * fz)} N*m;\n"
        f"  property: norm(torque([{fmt(rx)} m, 0 m, 0 m], [0 N, {fmt(fy)} N, 0 N]) - [0 N*m, 0 N*m, {fmt10(rx * fy)} N*m]) < {tol(rx * fy)} N*m;\n}}"
    )
    ref = "implements TorqueSpec;\nfn torque(r: vec3<m>, f: vec3<N>) -> vec3<N*m> { cross(r, f) }"
    d1 = "implements TorqueSpec;\nfn torque(r: vec3<m>, f: vec3<N>) -> vec3<N*m> { cross(f, r) }"
    d2 = "implements TorqueSpec;\nfn torque(r: vec3<m>, f: vec3<N>) -> vec3<N*m> { [0 N*m, 0 N*m, 0 N*m] }"
    return _PACK.task(
        "phys_mech_vec3_torque", "fn_synthesis", split, idx, 2,
        f"Implement `fn torque(r: vec3<m>, f: vec3<N>) -> vec3<N*m>` in Arche for `TorqueSpec` (r=[{fmt(rx)}, {fmt(ry)}, 0] m, f=[0, {fmt(fy)}, {fmt(fz)}] N).",
        spec, ref, entry_fn="torque", sample_inputs={"r": vec_qty([rx, ry, 0.0], "m"), "f": vec_qty([0.0, fy, fz], "N")},
        expected_output=[tx1, ty1, tz1], dummy_candidates=(d1, d2), parameters={"rx": rx, "ry": ry, "fy": fy, "fz": fz},
    )


def _vec3_momentum_ke(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_uniform(rng, split, (1.0, 5.0), (6.0, 20.0))
    vx = split_uniform(rng, split, (1.0, 4.0), (5.0, 12.0))
    vy = split_uniform(rng, split, (2.0, 6.0), (7.0, 15.0))
    vz = split_uniform(rng, split, (0.5, 3.0), (4.0, 10.0))
    ke1, ke2 = 0.5 * m0 * (vx * vx + vy * vy + vz * vz), 0.5 * m0 * vx * vx
    spec = (
        "spec Kinetic3DSpec {\n  fn kinetic_3d(mass: kg, vel: vec3<m/s>) -> J;\n"
        f"  property: abs(kinetic_3d({fmt(m0)} kg, [{fmt(vx)} m/s, {fmt(vy)} m/s, {fmt(vz)} m/s]) - {fmt10(ke1)} J) < {tol(ke1)} J;\n"
        f"  property: abs(kinetic_3d({fmt(m0)} kg, [{fmt(vx)} m/s, 0 m/s, 0 m/s]) - {fmt10(ke2)} J) < {tol(ke2)} J;\n"
        f"  property: abs(kinetic_3d({fmt(m0)} kg, [0 m/s, 0 m/s, 0 m/s]) - 0 J) < 1e-5 J;\n}}"
    )
    ref = "implements Kinetic3DSpec;\nfn kinetic_3d(mass: kg, vel: vec3<m/s>) -> J { 0.5 * mass * norm(vel)^2 }"
    d1 = "implements Kinetic3DSpec;\nfn kinetic_3d(mass: kg, vel: vec3<m/s>) -> J { mass * norm(vel)^2 }"
    d2 = "implements Kinetic3DSpec;\nfn kinetic_3d(mass: kg, vel: vec3<m/s>) -> J { 0.5 * mass * dot(vel, [1 m/s, 0 m/s, 0 m/s]) }"
    return _PACK.task(
        "phys_mech_vec3_momentum_ke", "fn_synthesis", split, idx, 1,
        f"Implement `fn kinetic_3d(mass: kg, vel: vec3<m/s>) -> J` in Arche for `Kinetic3DSpec` (mass={fmt(m0)} kg, vel=[{fmt(vx)}, {fmt(vy)}, {fmt(vz)}] m/s).",
        spec, ref, entry_fn="kinetic_3d", sample_inputs={"mass": qty(m0, "kg"), "vel": vec_qty([vx, vy, vz], "m/s")},
        expected_output=ke1, dummy_candidates=(d1, d2), parameters={"mass": m0, "vx": vx, "vy": vy, "vz": vz},
    )


def _spring_work_integrate(rng: random.Random, split: Split, idx: int) -> SpecTask:
    k1 = split_uniform(rng, split, (5.0, 20.0), (25.0, 60.0))
    k2 = split_uniform(rng, split, (1.0, 6.0), (8.0, 20.0))
    d0 = split_uniform(rng, split, (0.5, 2.0), (2.5, 5.0))
    w = lambda a, b, x: 0.5 * a * x * x + (b * x ** 3) / 3.0
    w1, w2, w3 = w(k1, k2, d0), w(k1, 0.0, d0), w(0.0, k2, d0)
    spec = (
        "spec SpringWorkSpec {\n  fn spring_work(k1: N/m, k2: N/m^2, dist: m) -> J;\n"
        f"  property: abs(spring_work({fmt(k1)} N/m, {fmt(k2)} N/m^2, {fmt(d0)} m) - {fmt10(w1)} J) < {tol(w1)} J;\n"
        f"  property: abs(spring_work({fmt(k1)} N/m, 0 N/m^2, {fmt(d0)} m) - {fmt10(w2)} J) < {tol(w2)} J;\n"
        f"  property: abs(spring_work(0 N/m, {fmt(k2)} N/m^2, {fmt(d0)} m) - {fmt10(w3)} J) < {tol(w3)} J;\n}}"
    )
    ref = "implements SpringWorkSpec;\nfn spring_work(k1: N/m, k2: N/m^2, dist: m) -> J { integrate(|x: m| -> N { k1 * x + k2 * x^2 }, 0 m, dist, 4) }"
    d1 = "implements SpringWorkSpec;\nfn spring_work(k1: N/m, k2: N/m^2, dist: m) -> J { 0.5 * k1 * dist^2 }"
    d2 = "implements SpringWorkSpec;\nfn spring_work(k1: N/m, k2: N/m^2, dist: m) -> J { (k1 * dist + k2 * dist^2) * dist }"
    return _PACK.task(
        "phys_mech_spring_work_integrate", "fn_synthesis", split, idx, 3,
        f"Implement `fn spring_work(k1: N/m, k2: N/m^2, dist: m) -> J` using Arche `integrate` for F(x)=k1*x+k2*x^2 under `SpringWorkSpec` (k1={fmt(k1)} N/m, k2={fmt(k2)} N/m^2, dist={fmt(d0)} m).",
        spec, ref, entry_fn="spring_work", sample_inputs={"k1": qty(k1, "N/m"), "k2": qty(k2, "N/m^2"), "dist": qty(d0, "m")},
        expected_output=w1, dummy_candidates=(d1, d2), parameters={"k1": k1, "k2": k2, "dist": d0},
    )


def _damped_ode_step(rng: random.Random, split: Split, idx: int) -> SpecTask:
    v0 = split_uniform(rng, split, (5.0, 20.0), (25.0, 80.0))
    gam = split_uniform(rng, split, (0.2, 0.8), (1.0, 2.0))
    dt = split_uniform(rng, split, (0.02, 0.04), (0.05, 0.08))
    vf, vf2 = v0 * math.exp(-gam * 10.0 * dt), 0.5 * v0 * math.exp(-gam * 10.0 * dt)
    spec = (
        "spec DragOdeSpec {\n  fn drag_speed(v0: m/s, gamma: Hz, dt: s) -> m/s;\n"
        f"  property: abs(drag_speed({fmt(v0)} m/s, {fmt(gam)} Hz, {fmt(dt)} s) - {fmt10(vf)} m/s) < {tol(vf, floor=1e-2, rel=5e-4)} m/s;\n"
        f"  property: abs(drag_speed({fmt(0.5 * v0)} m/s, {fmt(gam)} Hz, {fmt(dt)} s) - {fmt10(vf2)} m/s) < {tol(vf2, floor=1e-2, rel=5e-4)} m/s;\n"
        f"  property: abs(drag_speed({fmt(v0)} m/s, 0 Hz, {fmt(dt)} s) - {fmt(v0)} m/s) < 1e-4 m/s;\n}}"
    )
    ref = "implements DragOdeSpec;\nfn drag_speed(v0: m/s, gamma: Hz, dt: s) -> m/s { ode_step(|t: s, v: m/s| -> m/s^2 { -gamma * v }, v0, 0 s, dt, 10) }"
    d1 = "implements DragOdeSpec;\nfn drag_speed(v0: m/s, gamma: Hz, dt: s) -> m/s { v0 }"
    d2 = "implements DragOdeSpec;\nfn drag_speed(v0: m/s, gamma: Hz, dt: s) -> m/s { v0 * (1 - 10 * gamma * dt) }"
    return _PACK.task(
        "phys_mech_damped_ode_step", "fn_synthesis", split, idx, 4,
        f"Implement `fn drag_speed(v0: m/s, gamma: Hz, dt: s) -> m/s` using Arche `ode_step` (10 RK4 steps) for `DragOdeSpec` (v0={fmt(v0)} m/s, gamma={fmt(gam)} Hz, dt={fmt(dt)} s).",
        spec, ref, entry_fn="drag_speed", sample_inputs={"v0": qty(v0, "m/s"), "gamma": qty(gam, "Hz"), "dt": qty(dt, "s")},
        expected_output=vf, dummy_candidates=(d1, d2), parameters={"v0": v0, "gamma": gam, "dt": dt},
    )


def _nonrel_particle_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_uniform(rng, split, (1.0, 10.0), (12.0, 50.0))
    v0 = split_uniform(rng, split, (10.0, 200.0), (300.0, 2000.0))
    fld = "field NonRelParticle { m: kg; v: m/s; E_k: J; regime: m > 0; regime: E_k >= 0; assume: v < 0.01 * c; }\n"
    pvals = f"m = {fmt(m0)} kg, v = {fmt(v0)} m/s, E_k = 0.5 * m * v^2"
    eqs = "  eq: E_k = 0.5 * m * v^2;"
    inv = f"  invariant: m == {fmt(m0)} kg;\n  invariant: v == {fmt(v0)} m/s;\n  invariant: abs(E_k - 0.5 * m * v^2) < {tol(0.5 * m0 * v0 * v0)} J;"
    ref = f"implements NonRelSpec;\n{fld}system Body : NonRelParticle {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_mech_nonrel_particle_model", split, idx, 2, "NonRelSpec", fld, "Body", "NonRelParticle",
        "m: kg, v: m/s, E_k: J", pvals, eqs, inv,
        f"Model `field NonRelParticle` and `system Body` satisfying `NonRelSpec` (`v < 0.01 * c`) at m={fmt(m0)} kg, v={fmt(v0)} m/s.",
        ref.replace(f"v = {fmt(v0)} m/s", "v = 0.05 * c"), ref.replace("E_k = 0.5 * m * v^2", "E_k = m * v^2", 1),
        {"m": m0, "v": v0},
    )


def _damped_oscillator_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_uniform(rng, split, (1.0, 5.0), (6.0, 15.0))
    k0 = split_uniform(rng, split, (10.0, 40.0), (50.0, 150.0))
    c0 = split_uniform(rng, split, (0.1, 1.0), (1.5, 4.0))
    x0 = split_uniform(rng, split, (0.1, 0.5), (0.6, 2.0))
    fld = "field SpringDamper { m: kg; k_s: N/m; c_d: N*s/m; x: m; v: m/s; speed: m/s; E_tot: J; regime: m > 0; regime: k_s > 0; regime: c_d >= 0; regime: E_tot >= 0; assume: speed < 0.01 * c; }\n"
    pvals = f"m = {fmt(m0)} kg, k_s = {fmt(k0)} N/m, c_d = {fmt(c0)} N*s/m, x = {fmt(x0)} m, v = 0 m/s, speed = abs(v), E_tot = 0.5 * m * v^2 + 0.5 * k_s * x^2"
    eqs = "  eq: ddt(x) = v;\n  eq: ddt(v) = -(k_s * x + c_d * v) / m;\n  eq: E_tot = 0.5 * m * v^2 + 0.5 * k_s * x^2;"
    inv = f"  invariant: m == {fmt(m0)} kg;\n  invariant: k_s == {fmt(k0)} N/m;\n  invariant: c_d == {fmt(c0)} N*s/m;\n  invariant: x == {fmt(x0)} m;\n  invariant: abs(E_tot - (0.5 * m * v^2 + 0.5 * k_s * x^2)) < 1e-3 J;"
    ref = f"implements OscModelSpec;\n{fld}system Osc : SpringDamper {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_mech_damped_oscillator_model", split, idx, 3, "OscModelSpec", fld, "Osc", "SpringDamper",
        "m: kg, k_s: N/m, c_d: N*s/m, x: m, v: m/s, speed: m/s, E_tot: J", pvals, eqs, inv,
        f"Construct `field SpringDamper` and `system Osc` for `OscModelSpec` with m={fmt(m0)} kg, k_s={fmt(k0)} N/m, c_d={fmt(c0)} N*s/m, x={fmt(x0)} m.",
        ref.replace("E_tot = 0.5 * m * v^2 + 0.5 * k_s * x^2", "E_tot = k_s * x^2", 1), ref.replace("c_d >= 0;", "c_d >= -1;"),
        {"m": m0, "k_s": k0, "c_d": c0, "x": x0},
    )


def _centripetal_orbit_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_log_uniform(rng, split, (1e23, 5e24), (1e25, 5e26))
    r0 = split_log_uniform(rng, split, (5e6, 2e7), (4e7, 4e8))
    fld = "field OrbitalCraft { M_body: kg; r_orb: m; v_orb: m/s; a_c: m/s^2; regime: M_body > 0; regime: r_orb > 0; regime: v_orb > 0; assume: v_orb < 0.01 * c; }\n"
    pvals = f"M_body = {fmt(m0)} kg, r_orb = {fmt(r0)} m, v_orb = sqrt(G * M_body / r_orb), a_c = v_orb^2 / r_orb"
    eqs = "  eq: v_orb^2 * r_orb = G * M_body;\n  eq: a_c = v_orb^2 / r_orb;"
    inv = f"  invariant: M_body == {fmt(m0)} kg;\n  invariant: r_orb == {fmt(r0)} m;\n  invariant: abs(v_orb - sqrt(G * M_body / r_orb)) < 1e-1 m/s;"
    ref = f"implements OrbitModelSpec;\n{fld}system Sat : OrbitalCraft {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_mech_centripetal_orbit_model", split, idx, 4, "OrbitModelSpec", fld, "Sat", "OrbitalCraft",
        "M_body: kg, r_orb: m, v_orb: m/s, a_c: m/s^2", pvals, eqs, inv,
        f"Construct `field OrbitalCraft` and `system Sat` under `OrbitModelSpec` for a circular orbit with M_body={fmt(m0)} kg, r_orb={fmt(r0)} m.",
        ref.replace("sqrt(G * M_body / r_orb)", "sqrt(2 * G * M_body / r_orb)"), ref.replace("assume: v_orb < 0.01 * c;", ""),
        {"M_body": m0, "r_orb": r0},
    )


def _repair_ke_factor(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_uniform(rng, split, (1.0, 8.0), (10.0, 40.0))
    v0 = split_uniform(rng, split, (2.0, 12.0), (15.0, 45.0))
    ke = 0.5 * m0 * v0 * v0
    spec = (
        "spec KeRepairSpec {\n  fn kinetic(mass: kg, speed: m/s) -> J requires: mass > 0 kg, speed >= 0 m/s ensures: 2 * result == mass * speed^2;\n"
        f"  property: abs(kinetic({fmt(m0)} kg, {fmt(v0)} m/s) - {fmt10(ke)} J) < {tol(ke)} J;\n}}"
    )
    starter = "implements KeRepairSpec;\nfn kinetic(mass: kg, speed: m/s) -> J { mass * speed^2 }"
    ref = "implements KeRepairSpec;\nfn kinetic(mass: kg, speed: m/s) -> J { 0.5 * mass * speed^2 }"
    d1 = "implements KeRepairSpec;\nfn kinetic(mass: kg, speed: m/s) -> J { 0.25 * mass * speed^2 }"
    return _PACK.task(
        "phys_mech_repair_ke_factor", "bug_repair", split, idx, 2,
        f"Repair the missing 0.5 factor in `fn kinetic(mass: kg, speed: m/s) -> J` against locked `KeRepairSpec` (mass={fmt(m0)} kg, speed={fmt(v0)} m/s).",
        spec, ref, starter_source=starter, entry_fn="kinetic", sample_inputs={"mass": qty(m0, "kg"), "speed": qty(v0, "m/s")},
        expected_output=ke, dummy_candidates=(d1,), parameters={"mass": m0, "speed": v0},
    )


def _repair_regime_speed(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_uniform(rng, split, (2.0, 15.0), (20.0, 80.0))
    v_ok = split_uniform(rng, split, (50.0, 500.0), (800.0, 4000.0))
    fld = "field Craft { m: kg; v: m/s; E_k: J; regime: m > 0; regime: E_k >= 0; assume: v < 0.01 * c; }\n"
    pvals = f"m = {fmt(m0)} kg, v = {fmt(v_ok)} m/s, E_k = 0.5 * m * v^2"
    eqs = "  eq: E_k = 0.5 * m * v^2;"
    inv = f"  invariant: m == {fmt(m0)} kg;\n  invariant: v == {fmt(v_ok)} m/s;\n  invariant: abs(E_k - 0.5 * m * v^2) < {tol(0.5 * m0 * v_ok * v_ok)} J;"
    ref = f"implements ProbeRepairSpec;\n{fld}system Probe : Craft {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_mech_repair_regime_speed", split, idx, 3, "ProbeRepairSpec", fld, "Probe", "Craft",
        "m: kg, v: m/s, E_k: J", pvals, eqs, inv,
        f"Fix the violated non-relativistic speed `v` in `system Probe : Craft` for `ProbeRepairSpec` (m={fmt(m0)} kg, target v={fmt(v_ok)} m/s).",
        ref.replace(f"v = {fmt(v_ok)} m/s", f"v = {fmt(0.05 * _C)} m/s"), ref.replace("assume: v < 0.01 * c;", "assume: v < c;"),
        {"m": m0, "v": v_ok}, is_repair=True,
    )


def _repair_derive_pendulum(rng: random.Random, split: Split, idx: int) -> SpecTask:
    m0 = split_uniform(rng, split, (0.5, 4.0), (5.0, 18.0))
    k0 = split_uniform(rng, split, (10.0, 50.0), (60.0, 200.0))
    exp = 2 * math.pi * math.sqrt(m0 / k0)
    return _PACK.derive_task(
        "phys_mech_repair_derive_pendulum", split, idx, 3, "SpringPeriodSpec", "spring_period", "spring_period(mass: kg, k_s: N/m) -> s",
        "mass > 0 kg, k_s > 0 N/m", "2 * pi * sqrt(mass / k_s)",
        f"abs(spring_period({fmt(m0)} kg, {fmt(k0)} N/m) - {fmt10(exp)} s) < {tol(exp)} s",
        "  step omega = sqrt(k_s / mass) by: definition;\n  step T = 2 * pi / omega by: algebra;\n  step = 2 * pi * sqrt(mass / k_s) by: algebra;\n  conclude T",
        "  step omega = sqrt(k_s / mass) by: definition;\n  step T = 2 * pi / omega by: algebra;\n  step = 4 * pi * sqrt(mass / k_s) by: algebra;\n  conclude T",
        f"Repair the faulty algebra step in `derive spring_period(mass: kg, k_s: N/m) -> s` under `SpringPeriodSpec` (mass={fmt(m0)} kg, k_s={fmt(k0)} N/m).",
        {"mass": qty(m0, "kg"), "k_s": qty(k0, "N/m")}, exp, {"mass": m0, "k_s": k0}, is_repair=True,
    )


FAMILIES: tuple[TaskFamily, ...] = (
    _PACK.fam("phys_mech_pendulum_period", "derive_proof", 2, _pendulum_period),
    _PACK.fam("phys_mech_escape_velocity", "derive_proof", 3, _escape_velocity),
    _PACK.fam("phys_mech_kepler_orbital_period", "derive_proof", 3, _kepler_orbital_period, eval_only=True),
    _PACK.fam("phys_mech_harmonic_ode", "derive_proof", 5, _harmonic_ode),
    _PACK.fam("phys_mech_vec3_torque", "fn_synthesis", 2, _vec3_torque),
    _PACK.fam("phys_mech_vec3_momentum_ke", "fn_synthesis", 1, _vec3_momentum_ke),
    _PACK.fam("phys_mech_spring_work_integrate", "fn_synthesis", 3, _spring_work_integrate),
    _PACK.fam("phys_mech_damped_ode_step", "fn_synthesis", 4, _damped_ode_step, eval_only=True),
    _PACK.fam("phys_mech_nonrel_particle_model", "physical_model", 2, _nonrel_particle_model),
    _PACK.fam("phys_mech_damped_oscillator_model", "physical_model", 3, _damped_oscillator_model),
    _PACK.fam("phys_mech_centripetal_orbit_model", "physical_model", 4, _centripetal_orbit_model, eval_only=True),
    _PACK.fam("phys_mech_repair_ke_factor", "bug_repair", 2, _repair_ke_factor),
    _PACK.fam("phys_mech_repair_regime_speed", "bug_repair", 3, _repair_regime_speed),
    _PACK.fam("phys_mech_repair_derive_pendulum", "bug_repair", 3, _repair_derive_pendulum),
)
