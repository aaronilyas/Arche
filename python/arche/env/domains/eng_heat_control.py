"""Engineering domain pack for Fourier/Newton heat transfer, lumped ODE cooling, and control stability.
Inputs: `random.Random`, `Split`, `instance_idx`; outputs: 9 `TaskFamily` builders emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "engineering", "heat_transfer_control"


def _thermal_res_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k_lo = split_uniform(rng, sp, (0.2, 5.0), (10.0, 80.0), decimals=2)
    a_lo = split_uniform(rng, sp, (0.5, 4.0), (5.0, 20.0), decimals=2)
    k1_s, k2_s, l1_s, l2_s, a_s = round(k_lo * 2.0, 2), round(k_lo * 4.0, 2), 0.1, 0.2, round(a_lo * 2.0, 2)
    spec = (
        f"spec WallResSpec {{\n"
        f"  derive series_r_th(l1: m, k1: W/(m*K), l2: m, k2: W/(m*K), a_th: m^2) -> K/W\n"
        f"    requires: l1 > 0 m, l2 > 0 m, k1 > {fmt(k_lo)} W/(m*K), k2 > {fmt(k_lo)} W/(m*K), a_th > {fmt(a_lo)} m^2\n"
        f"    ensures: result == (l1 * k2 + l2 * k1) / (k1 * k2 * a_th);\n"
        f"}}"
    )
    ref = (
        f"implements WallResSpec;\n"
        f"derive series_r_th(l1: m, k1: W/(m*K), l2: m, k2: W/(m*K), a_th: m^2) -> K/W\n"
        f"  requires: l1 > 0 m, l2 > 0 m, k1 > {fmt(k_lo)} W/(m*K), k2 > {fmt(k_lo)} W/(m*K), a_th > {fmt(a_lo)} m^2\n"
        f"  ensures: result == (l1 * k2 + l2 * k1) / (k1 * k2 * a_th)\n"
        f"{{\n"
        f"  step r1   = l1 / (k1 * a_th)                       by: definition;\n"
        f"  step r2   = l2 / (k2 * a_th)                       by: definition;\n"
        f"  step rtot = r1 + r2                                by: algebra;\n"
        f"  step      = (l1 * k2 + l2 * k1) / (k1 * k2 * a_th) by: algebra;\n"
        f"  conclude rtot\n"
        f"}}"
    )
    d1 = f"implements WallResSpec;\nderive series_r_th(l1: m, k1: W/(m*K), l2: m, k2: W/(m*K), a_th: m^2) -> K/W\n  requires: l1 > 0 m, l2 > 0 m, k1 > {fmt(k_lo)} W/(m*K), k2 > {fmt(k_lo)} W/(m*K), a_th > {fmt(a_lo)} m^2 {{\n  step rtot = (l1 + l2) / ((k1 + k2) * a_th) by: definition;\n  conclude rtot\n}}"
    d2 = f"implements WallResSpec;\nderive series_r_th(l1: m, k1: W/(m*K), l2: m, k2: W/(m*K), a_th: m^2) -> K/W\n  requires: l1 > 0 m, l2 > 0 m, k1 > {fmt(k_lo)} W/(m*K), k2 > {fmt(k_lo)} W/(m*K), a_th > {fmt(a_lo)} m^2 {{\n  step rtot = (l1 * k2 + l2 * k1) / (k1 * k2 * a_th) by: definition;\n  conclude rtot\n}}"
    return make_task(
        family_id="eng_heat_thermal_res_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Implement `WallResSpec` with a `derive` proof combining two series conduction walls (`k1, k2 > {fmt(k_lo)} W/(m*K)`, `a_th > {fmt(a_lo)} m^2`).",
        spec_source=spec, reference_source=ref, entry_fn="series_r_th",
        sample_inputs={"l1": qty(l1_s, "m"), "k1": qty(k1_s, "W/(m*K)"), "l2": qty(l2_s, "m"), "k2": qty(k2_s, "W/(m*K)"), "a_th": qty(a_s, "m^2")},
        expected_output=(l1_s * k2_s + l2_s * k1_s) / (k1_s * k2_s * a_s), dummy_candidates=(d1, d2),
        parameters={"k_lo": k_lo, "a_lo": a_lo},
    )


def _fin_eff_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    m_v = split_uniform(rng, sp, (5.0, 20.0), (25.0, 60.0), decimals=2)
    l_v = split_uniform(rng, sp, (0.02, 0.08), (0.1, 0.25), decimals=3)
    cases = [(m_v, l_v), (round(m_v * 1.5, 2), l_v), (m_v, round(l_v * 1.5, 3))]
    props = [f"  property: abs(fin_eff({fmt(mm)} m^-1, {fmt(ll)} m) - {fmt(math.tanh(mm * ll) / (mm * ll), 10)}) < 1e-4;" for mm, ll in cases]
    spec = "spec FinEffSpec {\n  fn fin_eff(m_fin: 1/m, l_fin: m) -> 1;\n" + "\n".join(props) + "\n}"
    ref = "implements FinEffSpec;\nfn fin_eff(m_fin: 1/m, l_fin: m) -> 1 { let ml = m_fin * l_fin; tanh(ml) / ml }"
    d1 = "implements FinEffSpec;\nfn fin_eff(m_fin: 1/m, l_fin: m) -> 1 { 1 / (1 + m_fin * l_fin) }"
    d2 = "implements FinEffSpec;\nfn fin_eff(m_fin: 1/m, l_fin: m) -> 1 { tanh(m_fin * l_fin) }"
    return make_task(
        family_id="eng_heat_fin_efficiency_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Synthesize `fn fin_eff` for `FinEffSpec` computing adiabatic-tip straight fin efficiency `tanh(m_fin * l_fin) / (m_fin * l_fin)` (anchored near `m_fin={fmt(m_v)} 1/m`, `l_fin={fmt(l_v)} m`).",
        spec_source=spec, reference_source=ref, entry_fn="fin_eff",
        sample_inputs={"m_fin": qty(m_v, "m^-1"), "l_fin": qty(l_v, "m")},
        expected_output=math.tanh(m_v * l_v) / (m_v * l_v), dummy_candidates=(d1, d2),
        parameters={"m_v": m_v, "l_v": l_v},
    )


def _lumped_ode_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    t0 = split_uniform(rng, sp, (350.0, 450.0), (480.0, 650.0), decimals=1)
    t_inf = split_uniform(rng, sp, (285.0, 305.0), (310.0, 330.0), decimals=1)
    rate = split_uniform(rng, sp, (0.05, 0.2), (0.25, 0.6), decimals=3)
    steps = split_int(rng, sp, (15, 25), (30, 45))
    dt = 0.2
    cases = [(t0, t_inf, rate, dt, steps), (round(t0 + 20.0, 1), t_inf, rate, dt, steps), (t0, t_inf, round(rate * 1.5, 3), dt, steps)]
    props = [f"  property: abs(cool_temp({fmt(a)} K, {fmt(b)} K, {fmt(k)} Hz, {fmt(d)} s, {n}) - {fmt(b + (a - b) * math.exp(-k * d * n), 10)} K) < 1e-2 K;" for a, b, k, d, n in cases]
    spec = "spec LumpedOdeSpec {\n  fn cool_temp(t0: K, t_inf: K, rate: Hz, dt: s, steps: int) -> K;\n" + "\n".join(props) + "\n}"
    ref = "implements LumpedOdeSpec;\nfn cool_temp(t0: K, t_inf: K, rate: Hz, dt: s, steps: int) -> K {\n  ode_step(|t: s, temp: K| -> K/s { -rate * (temp - t_inf) }, t0, 0 s, dt, steps)\n}"
    d1 = "implements LumpedOdeSpec;\nfn cool_temp(t0: K, t_inf: K, rate: Hz, dt: s, steps: int) -> K { t_inf }"
    d2 = "implements LumpedOdeSpec;\nfn cool_temp(t0: K, t_inf: K, rate: Hz, dt: s, steps: int) -> K { t0 - rate * (t0 - t_inf) * dt }"
    return make_task(
        family_id="eng_heat_lumped_cooling_ode_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=5,
        prompt=f"Synthesize `fn cool_temp` for `LumpedOdeSpec` using `ode_step` to integrate lumped Newton cooling from `{fmt(t0)} K` toward `{fmt(t_inf)} K` at rate `{fmt(rate)} Hz` over `{steps}` steps.",
        spec_source=spec, reference_source=ref, entry_fn="cool_temp",
        sample_inputs={"t0": qty(t0, "K"), "t_inf": qty(t_inf, "K"), "rate": qty(rate, "Hz"), "dt": qty(dt, "s"), "steps": steps},
        expected_output=t_inf + (t0 - t_inf) * math.exp(-rate * dt * steps), dummy_candidates=(d1, d2),
        parameters={"t0": t0, "t_inf": t_inf, "rate": rate, "steps": steps},
    )


def _cl_gain_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    kp = split_uniform(rng, sp, (1.0, 5.0), (6.0, 18.0), decimals=2)
    tau = split_uniform(rng, sp, (0.1, 0.8), (1.0, 4.0), decimals=3)
    w_v = split_uniform(rng, sp, (0.5, 4.0), (5.0, 15.0), decimals=2)
    cases = [(kp, tau, w_v), (round(kp * 2.0, 2), tau, w_v), (kp, tau, round(w_v * 2.0, 2))]
    props = []
    for k, ta, w in cases:
        # First-order plant G(jw) = kp / (1 + j*w*tau); unity negative feedback T(jw) = G / (1 + G)
        g_c = complex(k, 0.0) / complex(1.0, w * ta)
        t_c = g_c / (1.0 + g_c)
        props.append(f"  property: abs(re(cl_resp({fmt(k)}, {fmt(ta)} s, {fmt(w)} rad/s)) - ({fmt(t_c.real, 10)})) < 1e-4 && abs(im(cl_resp({fmt(k)}, {fmt(ta)} s, {fmt(w)} rad/s)) - ({fmt(t_c.imag, 10)})) < 1e-4;")
    spec = "spec ClRespSpec {\n  fn cl_resp(kp: 1, tau: s, omega: rad/s) -> complex<1>;\n" + "\n".join(props) + "\n}"
    ref = "implements ClRespSpec;\nfn cl_resp(kp: 1, tau: s, omega: rad/s) -> complex<1> {\n  let g_jw = complex(kp, 0) / complex(1, omega * tau);\n  g_jw / (complex(1, 0) + g_jw)\n}"
    d1 = "implements ClRespSpec;\nfn cl_resp(kp: 1, tau: s, omega: rad/s) -> complex<1> {\n  complex(kp, 0) / complex(1, omega * tau)\n}"
    d2 = "implements ClRespSpec;\nfn cl_resp(kp: 1, tau: s, omega: rad/s) -> complex<1> {\n  let g_jw = complex(kp, 0) / complex(1, omega * tau);\n  g_jw / (complex(1, 0) - g_jw)\n}"
    g0 = complex(kp, 0.0) / complex(1.0, w_v * tau)
    return make_task(
        family_id="eng_heat_closed_loop_gain_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Synthesize `fn cl_resp` for `ClRespSpec` returning `complex<1>` unity-negative-feedback frequency response of a first-order plant (`kp={fmt(kp)}`, `tau={fmt(tau)} s`, `omega={fmt(w_v)} rad/s`).",
        spec_source=spec, reference_source=ref, entry_fn="cl_resp",
        sample_inputs={"kp": kp, "tau": qty(tau, "s"), "omega": qty(w_v, "rad/s")},
        expected_output=g0 / (1.0 + g0), dummy_candidates=(d1, d2),
        parameters={"kp": kp, "tau": tau, "w_v": w_v},
    )


def _fourier_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k_th = split_uniform(rng, sp, (1.0, 40.0), (50.0, 200.0), decimals=2)
    t_cold = split_uniform(rng, sp, (280.0, 310.0), (315.0, 350.0), decimals=1)
    dt_k = split_uniform(rng, sp, (15.0, 60.0), (70.0, 180.0), decimals=1)
    t_hot = round(t_cold + dt_k, 1)
    l_w, a_w = 0.05, 2.0
    spec = (
        f"trait Conserves {{ q_flux: W/m^2; }}\nspec FourierWallSpec {{\n"
        f"  field PlaneWall {{\n"
        f"    k_th: W/(m*K); a_th: m^2; l_wall: m; t_hot: K; t_cold: K; q_dot: W;\n"
        f"    regime: k_th > 0 W/(m*K); regime: a_th > 0 m^2; regime: l_wall > 0 m; regime: t_hot > t_cold; assume: t_cold > 0 K;\n"
        f"  }}\n"
        f"  system Slab : PlaneWall {{ params: k_th = {fmt(k_th)} W/(m*K), a_th = {fmt(a_w)} m^2, l_wall = {fmt(l_w)} m, t_hot = {fmt(t_hot)} K, t_cold = {fmt(t_cold)} K; }}\n"
        f"  diagram WallFlux;\n  conservation: q_flux;\n  invariant: q_dot * l_wall == k_th * a_th * (t_hot - t_cold);\n  invariant: q_dot > 0 W;\n}}"
    )
    fld = "field PlaneWall {\n  k_th: W/(m*K); a_th: m^2; l_wall: m; t_hot: K; t_cold: K; q_dot: W;\n  regime: k_th > 0 W/(m*K); regime: a_th > 0 m^2; regime: l_wall > 0 m; regime: t_hot > t_cold; assume: t_cold > 0 K;\n}"
    diag = "diagram WallFlux {\n  node hot (out q: HeatFlux); node wall : Conserves (in q_in: HeatFlux, out q_out: HeatFlux); node cold (in q: HeatFlux);\n  wire hot.q -> wall.q_in; wire wall.q_out -> cold.q;\n}"
    ref = f"implements FourierWallSpec;\n{fld}\nsystem Slab : PlaneWall {{\n  params: k_th = {fmt(k_th)} W/(m*K), a_th = {fmt(a_w)} m^2, l_wall = {fmt(l_w)} m, t_hot = {fmt(t_hot)} K, t_cold = {fmt(t_cold)} K, q_dot = k_th * a_th * (t_hot - t_cold) / l_wall;\n  eq: q_dot = k_th * a_th * (t_hot - t_cold) / l_wall;\n}}\n{diag}"
    d1 = f"implements FourierWallSpec;\n{fld}\nsystem Slab : PlaneWall {{\n  params: k_th = {fmt(k_th)} W/(m*K), a_th = {fmt(a_w)} m^2, l_wall = {fmt(l_w)} m, t_hot = {fmt(t_hot)} K, t_cold = {fmt(t_cold)} K, q_dot = k_th * a_th * (t_cold - t_hot) / l_wall;\n  eq: q_dot = k_th * a_th * (t_cold - t_hot) / l_wall;\n}}\n{diag}"
    d2 = f"implements FourierWallSpec;\n{fld}\nsystem Slab : PlaneWall {{\n  params: k_th = {fmt(k_th)} W/(m*K), a_th = {fmt(a_w)} m^2, l_wall = {fmt(l_w)} m, t_hot = {fmt(t_hot)} K, t_cold = {fmt(t_cold)} K, q_dot = k_th * a_th * (t_hot - t_cold) / l_wall;\n  eq: q_dot = k_th * a_th * (t_hot - t_cold) / l_wall;\n}}\ndiagram WallFlux {{ node hot (out q: HeatFlux); node cold (in q: HeatFlux); wire hot.q -> cold.q; }}"
    return make_task(
        family_id="eng_heat_fourier_wall_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Model steady 1D Fourier plane-wall conduction (`FourierWallSpec`) with a `: Conserves` `HeatFlux` `diagram` for `k_th={fmt(k_th)} W/(m*K)`, `t_hot={fmt(t_hot)} K`, `t_cold={fmt(t_cold)} K`.",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"k_th": k_th, "t_hot": t_hot, "t_cold": t_cold},
    )


def _newton_conv_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    h_c = split_uniform(rng, sp, (5.0, 25.0), (30.0, 80.0), decimals=2)
    t_s = split_uniform(rng, sp, (330.0, 400.0), (420.0, 550.0), decimals=1)
    t_inf, a_s, l_c, k_s = 300.0, 0.5, 0.01, 150.0
    spec = (
        f"spec NewtonConvSpec {{\n"
        f"  field LumpedPlate {{\n"
        f"    h_conv: W/(m^2*K); a_surf: m^2; l_char: m; k_th: W/(m*K); t_surf: K; t_inf: K; q_conv: W; bi: 1;\n"
        f"    regime: h_conv > 0 W/(m^2*K); regime: a_surf > 0 m^2; regime: t_surf > t_inf; assume: bi < 0.1;\n"
        f"  }}\n"
        f"  system Plate : LumpedPlate {{ params: h_conv = {fmt(h_c)} W/(m^2*K), a_surf = {fmt(a_s)} m^2, l_char = {fmt(l_c)} m, k_th = {fmt(k_s)} W/(m*K), t_surf = {fmt(t_s)} K, t_inf = {fmt(t_inf)} K; }}\n"
        f"  invariant: q_conv == h_conv * a_surf * (t_surf - t_inf);\n  invariant: bi * k_th == h_conv * l_char;\n}}"
    )
    fld = "field LumpedPlate {\n  h_conv: W/(m^2*K); a_surf: m^2; l_char: m; k_th: W/(m*K); t_surf: K; t_inf: K; q_conv: W; bi: 1;\n  regime: h_conv > 0 W/(m^2*K); regime: a_surf > 0 m^2; regime: t_surf > t_inf; assume: bi < 0.1;\n}"
    ref = f"implements NewtonConvSpec;\n{fld}\nsystem Plate : LumpedPlate {{\n  params: h_conv = {fmt(h_c)} W/(m^2*K), a_surf = {fmt(a_s)} m^2, l_char = {fmt(l_c)} m, k_th = {fmt(k_s)} W/(m*K), t_surf = {fmt(t_s)} K, t_inf = {fmt(t_inf)} K, q_conv = h_conv * a_surf * (t_surf - t_inf), bi = h_conv * l_char / k_th;\n  eq: q_conv = h_conv * a_surf * (t_surf - t_inf); eq: bi = h_conv * l_char / k_th;\n}}"
    d1 = f"implements NewtonConvSpec;\n{fld}\nsystem Plate : LumpedPlate {{\n  params: h_conv = {fmt(h_c)} W/(m^2*K), a_surf = {fmt(a_s)} m^2, l_char = {fmt(l_c)} m, k_th = {fmt(k_s)} W/(m*K), t_surf = {fmt(t_s)} K, t_inf = {fmt(t_inf)} K, q_conv = h_conv * a_surf * (t_surf + t_inf), bi = h_conv * l_char / k_th;\n  eq: q_conv = h_conv * a_surf * (t_surf + t_inf);\n}}"
    d2 = f"implements NewtonConvSpec;\n{fld}\nsystem Plate : LumpedPlate {{\n  params: h_conv = {fmt(h_c)} W/(m^2*K), a_surf = {fmt(a_s)} m^2, l_char = {fmt(l_c)} m, k_th = {fmt(k_s)} W/(m*K), t_surf = {fmt(t_s)} K, t_inf = {fmt(t_inf)} K, q_conv = h_conv * a_surf * (t_surf - t_inf), bi = k_th / (h_conv * l_char);\n  eq: bi = k_th / (h_conv * l_char);\n}}"
    return make_task(
        family_id="eng_heat_newton_convection_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Model lumped-capacitance Newton convection (`NewtonConvSpec`) for `h_conv={fmt(h_c)} W/(m^2*K)` and `t_surf={fmt(t_s)} K`, enforcing `assume: bi < 0.1`.",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"h_c": h_c, "t_s": t_s},
    )


def _damping_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    m_v = split_uniform(rng, sp, (1.0, 5.0), (6.0, 20.0), decimals=2)
    k_v = split_uniform(rng, sp, (40.0, 160.0), (200.0, 800.0), decimals=1)
    zeta_t = split_uniform(rng, sp, (0.15, 0.45), (0.55, 0.85), decimals=3)
    c_v = round(2.0 * zeta_t * math.sqrt(k_v * m_v), 4)
    spec = (
        f"spec DampedPlantSpec {{\n"
        f"  field SecondOrderPlant {{\n"
        f"    m_val: kg; k_spr: N/m; c_damp: N*s/m; omega_n: rad/s; zeta: 1;\n"
        f"    regime: m_val > 0 kg; regime: k_spr > 0 N/m; regime: c_damp > 0 N*s/m; assume: zeta < 1;\n"
        f"  }}\n"
        f"  system Servo : SecondOrderPlant {{ params: m_val = {fmt(m_v)} kg, k_spr = {fmt(k_v)} N/m, c_damp = {fmt(c_v)} N*s/m; }}\n"
        f"  invariant: omega_n^2 * m_val == k_spr;\n  invariant: 2 * zeta * omega_n * m_val == c_damp;\n  invariant: zeta > 0;\n}}"
    )
    fld = "field SecondOrderPlant {\n  m_val: kg; k_spr: N/m; c_damp: N*s/m; omega_n: rad/s; zeta: 1;\n  regime: m_val > 0 kg; regime: k_spr > 0 N/m; regime: c_damp > 0 N*s/m; assume: zeta < 1;\n}"
    ref = f"implements DampedPlantSpec;\n{fld}\nsystem Servo : SecondOrderPlant {{\n  params: m_val = {fmt(m_v)} kg, k_spr = {fmt(k_v)} N/m, c_damp = {fmt(c_v)} N*s/m, omega_n = sqrt(k_spr / m_val), zeta = c_damp / (2 * sqrt(k_spr * m_val));\n  eq: omega_n = sqrt(k_spr / m_val); eq: zeta = c_damp / (2 * sqrt(k_spr * m_val));\n}}"
    d1 = f"implements DampedPlantSpec;\n{fld}\nsystem Servo : SecondOrderPlant {{\n  params: m_val = {fmt(m_v)} kg, k_spr = {fmt(k_v)} N/m, c_damp = {fmt(c_v)} N*s/m, omega_n = sqrt(k_spr / m_val), zeta = c_damp / sqrt(k_spr * m_val);\n  eq: zeta = c_damp / sqrt(k_spr * m_val);\n}}"
    d2 = f"implements DampedPlantSpec;\n{fld}\nsystem Servo : SecondOrderPlant {{\n  params: m_val = {fmt(m_v)} kg, k_spr = {fmt(k_v)} N/m, c_damp = {fmt(c_v)} N*s/m, omega_n = k_spr / m_val * 1 s, zeta = 0.5;\n  eq: zeta = 0.5;\n}}"
    return make_task(
        family_id="eng_ctrl_damping_stability_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=4,
        prompt=f"Author `SecondOrderPlant` and `Servo` for `DampedPlantSpec` (`m_val={fmt(m_v)} kg`, `k_spr={fmt(k_v)} N/m`, `c_damp={fmt(c_v)} N*s/m`) verifying natural frequency and underdamped stability (`zeta < 1`).",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"m_v": m_v, "k_v": k_v, "c_v": c_v},
    )


def _cond_sign_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k_lo = split_uniform(rng, sp, (1.0, 20.0), (30.0, 150.0), decimals=2)
    k_s, a_s, l_s, th, tc = round(k_lo * 2.0, 2), 1.5, 0.1, 380.0, 300.0
    spec = (
        f"spec FourierSignSpec {{\n"
        f"  fn heat_rate(k_th: W/(m*K), a_th: m^2, t_hot: K, t_cold: K, l_wall: m) -> W\n"
        f"    requires: k_th > {fmt(k_lo)} W/(m*K), a_th > 0 m^2, l_wall > 0 m, t_hot > t_cold\n"
        f"    ensures: result * l_wall == k_th * a_th * (t_hot - t_cold);\n"
        f"}}"
    )
    starter = "implements FourierSignSpec;\nfn heat_rate(k_th: W/(m*K), a_th: m^2, t_hot: K, t_cold: K, l_wall: m) -> W {\n  k_th * a_th * (t_cold - t_hot) / l_wall\n}"
    ref = "implements FourierSignSpec;\nfn heat_rate(k_th: W/(m*K), a_th: m^2, t_hot: K, t_cold: K, l_wall: m) -> W {\n  k_th * a_th * (t_hot - t_cold) / l_wall\n}"
    d1 = "implements FourierSignSpec;\nfn heat_rate(k_th: W/(m*K), a_th: m^2, t_hot: K, t_cold: K, l_wall: m) -> W {\n  k_th * a_th * (t_hot + t_cold) / l_wall\n}"
    return make_task(
        family_id="eng_heat_conduction_sign_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Repair the reversed conduction sign in `heat_rate` so it satisfies `FourierSignSpec` (`k_th > {fmt(k_lo)} W/(m*K)`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="heat_rate",
        sample_inputs={"k_th": qty(k_s, "W/(m*K)"), "a_th": qty(a_s, "m^2"), "t_hot": qty(th, "K"), "t_cold": qty(tc, "K"), "l_wall": qty(l_s, "m")},
        expected_output=k_s * a_s * (th - tc) / l_s, dummy_candidates=(d1,),
        parameters={"k_lo": k_lo},
    )


def _fb_sign_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    g_lo = split_uniform(rng, sp, (1.0, 5.0), (8.0, 25.0), decimals=2)
    g_s, h_s = round(g_lo * 2.0, 2), 0.5
    spec = (
        f"spec NegFbSpec {{\n"
        f"  fn closed_gain(g_fwd: 1, h_fb: 1) -> 1\n"
        f"    requires: g_fwd > {fmt(g_lo)}, h_fb > 0\n"
        f"    ensures: result * (1 + g_fwd * h_fb) == g_fwd;\n"
        f"}}"
    )
    starter = "implements NegFbSpec;\nfn closed_gain(g_fwd: 1, h_fb: 1) -> 1 { g_fwd / (1 - g_fwd * h_fb) }"
    ref = "implements NegFbSpec;\nfn closed_gain(g_fwd: 1, h_fb: 1) -> 1 { g_fwd / (1 + g_fwd * h_fb) }"
    d1 = "implements NegFbSpec;\nfn closed_gain(g_fwd: 1, h_fb: 1) -> 1 { g_fwd / (1 + h_fb) }"
    return make_task(
        family_id="eng_ctrl_feedback_sign_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Repair the positive-feedback sign error in `closed_gain` so it computes negative-feedback gain for `NegFbSpec` (`g_fwd > {fmt(g_lo)}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="closed_gain",
        sample_inputs={"g_fwd": g_s, "h_fb": h_s}, expected_output=g_s / (1.0 + g_s * h_s),
        dummy_candidates=(d1,), parameters={"g_lo": g_lo},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("eng_heat_thermal_res_derive", DOM, SUB, "derive_proof", 2, _thermal_res_derive),
    make_family("eng_heat_fin_efficiency_fn", DOM, SUB, "fn_synthesis", 3, _fin_eff_fn),
    make_family("eng_heat_lumped_cooling_ode_fn", DOM, SUB, "fn_synthesis", 5, _lumped_ode_fn),
    make_family("eng_heat_closed_loop_gain_fn", DOM, SUB, "fn_synthesis", 3, _cl_gain_fn, eval_only=True),
    make_family("eng_heat_fourier_wall_model", DOM, SUB, "physical_model", 2, _fourier_model),
    make_family("eng_heat_newton_convection_model", DOM, SUB, "physical_model", 3, _newton_conv_model),
    make_family("eng_ctrl_damping_stability_model", DOM, SUB, "physical_model", 4, _damping_model, eval_only=True),
    make_family("eng_heat_conduction_sign_bug", DOM, SUB, "bug_repair", 2, _cond_sign_bug),
    make_family("eng_ctrl_feedback_sign_bug", DOM, SUB, "bug_repair", 3, _fb_sign_bug),
)
