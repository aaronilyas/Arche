"""Computer science domain pack for numerical solvers, ODE/CFL stability, and Shannon information theory.
Inputs: `random.Random`, `Split`, `instance_idx`; outputs: 14 `TaskFamily` builders emitting `SpecTask`s."""

from __future__ import annotations

import math
import random
from typing import Any

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import Archetype, SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "computer_science", "numerical_information_theory"


def _t(
    fid: str, arch: Archetype, sp: Split, idx: int, diff: int, prompt: str,
    spec: str, ref: str, dummies: tuple[str, ...], params: dict[str, Any],
    *, starter: str | None = None, fn: str | None = None, inp: dict[str, Any] | None = None, exp: Any = None,
) -> SpecTask:
    return make_task(
        family_id=fid, domain=DOM, subdomain=SUB, archetype=arch, split=sp, instance_idx=idx, difficulty=diff,
        prompt=prompt, spec_source=spec, starter_source=starter, reference_source=ref,
        entry_fn=fn, sample_inputs=inp, expected_output=exp, dummy_candidates=dummies, parameters=params,
    )


def _little_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    lam_lo = split_uniform(rng, sp, (2.0, 15.0), (20.0, 80.0), decimals=1)
    lam_s, slack_s = round(lam_lo * 2.0, 1), round(lam_lo * 1.5, 1)
    spec = f"spec LittleQSpec {{\n  derive mean_q(lam: Hz, slack: Hz) -> 1\n    requires: lam > {fmt(lam_lo)} Hz, slack > 0 Hz\n    ensures: result == lam^2 / ((lam + slack) * slack);\n}}"
    ref = (
        f"implements LittleQSpec;\nderive mean_q(lam: Hz, slack: Hz) -> 1\n  requires: lam > {fmt(lam_lo)} Hz, slack > 0 Hz\n  ensures: result == lam^2 / ((lam + slack) * slack)\n{{\n"
        f"  step mu_srv = lam + slack                     by: definition;\n"
        f"  step rho_u  = lam / mu_srv                    by: definition;\n"
        f"  step l_q    = lam * (rho_u / slack)           by: definition;\n"
        f"  step        = lam^2 / ((lam + slack) * slack) by: algebra;\n  conclude l_q\n}}"
    )
    d1 = f"implements LittleQSpec;\nderive mean_q(lam: Hz, slack: Hz) -> 1\n  requires: lam > {fmt(lam_lo)} Hz, slack > 0 Hz {{ step l_q = lam / slack by: definition; conclude l_q }}"
    d2 = f"implements LittleQSpec;\nderive mean_q(lam: Hz, slack: Hz) -> 1\n  requires: lam > {fmt(lam_lo)} Hz, slack > 0 Hz {{ step l_q = lam^2 / ((lam + slack) * slack) by: definition; conclude l_q }}"
    return _t(
        "cs_num_littles_law_derive", "derive_proof", sp, idx, 2,
        f"Implement `LittleQSpec` with a `derive` proof of M/M/1 mean queue length `mean_q` from Little's Law for arrival rate `lam > {fmt(lam_lo)} Hz` and capacity slack `slack > 0 Hz`.",
        spec, ref, (d1, d2), {"lam_lo": lam_lo}, fn="mean_q",
        inp={"lam": qty(lam_s, "Hz"), "slack": qty(slack_s, "Hz")}, exp=lam_s**2 / ((lam_s + slack_s) * slack_s),
    )


def _ent_bound_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    p_lo = split_uniform(rng, sp, (0.05, 0.25), (0.3, 0.45), decimals=3)
    p_s = round(p_lo + 0.1, 3)
    spec = f"spec EntBoundSpec {{\n  derive ent_env(p: 1) -> 1\n    requires: p > {fmt(p_lo)}, p < 1\n    ensures: result == 1 - (2 * p - 1)^2;\n}}"
    ref = f"implements EntBoundSpec;\nderive ent_env(p: 1) -> 1\n  requires: p > {fmt(p_lo)}, p < 1\n  ensures: result == 1 - (2 * p - 1)^2\n{{\n  step q_env = 4 * p * (1 - p) by: definition;\n  step = 1 - (2 * p - 1)^2 by: algebra;\n  conclude q_env\n}}"
    d1 = f"implements EntBoundSpec;\nderive ent_env(p: 1) -> 1\n  requires: p > {fmt(p_lo)}, p < 1 {{ step q_env = 2 * p * (1 - p) by: definition; conclude q_env }}"
    d2 = f"implements EntBoundSpec;\nderive ent_env(p: 1) -> 1\n  requires: p > {fmt(p_lo)}, p < 1 {{ step q_env = 1 - (2 * p - 1)^2 by: definition; conclude q_env }}"
    return _t(
        "cs_info_entropy_bound_derive", "derive_proof", sp, idx, 3,
        f"Implement `EntBoundSpec` with a `derive` proof showing the binary Shannon entropy envelope `4*p*(1-p)` equals `1 - (2*p - 1)^2` for `p > {fmt(p_lo)}`.",
        spec, ref, (d1, d2), {"p_lo": p_lo}, fn="ent_env", inp={"p": p_s}, exp=4.0 * p_s * (1.0 - p_s),
    )


def _newton_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a_lo = split_uniform(rng, sp, (1.0, 10.0), (15.0, 100.0), decimals=2)
    a_s, x_s = round(a_lo * 2.0, 2), round(math.sqrt(a_lo * 2.0) + 1.0, 2)
    spec = f"spec NewtonSqrtSpec {{\n  derive newton_step(x_cur: 1, a_val: 1) -> 1\n    requires: x_cur > 0, a_val > {fmt(a_lo)}\n    ensures: result == 0.5 * (x_cur + a_val / x_cur);\n}}"
    ref = f"implements NewtonSqrtSpec;\nderive newton_step(x_cur: 1, a_val: 1) -> 1\n  requires: x_cur > 0, a_val > {fmt(a_lo)}\n  ensures: result == 0.5 * (x_cur + a_val / x_cur)\n{{\n  step nxt = x_cur - (x_cur^2 - a_val) / (2 * x_cur) by: definition;\n  step = 0.5 * (x_cur + a_val / x_cur) by: algebra;\n  conclude nxt\n}}"
    d1 = f"implements NewtonSqrtSpec;\nderive newton_step(x_cur: 1, a_val: 1) -> 1\n  requires: x_cur > 0, a_val > {fmt(a_lo)} {{ step nxt = x_cur + (x_cur^2 - a_val) / (2 * x_cur) by: definition; conclude nxt }}"
    d2 = f"implements NewtonSqrtSpec;\nderive newton_step(x_cur: 1, a_val: 1) -> 1\n  requires: x_cur > 0, a_val > {fmt(a_lo)} {{ step nxt = 0.5 * (x_cur + a_val / x_cur) by: definition; conclude nxt }}"
    return _t(
        "cs_num_newton_step_derive", "derive_proof", sp, idx, 4,
        f"Implement `NewtonSqrtSpec` with a `derive` proof simplifying one Newton-Raphson step for `sqrt(a_val)` (`a_val > {fmt(a_lo)}`) to Heron's update.",
        spec, ref, (d1, d2), {"a_lo": a_lo}, fn="newton_step", inp={"x_cur": x_s, "a_val": a_s}, exp=0.5 * (x_s + a_s / x_s),
    )


def _root_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    r1 = split_uniform(rng, sp, (1.1, 3.0), (3.5, 6.5), decimals=2)
    a_c = split_uniform(rng, sp, (1.0, 4.0), (5.0, 12.0), decimals=2)
    cases = [(a_c, r1**3 + a_c * r1, r1), (a_c, (r1 + 0.5)**3 + a_c * (r1 + 0.5), r1 + 0.5), (round(a_c * 2, 2), r1**3 + round(a_c * 2, 2) * r1, r1)]
    props = "\n".join(f"  property: abs(cubic_root({fmt(a, 10)}, {fmt(b, 10)}) - {fmt(rt, 10)}) < 1e-5;" for a, b, rt in cases)
    spec = f"spec CubicRootSpec {{\n  fn cubic_root(a_c: 1, b_c: 1) -> 1;\n{props}\n}}"
    ref = "implements CubicRootSpec;\nfn cubic_root(a_c: 1, b_c: 1) -> 1 { solve_root(|x: 1| x^3 + a_c * x - b_c, 0, 20, 1e-10) }"
    return _t(
        "cs_num_root_solve_fn", "fn_synthesis", sp, idx, 3,
        f"Synthesize `fn cubic_root` using `solve_root` for `x^3 + a_c * x - b_c = 0` (`CubicRootSpec`, anchored near `a_c={fmt(a_c)}`, root `{fmt(r1)}`).",
        spec, ref,
        ("implements CubicRootSpec;\nfn cubic_root(a_c: 1, b_c: 1) -> 1 { b_c / (1 + a_c) }",
         "implements CubicRootSpec;\nfn cubic_root(a_c: 1, b_c: 1) -> 1 { sqrt(b_c) }"),
        {"a_c": a_c, "r1": r1}, fn="cubic_root", inp={"a_c": a_c, "b_c": cases[0][1]}, exp=r1,
    )


def _quad_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a_c = split_uniform(rng, sp, (1.0, 5.0), (6.0, 15.0), decimals=2)
    b_c = split_uniform(rng, sp, (0.5, 4.0), (5.0, 12.0), decimals=2)
    xh = split_uniform(rng, sp, (1.0, 3.0), (4.0, 7.0), decimals=2)
    cases = [(a_c, b_c, xh), (round(a_c * 2, 2), b_c, xh), (a_c, round(b_c * 2, 2), round(xh + 1, 2))]
    props = "\n".join(f"  property: abs(poly_int({fmt(a, 10)}, {fmt(b, 10)}, {fmt(u, 10)}) - {fmt(a * u**3 / 3.0 + b * u, 10)}) < 1e-4;" for a, b, u in cases)
    spec = f"spec QuadIntSpec {{\n  fn poly_int(a_c: 1, b_c: 1, x_hi: 1) -> 1;\n{props}\n}}"
    ref = "implements QuadIntSpec;\nfn poly_int(a_c: 1, b_c: 1, x_hi: 1) -> 1 { integrate(|x: 1| -> 1 { a_c * x^2 + b_c }, 0, x_hi, 8) }"
    return _t(
        "cs_num_quadrature_integrate_fn", "fn_synthesis", sp, idx, 3,
        f"Synthesize `fn poly_int` using `integrate` for `a_c*x^2 + b_c` on `[0, x_hi]` (`QuadIntSpec`, anchored near `a_c={fmt(a_c)}`, `b_c={fmt(b_c)}`, `x_hi={fmt(xh)}`).",
        spec, ref,
        ("implements QuadIntSpec;\nfn poly_int(a_c: 1, b_c: 1, x_hi: 1) -> 1 { (a_c * x_hi^2 + b_c) * x_hi }",
         "implements QuadIntSpec;\nfn poly_int(a_c: 1, b_c: 1, x_hi: 1) -> 1 { 0 }"),
        {"a_c": a_c, "b_c": b_c, "xh": xh}, fn="poly_int", inp={"a_c": a_c, "b_c": b_c, "x_hi": xh}, exp=a_c * xh**3 / 3.0 + b_c * xh,
    )


def _shannon_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    bw = split_uniform(rng, sp, (1000.0, 10000.0), (20000.0, 100000.0), decimals=1)
    snr = split_uniform(rng, sp, (3.0, 15.0), (20.0, 63.0), decimals=2)
    cases = [(bw, snr), (round(bw * 2, 1), snr), (bw, round(snr * 2, 2))]
    props = "\n".join(f"  property: abs(channel_cap({fmt(b, 10)} Hz, {fmt(s, 10)}) - {fmt(b * math.log2(1.0 + s), 10)} bit/s) < 1e-2 bit/s;" for b, s in cases)
    spec = f"spec ShannonCapSpec {{\n  fn channel_cap(bw: Hz, snr: 1) -> bit/s;\n{props}\n}}"
    ref = "implements ShannonCapSpec;\nfn channel_cap(bw: Hz, snr: 1) -> bit/s { bw * log2(1 + snr) * 1 bit }"
    return _t(
        "cs_info_shannon_hartley_fn", "fn_synthesis", sp, idx, 3,
        f"Synthesize `fn channel_cap` in `bit/s` implementing Shannon-Hartley AWGN capacity for `ShannonCapSpec` (tested near `bw={fmt(bw, 10)} Hz`, `snr={fmt(snr)}`).",
        spec, ref,
        ("implements ShannonCapSpec;\nfn channel_cap(bw: Hz, snr: 1) -> bit/s { bw * ln(1 + snr) * 1 bit }",
         "implements ShannonCapSpec;\nfn channel_cap(bw: Hz, snr: 1) -> bit/s { bw * log2(snr) * 1 bit }"),
        {"bw": bw, "snr": snr}, fn="channel_cap", inp={"bw": qty(bw, "Hz"), "snr": snr}, exp=bw * math.log2(1.0 + snr),
    )


def _chan_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    bw = split_uniform(rng, sp, (1000.0, 5000.0), (8000.0, 30000.0), decimals=1)
    p_sig = split_uniform(rng, sp, (0.05, 0.5), (0.8, 4.0), decimals=3)
    fld = "field AwgnChannel { bw: Hz; p_sig: W; n_psd: W/Hz; snr: 1; cap: bit/s; regime: bw > 0 Hz; regime: p_sig > 0 W; regime: n_psd > 0 W/Hz; assume: snr > 0; }"
    base = f"bw = {fmt(bw, 10)} Hz, p_sig = {fmt(p_sig)} W, n_psd = 1e-6 W/Hz"
    spec = f"spec AwgnModelSpec {{\n  {fld}\n  system Link : AwgnChannel {{ params: {base}; }}\n  invariant: snr * n_psd * bw == p_sig;\n  invariant: cap == bw * log2(1 + snr) * 1 bit;\n}}"
    ref = f"implements AwgnModelSpec;\n{fld}\nsystem Link : AwgnChannel {{ params: {base}, snr = p_sig / (n_psd * bw), cap = bw * log2(1 + snr) * 1 bit; eq: snr = p_sig / (n_psd * bw); eq: cap = bw * log2(1 + snr) * 1 bit; }}"
    d1 = f"implements AwgnModelSpec;\n{fld}\nsystem Link : AwgnChannel {{ params: {base}, snr = p_sig / (n_psd * bw), cap = bw * ln(1 + snr) * 1 bit; eq: cap = bw * ln(1 + snr) * 1 bit; }}"
    d2 = f"implements AwgnModelSpec;\n{fld}\nsystem Link : AwgnChannel {{ params: {base}, snr = 1, cap = bw * 1 bit; eq: cap = bw * 1 bit; }}"
    return _t(
        "cs_info_channel_capacity_model", "physical_model", sp, idx, 3,
        f"Model `AwgnChannel` and `Link` for `AwgnModelSpec` (`bw={fmt(bw, 10)} Hz`, `p_sig={fmt(p_sig)} W`), verifying SNR and Shannon-Hartley capacity in `bit/s`.",
        spec, ref, (d1, d2), {"bw": bw, "p_sig": p_sig},
    )


def _cfl_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    u_v = split_uniform(rng, sp, (1.0, 10.0), (15.0, 40.0), decimals=2)
    dx = split_uniform(rng, sp, (0.2, 0.8), (1.0, 3.0), decimals=3)
    cfl_t = split_uniform(rng, sp, (0.2, 0.55), (0.65, 0.9), decimals=3)
    dt = round(cfl_t * dx / u_v, 5)
    fld = "field AdvectionGrid { u_adv: m/s; dt_s: s; dx_m: m; cfl: 1; regime: u_adv > 0 m/s; regime: dt_s > 0 s; regime: dx_m > 0 m; assume: cfl <= 1; }"
    base = f"u_adv = {fmt(u_v)} m/s, dt_s = {fmt(dt)} s, dx_m = {fmt(dx)} m"
    spec = f"spec CflStabSpec {{\n  {fld}\n  system Upwind : AdvectionGrid {{ params: {base}; }}\n  invariant: cfl * dx_m == u_adv * dt_s;\n  invariant: cfl > 0;\n}}"
    ref = f"implements CflStabSpec;\n{fld}\nsystem Upwind : AdvectionGrid {{ params: {base}, cfl = u_adv * dt_s / dx_m; eq: cfl = u_adv * dt_s / dx_m; }}"
    d1 = f"implements CflStabSpec;\n{fld}\nsystem Upwind : AdvectionGrid {{ params: {base}, cfl = dx_m / (u_adv * dt_s); eq: cfl = dx_m / (u_adv * dt_s); }}"
    d2 = f"implements CflStabSpec;\n{fld}\nsystem Upwind : AdvectionGrid {{ params: {base}, cfl = 2 * u_adv * dt_s / dx_m; eq: cfl = 2 * u_adv * dt_s / dx_m; }}"
    return _t(
        "cs_num_cfl_stability_model", "physical_model", sp, idx, 3,
        f"Model explicit advection CFL stability (`CflStabSpec`) with `u_adv={fmt(u_v)} m/s`, `dx_m={fmt(dx)} m`, `dt_s={fmt(dt)} s`, enforcing `assume: cfl <= 1`.",
        spec, ref, (d1, d2), {"u_v": u_v, "dx": dx, "dt": dt},
    )


def _euler_stab_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    lam_r = split_uniform(rng, sp, (2.0, 12.0), (15.0, 50.0), decimals=2)
    lh = split_uniform(rng, sp, (0.2, 0.9), (1.1, 1.8), decimals=3)
    h_dt = round(lh / lam_r, 5)
    fld = "field ExplicitEuler { lam_r: Hz; h_dt: s; amp: 1; regime: lam_r > 0 Hz; regime: h_dt > 0 s; assume: lam_r * h_dt < 2; }"
    base = f"lam_r = {fmt(lam_r)} Hz, h_dt = {fmt(h_dt)} s"
    spec = f"spec EulerStabSpec {{\n  {fld}\n  system DecayStep : ExplicitEuler {{ params: {base}; }}\n  invariant: amp == abs(1 - lam_r * h_dt);\n  invariant: amp < 1;\n}}"
    ref = f"implements EulerStabSpec;\n{fld}\nsystem DecayStep : ExplicitEuler {{ params: {base}, amp = abs(1 - lam_r * h_dt); eq: amp = abs(1 - lam_r * h_dt); }}"
    d1 = f"implements EulerStabSpec;\n{fld}\nsystem DecayStep : ExplicitEuler {{ params: {base}, amp = 1 + lam_r * h_dt; eq: amp = 1 + lam_r * h_dt; }}"
    d2 = f"implements EulerStabSpec;\n{fld}\nsystem DecayStep : ExplicitEuler {{ params: {base}, amp = lam_r * h_dt; eq: amp = lam_r * h_dt; }}"
    return _t(
        "cs_num_rk_decay_stability_model", "physical_model", sp, idx, 4,
        f"Model explicit Euler ODE stability (`EulerStabSpec`) for `lam_r={fmt(lam_r)} Hz` and `h_dt={fmt(h_dt)} s`, verifying `amp = abs(1 - lam_r * h_dt) < 1`.",
        spec, ref, (d1, d2), {"lam_r": lam_r, "h_dt": h_dt},
    )


def _pipe_flow_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    r_in = split_uniform(rng, sp, (100.0, 500.0), (600.0, 2000.0), decimals=1)
    frac = split_uniform(rng, sp, (0.2, 0.45), (0.55, 0.8), decimals=2)
    fld = "field StreamSplit : Conserves { r_in: Hz; frac: 1; r_fast: Hz; r_slow: Hz; regime: r_in > 0 Hz; regime: frac > 0; assume: frac < 1; }"
    diag = "diagram SplitPipe { node src (out f: Frequency); node split : Conserves (in f: Frequency, out fast: Frequency, out slow: Frequency); node w1 (in f: Frequency); node w2 (in f: Frequency); wire src.f -> split.f; wire split.fast -> w1.f; wire split.slow -> w2.f; }"
    base = f"r_in = {fmt(r_in)} Hz, frac = {fmt(frac)}"
    spec = f"trait Conserves {{ rate_hz: Hz; }}\nspec PipeFlowSpec {{\n  {fld}\n  system Router : StreamSplit {{ params: {base}; }}\n  diagram SplitPipe;\n  conservation: rate_hz;\n  invariant: r_fast + r_slow == r_in;\n  invariant: r_fast == frac * r_in;\n}}"
    ref = f"implements PipeFlowSpec;\n{fld}\nsystem Router : StreamSplit {{ params: {base}, r_fast = frac * r_in, r_slow = (1 - frac) * r_in; eq: r_fast = frac * r_in; eq: r_slow = (1 - frac) * r_in; eq: r_fast + r_slow = r_in; }}\n{diag}"
    d1 = f"implements PipeFlowSpec;\n{fld}\nsystem Router : StreamSplit {{ params: {base}, r_fast = frac * r_in, r_slow = frac * r_in; eq: r_fast = frac * r_in; eq: r_slow = frac * r_in; }}\n{diag}"
    d2 = f"implements PipeFlowSpec;\n{fld}\nsystem Router : StreamSplit {{ params: {base}, r_fast = frac * r_in, r_slow = (1 - frac) * r_in; eq: r_fast = frac * r_in; eq: r_slow = (1 - frac) * r_in; }}\ndiagram SplitPipe {{ node src (out f: Frequency); node w1 (in f: Frequency); wire src.f -> w1.f; }}"
    return _t(
        "cs_info_pipeline_flow_model", "physical_model", sp, idx, 2,
        f"Model a throughput-conserving stream splitter (`PipeFlowSpec`) with a `: Conserves` `Frequency` `diagram` for `r_in={fmt(r_in)} Hz` and split fraction `{fmt(frac)}`.",
        spec, ref, (d1, d2), {"r_in": r_in, "frac": frac},
    )


def _ent_base_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    p1 = split_uniform(rng, sp, (0.1, 0.35), (0.6, 0.85), decimals=3)
    h_fn = lambda p: -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    props = "\n".join(f"  property: abs(bin_ent({fmt(p)}) - {fmt(h_fn(p), 10)} bit) < 1e-5 bit;" for p in (p1, 0.5, round(1.0 - p1 * 0.5, 3)))
    spec = f"spec EntBaseSpec {{\n  fn bin_ent(p: 1) -> bit;\n{props}\n}}"
    return _t(
        "cs_info_entropy_base_bug", "bug_repair", sp, idx, 2,
        f"Repair the wrong logarithm base (`ln` vs `log2`) in `bin_ent` so it outputs bits for `EntBaseSpec` (tested near `p={fmt(p1)}`).",
        spec, "implements EntBaseSpec;\nfn bin_ent(p: 1) -> bit { -(p * log2(p) + (1 - p) * log2(1 - p)) * 1 bit }",
        ("implements EntBaseSpec;\nfn bin_ent(p: 1) -> bit { -(p * log10(p) + (1 - p) * log10(1 - p)) * 1 bit }",),
        {"p1": p1}, starter="implements EntBaseSpec;\nfn bin_ent(p: 1) -> bit { -(p * ln(p) + (1 - p) * ln(1 - p)) * 1 bit }",
        fn="bin_ent", inp={"p": p1}, exp=h_fn(p1),
    )


def _kl_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    p1 = split_uniform(rng, sp, (0.15, 0.4), (0.6, 0.85), decimals=3)
    q1 = split_uniform(rng, sp, (0.45, 0.7), (0.15, 0.4), decimals=3)
    kl_fn = lambda p, q: p * math.log2(p / q) + (1.0 - p) * math.log2((1.0 - p) / (1.0 - q))
    props = "\n".join(f"  property: abs(kl_bin({fmt(p)}, {fmt(q)}) - {fmt(kl_fn(p, q), 10)} bit) < 1e-5 bit;" for p, q in ((p1, q1), (q1, p1), (0.5, q1)))
    spec = f"spec KlFixSpec {{\n  fn kl_bin(p: 1, q: 1) -> bit;\n{props}\n}}"
    return _t(
        "cs_info_kl_sign_bug", "bug_repair", sp, idx, 3,
        f"Repair the inverted likelihood ratio in binary KL divergence `kl_bin` (`bit`) for `KlFixSpec` (tested at `p={fmt(p1)}`, `q={fmt(q1)}`).",
        spec, "implements KlFixSpec;\nfn kl_bin(p: 1, q: 1) -> bit { (p * log2(p / q) + (1 - p) * log2((1 - p) / (1 - q))) * 1 bit }",
        ("implements KlFixSpec;\nfn kl_bin(p: 1, q: 1) -> bit { 0 bit }",),
        {"p1": p1, "q1": q1}, starter="implements KlFixSpec;\nfn kl_bin(p: 1, q: 1) -> bit { (p * log2(q / p) + (1 - p) * log2((1 - q) / (1 - p))) * 1 bit }",
        fn="kl_bin", inp={"p": p1, "q": q1}, exp=kl_fn(p1, q1),
    )


def _ode_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    y0 = split_uniform(rng, sp, (2.0, 8.0), (10.0, 30.0), decimals=2)
    k_r = split_uniform(rng, sp, (0.2, 0.8), (1.0, 2.5), decimals=3)
    steps, dt = split_int(rng, sp, (15, 25), (30, 45)), 0.05
    cases = ((y0, k_r, dt, steps), (round(y0 * 2, 2), k_r, dt, steps), (y0, round(k_r * 1.5, 3), dt, steps))
    props = "\n".join(f"  property: abs(ode_decay({fmt(y)}, {fmt(k)} Hz, {fmt(d)} s, {n}) - {fmt(y * math.exp(-k * d * n), 10)}) < 1e-4;" for y, k, d, n in cases)
    spec = f"spec OdeFixSpec {{\n  fn ode_decay(y0: 1, k_r: Hz, dt: s, steps: int) -> 1;\n{props}\n}}"
    return _t(
        "cs_num_ode_sign_bug", "bug_repair", sp, idx, 3,
        f"Repair the growth-vs-decay sign bug in `ode_decay` (`ode_step`) for `OdeFixSpec` (`y0={fmt(y0)}`, `k_r={fmt(k_r)} Hz`, `steps={steps}`).",
        spec, "implements OdeFixSpec;\nfn ode_decay(y0: 1, k_r: Hz, dt: s, steps: int) -> 1 { ode_step(|t: s, y: 1| -> Hz { -k_r * y }, y0, 0 s, dt, steps) }",
        ("implements OdeFixSpec;\nfn ode_decay(y0: 1, k_r: Hz, dt: s, steps: int) -> 1 { y0 }",),
        {"y0": y0, "k_r": k_r, "steps": steps}, starter="implements OdeFixSpec;\nfn ode_decay(y0: 1, k_r: Hz, dt: s, steps: int) -> 1 { ode_step(|t: s, y: 1| -> Hz { k_r * y }, y0, 0 s, dt, steps) }",
        fn="ode_decay", inp={"y0": y0, "k_r": qty(k_r, "Hz"), "dt": qty(dt, "s"), "steps": steps}, exp=y0 * math.exp(-k_r * dt * steps),
    )


def _lin_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    d1_v = split_uniform(rng, sp, (3.0, 6.0), (8.0, 15.0), decimals=2)
    d2_v = split_uniform(rng, sp, (2.0, 5.0), (7.0, 14.0), decimals=2)
    m_lit = f"[[{fmt(d1_v)}, 1], [1, {fmt(d2_v)}]]"
    b1, b2, b3 = [d1_v * 2 + 1, 2 + d2_v], [d1_v + 3, 1 + d2_v * 3], [d1_v * 3 + 2, 3 + d2_v * 2]
    spec = (
        f"spec LinFixSpec {{\n  fn solve2(a_mat: mat2<1>, b_vec: vec2<1>) -> vec2<1>;\n"
        f"  property: norm(solve2({m_lit}, [{fmt(b1[0], 10)}, {fmt(b1[1], 10)}]) - [2, 1]) < 1e-4;\n"
        f"  property: norm(solve2({m_lit}, [{fmt(b2[0], 10)}, {fmt(b2[1], 10)}]) - [1, 3]) < 1e-4;\n"
        f"  property: norm(solve2({m_lit}, [{fmt(b3[0], 10)}, {fmt(b3[1], 10)}]) - [3, 2]) < 1e-4;\n}}"
    )
    return _t(
        "cs_num_linear_solve_bug", "bug_repair", sp, idx, 5,
        f"Repair `solve2` to invoke `linear_solve` on the 2x2 system for `LinFixSpec` (diagonal `{fmt(d1_v)}`, `{fmt(d2_v)}`).",
        spec, "implements LinFixSpec;\nfn solve2(a_mat: mat2<1>, b_vec: vec2<1>) -> vec2<1> { linear_solve(a_mat, b_vec) }",
        ("implements LinFixSpec;\nfn solve2(a_mat: mat2<1>, b_vec: vec2<1>) -> vec2<1> { [0, 0] }",),
        {"d1_v": d1_v, "d2_v": d2_v}, starter="implements LinFixSpec;\nfn solve2(a_mat: mat2<1>, b_vec: vec2<1>) -> vec2<1> { b_vec }",
        fn="solve2", inp={"a_mat": {"value": [[d1_v, 1.0], [1.0, d2_v]], "unit": "1"}, "b_vec": {"value": b1, "unit": "1"}}, exp=[2.0, 1.0],
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("cs_num_littles_law_derive", DOM, SUB, "derive_proof", 2, _little_derive),
    make_family("cs_info_entropy_bound_derive", DOM, SUB, "derive_proof", 3, _ent_bound_derive),
    make_family("cs_num_newton_step_derive", DOM, SUB, "derive_proof", 4, _newton_derive, eval_only=True),
    make_family("cs_num_root_solve_fn", DOM, SUB, "fn_synthesis", 3, _root_fn),
    make_family("cs_num_quadrature_integrate_fn", DOM, SUB, "fn_synthesis", 3, _quad_fn),
    make_family("cs_info_shannon_hartley_fn", DOM, SUB, "fn_synthesis", 3, _shannon_fn, eval_only=True),
    make_family("cs_info_channel_capacity_model", DOM, SUB, "physical_model", 3, _chan_model),
    make_family("cs_num_cfl_stability_model", DOM, SUB, "physical_model", 3, _cfl_model),
    make_family("cs_num_rk_decay_stability_model", DOM, SUB, "physical_model", 4, _euler_stab_model, eval_only=True),
    make_family("cs_info_pipeline_flow_model", DOM, SUB, "physical_model", 2, _pipe_flow_model),
    make_family("cs_info_entropy_base_bug", DOM, SUB, "bug_repair", 2, _ent_base_bug),
    make_family("cs_info_kl_sign_bug", DOM, SUB, "bug_repair", 3, _kl_bug),
    make_family("cs_num_ode_sign_bug", DOM, SUB, "bug_repair", 3, _ode_bug),
    make_family("cs_num_linear_solve_bug", DOM, SUB, "bug_repair", 5, _lin_bug),
)
