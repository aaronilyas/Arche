"""Calculus, numerical quadrature, and differential-equation task families for Arche's STEM RLVR curriculum.
Inputs: seeded `random.Random`, `Split`, instance index; outputs: `FAMILIES` (`tuple[TaskFamily, ...]`) of `SpecTask`s."""

from __future__ import annotations

import math
import random
from typing import Any

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import Archetype, SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "mathematics", "calculus_odes"


def _mk(
    fid: str, arch: Archetype, sp: Split, idx: int, diff: int, prompt: str, spec: str, ref: str,
    *, starter: str | None = None, entry: str | None = None, inputs: dict[str, Any] | None = None,
    expected: Any | None = None, dummies: tuple[str, ...] = (), params: dict[str, Any],
) -> SpecTask:
    return make_task(
        family_id=fid, domain=DOM, subdomain=SUB, archetype=arch, split=sp, instance_idx=idx,
        difficulty=diff, prompt=prompt, spec_source=spec, reference_source=ref,
        starter_source=starter, entry_fn=entry, sample_inputs=inputs, expected_output=expected,
        dummy_candidates=dummies, parameters=params,
    )


def _exp_ode_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k0 = split_uniform(rng, sp, (0.2, 1.8), (2.2, 6.0), decimals=2)
    ks = fmt(k0)
    spec = (
        f"spec ExpOdeSpec {{\n  derive exp_relax(y0: 1, t: s) -> 1\n"
        f"    requires: y0 > 0\n    ensures: result == y0 * exp(-{ks} s^-1 * t);\n}}"
    )
    ref = (
        f"implements ExpOdeSpec;\nderive exp_relax(y0: 1, t: s) -> 1\n"
        f"  requires: y0 > 0\n  ensures: result == y0 * exp(-{ks} s^-1 * t)\n{{\n"
        f"  step y = y0 * exp(-{ks} s^-1 * t) by: definition;\n"
        f"  step ddt(y) == -{ks} s^-1 * y     by: calculus;\n  conclude y\n}}"
    )
    d1 = ref.replace(f"exp(-{ks} s^-1 * t)", f"exp({ks} s^-1 * t)")
    d2 = f"implements ExpOdeSpec;\nderive exp_relax(y0: 1, t: s) -> 1\n  requires: y0 > 0 {{\n  step y = y0 * exp(-{ks} s^-1 * t) by: definition;\n  conclude y\n}}"
    prompt = f"Write Arche `derive exp_relax(y0: 1, t: s) -> 1` for `spec ExpOdeSpec` certifying dy/dt == -{ks}*y with decay constant k0={ks} s^-1."
    return _mk("math_calc_exp_ode_derive", "derive_proof", sp, idx, 3, prompt, spec, ref,
               entry="exp_relax", inputs={"y0": 3.0, "t": qty(0.5, "s")},
               expected=3.0 * math.exp(-k0 * 0.5), dummies=(d1, d2), params={"k0": k0})


def _harmonic_ode_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    w0 = split_int(rng, sp, (2, 12), (13, 28))
    amp_p = split_uniform(rng, sp, (1.0, 5.0), (6.0, 14.0), decimals=2)
    w2 = w0 * w0
    exp = amp_p * math.cos(w0 * 0.25)
    spec = (
        f"spec HarmonicWaveSpec {{\n  derive harmonic_sol(amp: 1, t: s) -> 1\n"
        f"    requires: amp > 0\n    ensures: result == amp * cos({w0} rad/s * t);\n"
        f"  property: abs(harmonic_sol({fmt(amp_p)}, 0.25 s) - ({fmt(exp, 9)})) < 1e-4;\n}}"
    )
    ref = (
        f"implements HarmonicWaveSpec;\nderive harmonic_sol(amp: 1, t: s) -> 1\n"
        f"  requires: amp > 0\n  ensures: result == amp * cos({w0} rad/s * t)\n{{\n"
        f"  step y = amp * cos({w0} rad/s * t) by: definition;\n"
        f"  step ddt(ddt(y)) == -{w2} s^-2 * y by: calculus;\n  conclude y\n}}"
    )
    d1 = ref.replace(f"cos({w0} rad/s * t)", f"sin({w0} rad/s * t)")
    d2 = f"implements HarmonicWaveSpec;\nderive harmonic_sol(amp: 1, t: s) -> 1\n  requires: amp > 0 {{\n  step y = amp * cos({w0} rad/s * t) by: definition;\n  conclude y\n}}"
    prompt = f"Prove second-order harmonic ODE satisfaction in Arche `derive harmonic_sol(amp: 1, t: s) -> 1` for `spec HarmonicWaveSpec` (w0={w0} rad/s, probe amp={fmt(amp_p)})."
    return _mk("math_calc_harmonic_ode_derive", "derive_proof", sp, idx, 4, prompt, spec, ref,
               entry="harmonic_sol", inputs={"amp": amp_p, "t": qty(0.25, "s")},
               expected=exp, dummies=(d1, d2), params={"w0": w0, "amp_p": amp_p})


def _affine_ode_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k0 = split_uniform(rng, sp, (0.3, 1.5), (2.0, 5.5), decimals=2)
    yeq = split_uniform(rng, sp, (1.0, 8.0), (10.0, 25.0), decimals=2)
    ks, ys = fmt(k0), fmt(yeq)
    rhs = f"{ys} + (y0 - {ys}) * exp(-{ks} s^-1 * t)"
    spec = (
        f"spec AffineRelaxSpec {{\n  derive affine_relax(y0: 1, t: s) -> 1\n"
        f"    ensures: result == {rhs};\n}}"
    )
    ref = (
        f"implements AffineRelaxSpec;\nderive affine_relax(y0: 1, t: s) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step y = {rhs} by: definition;\n"
        f"  step ddt(y) == -{ks} s^-1 * (y - {ys}) by: calculus;\n  conclude y\n}}"
    )
    d1 = f"implements AffineRelaxSpec;\nderive affine_relax(y0: 1, t: s) -> 1 {{\n  step y = y0 * exp(-{ks} s^-1 * t) by: definition;\n  conclude y\n}}"
    d2 = f"implements AffineRelaxSpec;\nderive affine_relax(y0: 1, t: s) -> 1 {{\n  step y = {rhs} by: definition;\n  conclude y\n}}"
    prompt = f"Write Arche `derive affine_relax(y0: 1, t: s) -> 1` for `spec AffineRelaxSpec` certifying dy/dt == -{ks}*(y - {ys}) with k0={ks} s^-1, y_eq={ys}."
    return _mk("math_calc_damped_exp_derive", "derive_proof", sp, idx, 4, prompt, spec, ref,
               entry="affine_relax", inputs={"y0": yeq + 4.0, "t": qty(0.5, "s")},
               expected=yeq + 4.0 * math.exp(-k0 * 0.5), dummies=(d1, d2), params={"k0": k0, "y_eq": yeq})


def _definite_integral_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (1, 5), (6, 12))
    b0 = split_int(rng, sp, (1, 6), (7, 14))
    c0 = split_int(rng, sp, (1, 5), (6, 11))
    us = (1.0, 2.0, 3.0)
    vals = [(a0 / 3.0) * (u ** 3) + (b0 / 2.0) * (u ** 2) + c0 * u for u in us]
    props = "\n".join(f"  property: abs(poly_area({fmt(u)}) - {fmt(v, 9)}) < 1e-5;" for u, v in zip(us, vals))
    spec = f"spec PolyAreaSpec {{\n  fn poly_area(upper: 1) -> 1;\n{props}\n}}"
    ref = f"implements PolyAreaSpec;\nfn poly_area(upper: 1) -> 1 {{ integrate(|x: 1| -> 1 {{ {a0} * x^2 + {b0} * x + {c0} }}, 0, upper, 8) }}"
    d1 = f"implements PolyAreaSpec;\nfn poly_area(upper: 1) -> 1 {{ ({a0} * upper^2 + {b0} * upper + {c0}) * upper }}"
    d2 = "implements PolyAreaSpec;\nfn poly_area(upper: 1) -> 1 { 0 }"
    prompt = f"Synthesize Arche `fn poly_area(upper: 1) -> 1` using `integrate` for `spec PolyAreaSpec` integrating {a0}*x^2 + {b0}*x + {c0} on [0, upper]."
    return _mk("math_calc_definite_integral_fn", "fn_synthesis", sp, idx, 3, prompt, spec, ref,
               entry="poly_area", inputs={"upper": us[1]}, expected=vals[1], dummies=(d1, d2),
               params={"a0": a0, "b0": b0, "c0": c0})


def _ode_step_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k0 = split_uniform(rng, sp, (0.2, 0.8), (1.0, 2.4), decimals=2)
    yeq = split_uniform(rng, sp, (2.0, 8.0), (10.0, 20.0), decimals=2)
    cases = [(yeq + 5.0, 0.05, 10), (yeq + 10.0, 0.05, 20), (yeq - 3.0, 0.025, 20)]
    outs = [yeq + (y0 - yeq) * math.exp(-k0 * dt * st) for y0, dt, st in cases]
    props = "\n".join(
        f"  property: abs(cool_step({fmt(y0)}, {fmt(dt)} s, {st}) - {fmt(o, 8)}) < 1e-4;"
        for (y0, dt, st), o in zip(cases, outs)
    )
    spec = f"spec CoolStepSpec {{\n  fn cool_step(y0: 1, dt: s, steps: int) -> 1;\n{props}\n}}"
    ref = (
        "implements CoolStepSpec;\nfn cool_step(y0: 1, dt: s, steps: int) -> 1 {\n"
        f"  ode_step(|t: s, y: 1| -> 1/s {{ -{fmt(k0)} s^-1 * (y - {fmt(yeq)}) }}, y0, 0 s, dt, steps)\n}}"
    )
    d1 = "implements CoolStepSpec;\nfn cool_step(y0: 1, dt: s, steps: int) -> 1 { y0 }"
    d2 = f"implements CoolStepSpec;\nfn cool_step(y0: 1, dt: s, steps: int) -> 1 {{ {fmt(yeq)} }}"
    y0, dt, st = cases[1]
    prompt = f"Implement Arche `fn cool_step(y0: 1, dt: s, steps: int) -> 1` via `ode_step` for `spec CoolStepSpec` integrating dy/dt = -{fmt(k0)}*(y - {fmt(yeq)})."
    return _mk("math_calc_ode_step_fn", "fn_synthesis", sp, idx, 5, prompt, spec, ref,
               entry="cool_step", inputs={"y0": y0, "dt": qty(dt, "s"), "steps": st},
               expected=outs[1], dummies=(d1, d2), params={"k0": k0, "y_eq": yeq})


def _transcendental_root_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_uniform(rng, sp, (0.4, 1.0), (1.2, 2.0), decimals=2)
    b0 = split_uniform(rng, sp, (1.0, 3.0), (4.0, 8.0), decimals=2)
    xs = (0.5, 1.0, 1.5)
    rhss = [math.exp(a0 * x) + b0 * x for x in xs]
    props = "\n".join(f"  property: abs(exp_lin_root({fmt(r, 9)}) - {fmt(x)}) < 1e-5;" for x, r in zip(xs, rhss))
    spec = f"spec ExpLinRootSpec {{\n  fn exp_lin_root(rhs: 1) -> 1;\n{props}\n}}"
    ref = f"implements ExpLinRootSpec;\nfn exp_lin_root(rhs: 1) -> 1 {{ solve_root(|x: 1| exp({fmt(a0)} * x) + {fmt(b0)} * x - rhs, 0, 5, 1e-10) }}"
    d1 = f"implements ExpLinRootSpec;\nfn exp_lin_root(rhs: 1) -> 1 {{ rhs / {fmt(b0)} }}"
    d2 = "implements ExpLinRootSpec;\nfn exp_lin_root(rhs: 1) -> 1 { 1 }"
    prompt = f"Synthesize Arche `fn exp_lin_root(rhs: 1) -> 1` using `solve_root` for `spec ExpLinRootSpec` solving exp({fmt(a0)}*x) + {fmt(b0)}*x == rhs on [0, 5]."
    return _mk("math_calc_transcendental_root_fn", "fn_synthesis", sp, idx, 4, prompt, spec, ref,
               entry="exp_lin_root", inputs={"rhs": rhss[1]}, expected=xs[1], dummies=(d1, d2),
               params={"a0": a0, "b0": b0})


def _logistic_ode_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    r0 = split_uniform(rng, sp, (0.15, 0.6), (0.8, 2.2), decimals=2)
    cap = split_uniform(rng, sp, (40.0, 120.0), (150.0, 400.0), decimals=1)
    pop = round(0.25 * cap, 2)
    fld = (
        "field LogisticODE {\n  r_rate: 1/s;\n  K_cap: 1;\n  pop: 1;\n  growth: 1/s;\n"
        "  regime: r_rate > 0;\n  regime: K_cap > 0;\n  regime: pop > 0;\n  regime: pop < K_cap;\n"
        f"  regime: abs(r_rate - {fmt(r0)} s^-1) < 1e-6 s^-1;\n"
        f"  regime: abs(K_cap - {fmt(cap)}) < 1e-6;\n"
        f"  regime: abs(pop - {fmt(pop)}) < 1e-6;\n"
        "  regime: abs(growth - r_rate * pop * (1 - pop / K_cap)) < 1e-5 s^-1;\n"
        "  assume: pop <= 0.5 * K_cap;\n}"
    )
    spec = (
        f"spec LogisticSpec {{\n{fld}\n  system LogisticPop : LogisticODE {{\n"
        "    params: r_rate: 1/s, K_cap: 1, pop: 1, growth: 1/s;\n"
        "    eq: ddt(pop) = r_rate * pop * (1 - pop / K_cap);\n"
        "    eq: growth = r_rate * pop * (1 - pop / K_cap);\n  }\n}"
    )
    ref = (
        f"implements LogisticSpec;\n{fld}\n  system LogisticPop : LogisticODE {{\n    params:\n"
        f"      r_rate = {fmt(r0)} s^-1, K_cap = {fmt(cap)}, pop = {fmt(pop)}, growth = r_rate * pop * (1 - pop / K_cap);\n"
        "    eq: ddt(pop) = r_rate * pop * (1 - pop / K_cap);\n"
        "    eq: growth = r_rate * pop * (1 - pop / K_cap);\n  }"
    )
    d1 = ref.replace("growth = r_rate * pop * (1 - pop / K_cap);", "growth = r_rate * pop;")
    d2 = ref.replace("eq: ddt(pop) = r_rate * pop * (1 - pop / K_cap);", "eq: ddt(pop) = 0 s^-1;")
    prompt = f"Construct Arche `field LogisticODE` and `system LogisticPop` for `spec LogisticSpec` with r_rate={fmt(r0)} s^-1, K_cap={fmt(cap)}, pop={fmt(pop)}."
    return _mk("math_calc_logistic_ode_model", "physical_model", sp, idx, 3, prompt, spec, ref,
               dummies=(d1, d2), params={"r_rate": r0, "K_cap": cap, "pop": pop})


def _diffusion_mode_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    alpha_d = split_uniform(rng, sp, (0.2, 1.2), (1.8, 4.5), decimals=2)
    wn = split_uniform(rng, sp, (0.5, 2.0), (2.5, 5.0), decimals=2)
    fld = (
        "field HeatFourierMode {\n  alpha_d: m^2/s;\n  wn: 1/m;\n  gamma_d: 1/s;\n  amp_u: 1;\n"
        "  regime: alpha_d > 0;\n  regime: wn > 0;\n  regime: gamma_d > 0;\n  regime: amp_u > 0;\n"
        f"  regime: abs(alpha_d - {fmt(alpha_d)} m^2/s) < 1e-6 m^2/s;\n"
        f"  regime: abs(wn - {fmt(wn)} m^-1) < 1e-6 m^-1;\n"
        "  regime: abs(gamma_d - alpha_d * wn^2) < 1e-5 s^-1;\n"
        "  assume: amp_u <= 10;\n}"
    )
    spec = (
        f"spec HeatModeSpec {{\n{fld}\n  system FourierDecay : HeatFourierMode {{\n"
        "    params: alpha_d: m^2/s, wn: 1/m, gamma_d: 1/s, amp_u: 1;\n"
        "    eq: gamma_d = alpha_d * wn^2;\n    eq: ddt(amp_u) = -gamma_d * amp_u;\n  }\n}"
    )
    ref = (
        f"implements HeatModeSpec;\n{fld}\n  system FourierDecay : HeatFourierMode {{\n    params:\n"
        f"      alpha_d = {fmt(alpha_d)} m^2/s, wn = {fmt(wn)} m^-1, gamma_d = alpha_d * wn^2, amp_u = 1;\n"
        "    eq: gamma_d = alpha_d * wn^2;\n    eq: ddt(amp_u) = -gamma_d * amp_u;\n  }"
    )
    d1 = ref.replace("gamma_d = alpha_d * wn^2,", f"gamma_d = {fmt(alpha_d * wn, 9)} s^-1,")
    d2 = ref.replace("eq: gamma_d = alpha_d * wn^2;", "eq: gamma_d = 0 s^-1;")
    prompt = f"Build Arche `field HeatFourierMode` and `system FourierDecay` for `spec HeatModeSpec` with diffusivity alpha_d={fmt(alpha_d)} m^2/s and wavenumber wn={fmt(wn)} 1/m."
    return _mk("math_calc_diffusion_mode_model", "physical_model", sp, idx, 4, prompt, spec, ref,
               dummies=(d1, d2), params={"alpha_d": alpha_d, "wn": wn})


def _ode_sign_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k0 = split_uniform(rng, sp, (0.4, 2.0), (2.5, 6.5), decimals=2)
    ks = fmt(k0)
    spec = (
        f"spec DecayFixSpec {{\n  derive fixed_decay(y0: 1, t: s) -> 1\n"
        f"    requires: y0 > 0\n    ensures: result == y0 * exp(-{ks} s^-1 * t);\n}}"
    )
    ref = (
        f"implements DecayFixSpec;\nderive fixed_decay(y0: 1, t: s) -> 1\n"
        f"  requires: y0 > 0\n  ensures: result == y0 * exp(-{ks} s^-1 * t)\n{{\n"
        f"  step y = y0 * exp(-{ks} s^-1 * t) by: definition;\n"
        f"  step ddt(y) == -{ks} s^-1 * y     by: calculus;\n  conclude y\n}}"
    )
    starter = (
        f"implements DecayFixSpec;\nderive fixed_decay(y0: 1, t: s) -> 1\n"
        f"  requires: y0 > 0\n  ensures: result == y0 * exp(-{ks} s^-1 * t)\n{{\n"
        f"  step y = y0 * exp({ks} s^-1 * t) by: definition;\n"
        f"  step ddt(y) == -{ks} s^-1 * y    by: calculus;\n  conclude y\n}}"
    )
    d1 = f"implements DecayFixSpec;\nderive fixed_decay(y0: 1, t: s) -> 1\n  requires: y0 > 0 {{\n  step y = y0 * exp(-{ks} s^-1 * t) by: definition;\n  conclude y\n}}"
    prompt = f"Repair the exponent sign error in Arche `derive fixed_decay(y0: 1, t: s) -> 1` for `spec DecayFixSpec` (k0={ks} s^-1)."
    return _mk("math_calc_ode_sign_bug", "bug_repair", sp, idx, 3, prompt, spec, ref,
               starter=starter, entry="fixed_decay", inputs={"y0": 4.0, "t": qty(0.5, "s")},
               expected=4.0 * math.exp(-k0 * 0.5), dummies=(d1,), params={"k0": k0})


def _trapezoid_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (2, 14), (15, 34))
    b0 = split_int(rng, sp, (1, 14), (15, 32))
    rhs = f"0.5 * (({a0} * lo + {b0}) + ({a0} * hi + {b0})) * (hi - lo)"
    spec = f"spec TrapLinearSpec {{\n  fn trap_linear(lo: 1, hi: 1) -> 1\n    requires: hi > lo\n    ensures: 2 * result == (({a0} * lo + {b0}) + ({a0} * hi + {b0})) * (hi - lo);\n}}"
    ref = f"implements TrapLinearSpec;\nfn trap_linear(lo: 1, hi: 1) -> 1\n  requires: hi > lo\n{{ {rhs} }}"
    starter = ref.replace("0.5 * ", "")
    d1 = "implements TrapLinearSpec;\nfn trap_linear(lo: 1, hi: 1) -> 1\n  requires: hi > lo\n{ hi - lo }"
    lo_v, hi_v = 1.0, 4.0
    exp_v = 0.5 * ((a0 * lo_v + b0) + (a0 * hi_v + b0)) * (hi_v - lo_v)
    prompt = f"Repair the missing 0.5 factor in Arche `fn trap_linear(lo: 1, hi: 1) -> 1` for `spec TrapLinearSpec` integrating {a0}*x + {b0}."
    return _mk("math_calc_trapezoid_factor_bug", "bug_repair", sp, idx, 3, prompt, spec, ref,
               starter=starter, entry="trap_linear", inputs={"lo": lo_v, "hi": hi_v}, expected=exp_v,
               dummies=(d1,), params={"a0": a0, "b0": b0})


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("math_calc_exp_ode_derive", DOM, SUB, "derive_proof", 3, _exp_ode_derive),
    make_family("math_calc_harmonic_ode_derive", DOM, SUB, "derive_proof", 4, _harmonic_ode_derive),
    make_family("math_calc_damped_exp_derive", DOM, SUB, "derive_proof", 4, _affine_ode_derive, eval_only=True),
    make_family("math_calc_definite_integral_fn", DOM, SUB, "fn_synthesis", 3, _definite_integral_fn),
    make_family("math_calc_ode_step_fn", DOM, SUB, "fn_synthesis", 5, _ode_step_fn),
    make_family("math_calc_transcendental_root_fn", DOM, SUB, "fn_synthesis", 4, _transcendental_root_fn, eval_only=True),
    make_family("math_calc_logistic_ode_model", DOM, SUB, "physical_model", 3, _logistic_ode_model),
    make_family("math_calc_diffusion_mode_model", DOM, SUB, "physical_model", 4, _diffusion_mode_model),
    make_family("math_calc_ode_sign_bug", DOM, SUB, "bug_repair", 3, _ode_sign_bug),
    make_family("math_calc_trapezoid_factor_bug", DOM, SUB, "bug_repair", 3, _trapezoid_bug),
)
