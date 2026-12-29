"""Algebra, polynomial, complex-number, and root-finding task families for Arche's STEM RLVR curriculum.
Inputs: seeded `random.Random`, `Split`, instance index; outputs: `FAMILIES` (`tuple[TaskFamily, ...]`) of `SpecTask`s."""

from __future__ import annotations

import math
import random
from typing import Any

from arche.env.domains._helpers import fmt, make_family, make_task, split_int, split_uniform
from arche.env.task_types import Archetype, SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "mathematics", "algebra_polynomials"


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


def _complete_square_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    h0 = split_int(rng, sp, (2, 12), (13, 30))
    k0 = split_int(rng, sp, (1, 18), (19, 45))
    c_lin, c_con = 2 * h0, h0 * h0 + k0
    rhs = f"(x + {h0})^2 + {k0}"
    spec = f"spec CompleteSqSpec {{\n  derive shifted_parabola(x: 1) -> 1\n    ensures: result == {rhs};\n}}"
    ref = (
        f"implements CompleteSqSpec;\nderive shifted_parabola(x: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step p = x^2 + {c_lin} * x + {c_con} by: definition;\n"
        f"  step   = {rhs} by: algebra;\n  conclude p\n}}"
    )
    d1 = f"implements CompleteSqSpec;\nderive shifted_parabola(x: 1) -> 1 {{\n  step p = (x - {h0})^2 + {k0} by: definition;\n  conclude p\n}}"
    d2 = f"implements CompleteSqSpec;\nderive shifted_parabola(x: 1) -> 1 {{\n  step p = {rhs} by: definition;\n  conclude p\n}}"
    prompt = f"Write Arche `derive shifted_parabola(x: 1) -> 1` for `spec CompleteSqSpec` completing the square for x^2 + {c_lin}*x + {c_con} (h0={h0}, k0={k0})."
    return _mk("math_alg_complete_square_derive", "derive_proof", sp, idx, 2, prompt, spec, ref,
               entry="shifted_parabola", inputs={"x": 2.0}, expected=(2.0 + h0) ** 2 + k0, dummies=(d1, d2),
               params={"h0": h0, "k0": k0})


def _sophie_germain_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (1, 10), (11, 22))
    xp = split_int(rng, sp, (2, 11), (12, 24))
    c4, c2, c0 = 4 * (a0 ** 4), 2 * a0, 2 * (a0 ** 2)
    rhs = f"(x^2 - {c2} * x + {c0}) * (x^2 + {c2} * x + {c0})"
    exp = float(xp ** 4 + c4)
    spec = (
        f"spec SophieGermainSpec {{\n  derive factor_biquad(x: 1) -> 1\n    ensures: result == {rhs};\n"
        f"  property: abs(factor_biquad({xp}) - {fmt(exp, 10)}) < 1e-3;\n}}"
    )
    ref = (
        f"implements SophieGermainSpec;\nderive factor_biquad(x: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step q = x^4 + {c4} by: definition;\n  step   = (x^2 + {c0})^2 - ({c2} * x)^2 by: algebra;\n"
        f"  step   = {rhs} by: algebra;\n  conclude q\n}}"
    )
    d1 = f"implements SophieGermainSpec;\nderive factor_biquad(x: 1) -> 1 {{\n  step q = x^4 - {c4} by: definition;\n  conclude q\n}}"
    d2 = f"implements SophieGermainSpec;\nderive factor_biquad(x: 1) -> 1 {{\n  step q = {rhs} by: definition;\n  conclude q\n}}"
    prompt = f"Construct Arche `derive factor_biquad(x: 1) -> 1` for `spec SophieGermainSpec` factoring x^4 + {c4} (a0={a0}, probe x={xp})."
    return _mk("math_alg_sophie_germain_derive", "derive_proof", sp, idx, 4, prompt, spec, ref,
               entry="factor_biquad", inputs={"x": float(xp)}, expected=exp, dummies=(d1, d2),
               params={"a0": a0, "xp": xp})


def _cube_factor_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    m0 = split_int(rng, sp, (2, 14), (15, 32))
    xp = split_int(rng, sp, (2, 11), (12, 25))
    rhs = f"(x + {m0}) * (x^2 - {m0} * x + {m0 * m0})"
    exp = float(xp ** 3 + m0 ** 3)
    spec = (
        f"spec CubeSumSpec {{\n  derive sum_cubes(x: 1) -> 1\n    ensures: result == {rhs};\n"
        f"  property: abs(sum_cubes({xp}) - {fmt(exp, 10)}) < 1e-3;\n}}"
    )
    ref = (
        f"implements CubeSumSpec;\nderive sum_cubes(x: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step s = x^3 + {m0 ** 3} by: definition;\n  step   = {rhs} by: algebra;\n  conclude s\n}}"
    )
    d1 = f"implements CubeSumSpec;\nderive sum_cubes(x: 1) -> 1 {{\n  step s = (x + {m0})^3 by: definition;\n  conclude s\n}}"
    d2 = f"implements CubeSumSpec;\nderive sum_cubes(x: 1) -> 1 {{\n  step s = {rhs} by: definition;\n  conclude s\n}}"
    prompt = f"Write Arche `derive sum_cubes(x: 1) -> 1` for `spec CubeSumSpec` proving the cubic factorization of x^3 + {m0 ** 3} (m0={m0}, probe x={xp})."
    return _mk("math_alg_cube_factor_derive", "derive_proof", sp, idx, 3, prompt, spec, ref,
               entry="sum_cubes", inputs={"x": float(xp)}, expected=exp, dummies=(d1, d2),
               params={"m0": m0, "xp": xp})


def _lagrange_2d_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (2, 10), (11, 24))
    b0 = split_int(rng, sp, (3, 11), (12, 26))
    ab2 = a0 * a0 + b0 * b0
    rhs = f"({a0} * u + {b0} * v)^2 + ({a0} * v - {b0} * u)^2"
    spec = f"spec LagrangeIdSpec {{\n  derive lagrange_2d(u: 1, v: 1) -> 1\n    ensures: result == {rhs};\n}}"
    ref = (
        f"implements LagrangeIdSpec;\nderive lagrange_2d(u: 1, v: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step lhs = {ab2} * (u^2 + v^2) by: definition;\n  step     = {rhs} by: algebra;\n  conclude lhs\n}}"
    )
    d1 = f"implements LagrangeIdSpec;\nderive lagrange_2d(u: 1, v: 1) -> 1 {{\n  step lhs = ({a0} * u + {b0} * v)^2 by: definition;\n  conclude lhs\n}}"
    d2 = f"implements LagrangeIdSpec;\nderive lagrange_2d(u: 1, v: 1) -> 1 {{\n  step lhs = {rhs} by: definition;\n  conclude lhs\n}}"
    prompt = f"Prove Lagrange's 2D sum-of-squares identity in Arche `derive lagrange_2d(u: 1, v: 1) -> 1` for `spec LagrangeIdSpec` with weights a0={a0}, b0={b0}."
    return _mk("math_alg_vieta_sum_sq_derive", "derive_proof", sp, idx, 3, prompt, spec, ref,
               entry="lagrange_2d", inputs={"u": 2.0, "v": -1.0}, expected=ab2 * 5.0, dummies=(d1, d2),
               params={"a0": a0, "b0": b0})


def _complex_quad_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (1, 5), (6, 12))
    b0 = split_int(rng, sp, (-5, -1), (2, 8))
    c0 = split_int(rng, sp, (1, 6), (7, 14))
    d0 = split_int(rng, sp, (2, 7), (8, 15))
    zs = [complex(1.0, 2.0), complex(-2.0, 1.0), complex(3.0, -1.0)]
    outs = [a0 * z * z + b0 * z + complex(c0, d0) for z in zs]
    props = "\n".join(
        f"  property: abs(complex_poly(complex({fmt(z.real)}, {fmt(z.imag)})) - complex({fmt(o.real)}, {fmt(o.imag)})) < 1e-6;"
        for z, o in zip(zs, outs)
    )
    spec = f"spec ComplexPolySpec {{\n  fn complex_poly(z: complex<1>) -> complex<1>;\n{props}\n}}"
    ref = f"implements ComplexPolySpec;\nfn complex_poly(z: complex<1>) -> complex<1> {{ {a0} * z * z + {b0} * z + complex({c0}, {d0}) }}"
    d1 = f"implements ComplexPolySpec;\nfn complex_poly(z: complex<1>) -> complex<1> {{ {a0} * z * z + complex({c0}, {d0}) }}"
    d2 = "implements ComplexPolySpec;\nfn complex_poly(z: complex<1>) -> complex<1> { z }"
    prompt = f"Implement Arche `fn complex_poly(z: complex<1>) -> complex<1>` for `spec ComplexPolySpec` evaluating {a0}*z^2 + ({b0})*z + ({c0} + {d0}i)."
    return _mk("math_alg_complex_quad_fn", "fn_synthesis", sp, idx, 3, prompt, spec, ref,
               entry="complex_poly", inputs={"z": zs[0]}, expected=outs[0], dummies=(d1, d2),
               params={"a0": a0, "b0": b0, "c0": c0, "d0": d0})


def _horner_poly_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a3 = split_int(rng, sp, (1, 5), (6, 11))
    a2 = split_int(rng, sp, (2, 7), (8, 15))
    a1 = split_int(rng, sp, (1, 6), (7, 13))
    a0 = split_int(rng, sp, (3, 9), (10, 20))
    pts = (0.0, 1.0, 2.0, -1.0)
    vals = [((a3 * x + a2) * x + a1) * x + a0 for x in pts]
    props = "\n".join(f"  property: abs(eval_cubic({fmt(x)}) - ({fmt(v, 9)})) < 1e-6;" for x, v in zip(pts, vals))
    spec = (
        f"spec CubicEvalSpec {{\n  fn eval_cubic(x: 1) -> 1;\n{props}\n"
        f"  property: forall x in 0 .. 5 => eval_cubic(x) > 0;\n}}"
    )
    ref = f"implements CubicEvalSpec;\nfn eval_cubic(x: 1) -> 1 {{ (({a3} * x + {a2}) * x + {a1}) * x + {a0} }}"
    d1 = f"implements CubicEvalSpec;\nfn eval_cubic(x: 1) -> 1 {{ {a3} * x^3 + {a2} * x^2 + {a0} }}"
    d2 = f"implements CubicEvalSpec;\nfn eval_cubic(x: 1) -> 1 {{ {a0} }}"
    prompt = f"Synthesize Arche `fn eval_cubic(x: 1) -> 1` for `spec CubicEvalSpec` computing {a3}*x^3 + {a2}*x^2 + {a1}*x + {a0}."
    return _mk("math_alg_horner_poly_fn", "fn_synthesis", sp, idx, 1, prompt, spec, ref,
               entry="eval_cubic", inputs={"x": 2.0}, expected=vals[2], dummies=(d1, d2),
               params={"a3": a3, "a2": a2, "a1": a1, "a0": a0})


def _cubic_root_solver(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    p0 = split_uniform(rng, sp, (1.0, 4.0), (5.0, 12.0), decimals=2)
    xs = [1.0, 2.0, 3.0]
    rhss = [x ** 3 + p0 * x for x in xs]
    props = "\n".join(f"  property: abs(cubic_root({fmt(r, 8)}) - {fmt(x)}) < 1e-5;" for x, r in zip(xs, rhss))
    spec = f"spec CubicRootSpec {{\n  fn cubic_root(rhs: 1) -> 1;\n{props}\n}}"
    ref = f"implements CubicRootSpec;\nfn cubic_root(rhs: 1) -> 1 {{ solve_root(|x: 1| x^3 + {fmt(p0)} * x - rhs, 0, 20, 1e-10) }}"
    d1 = f"implements CubicRootSpec;\nfn cubic_root(rhs: 1) -> 1 {{ rhs / {fmt(p0)} }}"
    d2 = "implements CubicRootSpec;\nfn cubic_root(rhs: 1) -> 1 { 1 }"
    prompt = f"Implement Arche `fn cubic_root(rhs: 1) -> 1` using `solve_root` for `spec CubicRootSpec` solving x^3 + {fmt(p0)}*x == rhs on [0, 20]."
    return _mk("math_alg_poly_root_solver", "fn_synthesis", sp, idx, 5, prompt, spec, ref,
               entry="cubic_root", inputs={"rhs": rhss[1]}, expected=xs[1], dummies=(d1, d2),
               params={"p0": p0})


def _vieta_system_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (1, 4), (5, 9))
    r1 = split_int(rng, sp, (1, 6), (7, 13))
    r2 = r1 + split_int(rng, sp, (2, 5), (6, 11))
    b0, c0 = -a0 * (r1 + r2), a0 * r1 * r2
    disc = b0 * b0 - 4 * a0 * c0
    fld = (
        "field QuadraticRoots {\n  a0: 1;\n  b0: 1;\n  c0: 1;\n  r1: 1;\n  r2: 1;\n  disc: 1;\n"
        f"  regime: a0 > 0;\n  regime: disc > 0;\n  regime: abs(a0 - {a0}) < 1e-6;\n"
        f"  regime: abs(b0 - ({b0})) < 1e-6;\n  regime: abs(c0 - {c0}) < 1e-6;\n"
        "  regime: abs(r1 + r2 + b0 / a0) < 1e-5;\n  regime: abs(r1 * r2 - c0 / a0) < 1e-5;\n"
        "  regime: abs(disc - (b0^2 - 4 * a0 * c0)) < 1e-5;\n  assume: r2 > r1;\n}"
    )
    spec = (
        f"spec VietaSpec {{\n{fld}\n  system VietaBalance : QuadraticRoots {{\n"
        "    params: a0: 1, b0: 1, c0: 1, r1: 1, r2: 1, disc: 1;\n"
        "    eq: a0 * (r1 + r2) = -b0;\n    eq: a0 * r1 * r2 = c0;\n    eq: disc = b0^2 - 4 * a0 * c0;\n  }\n}"
    )
    ref = (
        f"implements VietaSpec;\n{fld}\n  system VietaBalance : QuadraticRoots {{\n    params:\n"
        f"      a0 = {a0}, b0 = {b0}, c0 = {c0}, r1 = {r1}, r2 = {r2}, disc = {disc};\n"
        "    eq: a0 * (r1 + r2) = -b0;\n    eq: a0 * r1 * r2 = c0;\n    eq: disc = b0^2 - 4 * a0 * c0;\n  }"
    )
    d1 = ref.replace(f"r1 = {r1}, r2 = {r2}", f"r1 = {r1 + 1}, r2 = {r2 + 1}")
    d2 = ref.replace("eq: a0 * r1 * r2 = c0;", "eq: a0 * r1 * r2 = 0;")
    prompt = f"Build Arche `field QuadraticRoots` and `system VietaBalance` for `spec VietaSpec` encoding {a0}*x^2 + ({b0})*x + {c0} = 0."
    return _mk("math_alg_vieta_system_model", "physical_model", sp, idx, 3, prompt, spec, ref,
               dummies=(d1, d2), params={"a0": a0, "b0": b0, "c0": c0})


def _fixed_point_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    alpha = split_uniform(rng, sp, (0.2, 0.45), (0.55, 0.85), decimals=2)
    beta = split_uniform(rng, sp, (2.0, 9.0), (11.0, 25.0), decimals=2)
    fld = (
        "field ContractionMap {\n  alpha: 1;\n  beta: 1;\n  x_star: 1;\n"
        "  regime: alpha > 0;\n  regime: alpha < 1;\n"
        f"  regime: abs(alpha - {fmt(alpha)}) < 1e-6;\n"
        f"  regime: abs(beta - {fmt(beta)}) < 1e-6;\n"
        "  regime: abs(x_star - (alpha * x_star + beta)) < 1e-5;\n"
        "  assume: alpha < 0.95;\n}"
    )
    spec = (
        f"spec ContractionSpec {{\n{fld}\n  system AffineFixedPoint : ContractionMap {{\n"
        "    params: alpha: 1, beta: 1, x_star: 1;\n    eq: x_star = alpha * x_star + beta;\n  }\n}"
    )
    ref = (
        f"implements ContractionSpec;\n{fld}\n  system AffineFixedPoint : ContractionMap {{\n    params:\n"
        f"      alpha = {fmt(alpha)}, beta = {fmt(beta)}, x_star = beta / (1 - alpha);\n"
        "    eq: x_star = alpha * x_star + beta;\n  }"
    )
    d1 = ref.replace("x_star = beta / (1 - alpha)", "x_star = beta")
    d2 = ref.replace("eq: x_star = alpha * x_star + beta;", "eq: x_star = beta;")
    prompt = f"Define Arche `field ContractionMap` and `system AffineFixedPoint` for `spec ContractionSpec` with alpha={fmt(alpha)} and beta={fmt(beta)}."
    return _mk("math_alg_fixed_point_model", "physical_model", sp, idx, 4, prompt, spec, ref,
               dummies=(d1, d2), params={"alpha": alpha, "beta": beta})


def _quad_disc_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (1, 9), (10, 22))
    m = split_int(rng, sp, (4, 10), (11, 20))
    pts = [(-float(m * a0), float(a0)), (-float((m + 2) * a0), float(2 * a0)), (-float((m + 1) * a0), float(-a0))]
    outs = [(-b + math.sqrt(b * b - 4 * a0 * c)) / (2 * a0) for b, c in pts]
    props = "\n".join(f"  property: abs(larger_root({fmt(b)}, {fmt(c)}) - {fmt(o, 9)}) < 1e-5;" for (b, c), o in zip(pts, outs))
    spec = f"spec QuadRootBugSpec {{\n  fn larger_root(b0: 1, c0: 1) -> 1;\n{props}\n}}"
    ref = f"implements QuadRootBugSpec;\nfn larger_root(b0: 1, c0: 1) -> 1 {{ (-b0 + sqrt(b0^2 - {4 * a0} * c0)) / {2 * a0} }}"
    starter = ref.replace(f"b0^2 - {4 * a0} * c0", f"b0^2 + {4 * a0} * c0")
    d1 = f"implements QuadRootBugSpec;\nfn larger_root(b0: 1, c0: 1) -> 1 {{ -b0 / {2 * a0} }}"
    prompt = f"Fix the discriminant sign defect in Arche `fn larger_root(b0: 1, c0: 1) -> 1` for `spec QuadRootBugSpec` (a0={a0}, probe scale m={m})."
    return _mk("math_alg_quad_disc_bug", "bug_repair", sp, idx, 2, prompt, spec, ref,
               starter=starter, entry="larger_root", inputs={"b0": pts[0][0], "c0": pts[0][1]}, expected=outs[0],
               dummies=(d1,), params={"a0": a0, "m": m})


def _complex_conj_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    w0 = split_int(rng, sp, (2, 12), (13, 28))
    u0 = split_int(rng, sp, (1, 6), (7, 15))
    zs = [complex(float(u0), 4.0), complex(1.0, -float(u0)), complex(-2.0, float(u0 + 2))]
    outs = [w0 * (z.real ** 2 + z.imag ** 2) for z in zs]
    props = "\n".join(f"  property: abs(weighted_mod_sq(complex({fmt(z.real)}, {fmt(z.imag)})) - {fmt(o)}) < 1e-6;" for z, o in zip(zs, outs))
    spec = f"spec HermNormSpec {{\n  fn weighted_mod_sq(z: complex<1>) -> 1;\n{props}\n}}"
    ref = f"implements HermNormSpec;\nfn weighted_mod_sq(z: complex<1>) -> 1 {{ {w0} * re(z * conj(z)) }}"
    starter = f"implements HermNormSpec;\nfn weighted_mod_sq(z: complex<1>) -> 1 {{ {w0} * re(z * z) }}"
    d1 = "implements HermNormSpec;\nfn weighted_mod_sq(z: complex<1>) -> 1 { 0 }"
    prompt = f"Repair the missing conjugation in Arche `fn weighted_mod_sq(z: complex<1>) -> 1` for `spec HermNormSpec` (w0={w0}, probe u0={u0})."
    return _mk("math_alg_complex_conj_bug", "bug_repair", sp, idx, 3, prompt, spec, ref,
               starter=starter, entry="weighted_mod_sq", inputs={"z": zs[0]}, expected=outs[0],
               dummies=(d1,), params={"w0": w0, "u0": u0})


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("math_alg_complete_square_derive", DOM, SUB, "derive_proof", 2, _complete_square_derive),
    make_family("math_alg_sophie_germain_derive", DOM, SUB, "derive_proof", 4, _sophie_germain_derive),
    make_family("math_alg_cube_factor_derive", DOM, SUB, "derive_proof", 3, _cube_factor_derive),
    make_family("math_alg_vieta_sum_sq_derive", DOM, SUB, "derive_proof", 3, _lagrange_2d_derive, eval_only=True),
    make_family("math_alg_complex_quad_fn", DOM, SUB, "fn_synthesis", 3, _complex_quad_fn),
    make_family("math_alg_horner_poly_fn", DOM, SUB, "fn_synthesis", 1, _horner_poly_fn),
    make_family("math_alg_poly_root_solver", DOM, SUB, "fn_synthesis", 5, _cubic_root_solver),
    make_family("math_alg_vieta_system_model", DOM, SUB, "physical_model", 3, _vieta_system_model),
    make_family("math_alg_fixed_point_model", DOM, SUB, "physical_model", 4, _fixed_point_model, eval_only=True),
    make_family("math_alg_quad_disc_bug", DOM, SUB, "bug_repair", 2, _quad_disc_bug),
    make_family("math_alg_complex_conj_bug", DOM, SUB, "bug_repair", 3, _complex_conj_bug, eval_only=True),
)
