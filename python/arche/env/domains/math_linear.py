"""Linear algebra vector, matrix, eigenvalue, and linear-solver task families for Arche's STEM RLVR curriculum.
Inputs: seeded `random.Random`, `Split`, instance index; outputs: `FAMILIES` (`tuple[TaskFamily, ...]`) of `SpecTask`s."""

from __future__ import annotations

import math
import random
from typing import Any

from arche.env.domains._helpers import fmt, make_family, make_task, split_int, split_uniform
from arche.env.task_types import Archetype, SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "mathematics", "linear_algebra"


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


def _det_scale_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    s0 = split_int(rng, sp, (2, 16), (17, 38))
    a11 = split_int(rng, sp, (2, 11), (12, 24))
    rhs = f"{s0 * s0} * (a11 * a22 - a12 * a21)"
    exp = float(s0 * s0 * (a11 * 4 - 2))
    spec = (
        f"spec DetScaleSpec {{\n  derive det2_scaled(a11: 1, a12: 1, a21: 1, a22: 1) -> 1\n    ensures: result == {rhs};\n"
        f"  property: abs(det2_scaled({a11}, 1, 2, 4) - {fmt(exp, 9)}) < 1e-5;\n}}"
    )
    ref = (
        f"implements DetScaleSpec;\nderive det2_scaled(a11: 1, a12: 1, a21: 1, a22: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step d = ({s0} * a11) * ({s0} * a22) - ({s0} * a12) * ({s0} * a21) by: definition;\n  step   = {rhs} by: algebra;\n  conclude d\n}}"
    )
    d1 = f"implements DetScaleSpec;\nderive det2_scaled(a11: 1, a12: 1, a21: 1, a22: 1) -> 1 {{\n  step d = {s0} * (a11 * a22 - a12 * a21) by: definition;\n  conclude d\n}}"
    d2 = f"implements DetScaleSpec;\nderive det2_scaled(a11: 1, a12: 1, a21: 1, a22: 1) -> 1 {{\n  step d = {rhs} by: definition;\n  conclude d\n}}"
    prompt = f"Write Arche `derive det2_scaled(a11: 1, a12: 1, a21: 1, a22: 1) -> 1` for `spec DetScaleSpec` proving det({s0}*A) == {s0 * s0}*det(A) (probe a11={a11})."
    return _mk("math_lin_det_scale_derive", "derive_proof", sp, idx, 2, prompt, spec, ref,
               entry="det2_scaled", inputs={"a11": float(a11), "a12": 1.0, "a21": 2.0, "a22": 4.0},
               expected=exp, dummies=(d1, d2), params={"s0": s0, "a11": a11})


def _char_poly_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    p_off = split_int(rng, sp, (2, 18), (20, 48))
    lp = split_int(rng, sp, (2, 11), (12, 25))
    rhs = f"lam^2 - (a11 + a22) * lam + (a11 * a22 - {p_off})"
    exp = float((5 - lp) * (3 - lp) - p_off)
    spec = (
        f"spec CharPolySpec {{\n  derive char_poly2(lam: 1, a11: 1, a22: 1) -> 1\n    ensures: result == {rhs};\n"
        f"  property: abs(char_poly2({lp}, 5, 3) - ({fmt(exp, 9)})) < 1e-5;\n}}"
    )
    ref = (
        f"implements CharPolySpec;\nderive char_poly2(lam: 1, a11: 1, a22: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step cp = (a11 - lam) * (a22 - lam) - {p_off} by: definition;\n  step    = {rhs} by: algebra;\n  conclude cp\n}}"
    )
    d1 = f"implements CharPolySpec;\nderive char_poly2(lam: 1, a11: 1, a22: 1) -> 1 {{\n  step cp = lam^2 + (a11 + a22) * lam + a11 * a22 - {p_off} by: definition;\n  conclude cp\n}}"
    d2 = f"implements CharPolySpec;\nderive char_poly2(lam: 1, a11: 1, a22: 1) -> 1 {{\n  step cp = {rhs} by: definition;\n  conclude cp\n}}"
    prompt = f"Construct Arche `derive char_poly2(lam: 1, a11: 1, a22: 1) -> 1` for `spec CharPolySpec` expanding 2x2 char poly (p_off={p_off}, probe lam={lp})."
    return _mk("math_lin_char_poly_derive", "derive_proof", sp, idx, 3, prompt, spec, ref,
               entry="char_poly2", inputs={"lam": float(lp), "a11": 5.0, "a22": 3.0},
               expected=exp, dummies=(d1, d2), params={"p_off": p_off, "lam_p": lp})


def _parallelogram_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    w0 = split_int(rng, sp, (2, 16), (17, 38))
    u1 = split_int(rng, sp, (1, 11), (12, 25))
    rhs = f"{2 * w0} * (u1^2 + u2^2 + v1^2 + v2^2)"
    exp = float(2 * w0 * (u1 * u1 + 4 + 9 + 1))
    spec = (
        f"spec ParallelogramSpec {{\n  derive para_law(u1: 1, u2: 1, v1: 1, v2: 1) -> 1\n    ensures: result == {rhs};\n"
        f"  property: abs(para_law({u1}, 2, 3, -1) - {fmt(exp, 9)}) < 1e-5;\n}}"
    )
    ref = (
        f"implements ParallelogramSpec;\nderive para_law(u1: 1, u2: 1, v1: 1, v2: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step s = {w0} * ((u1 + v1)^2 + (u2 + v2)^2 + (u1 - v1)^2 + (u2 - v2)^2) by: definition;\n  step   = {rhs} by: algebra;\n  conclude s\n}}"
    )
    d1 = f"implements ParallelogramSpec;\nderive para_law(u1: 1, u2: 1, v1: 1, v2: 1) -> 1 {{\n  step s = {w0} * (u1^2 + u2^2 + v1^2 + v2^2) by: definition;\n  conclude s\n}}"
    d2 = f"implements ParallelogramSpec;\nderive para_law(u1: 1, u2: 1, v1: 1, v2: 1) -> 1 {{\n  step s = {rhs} by: definition;\n  conclude s\n}}"
    prompt = f"Prove the scaled 2D parallelogram norm identity in Arche `derive para_law(u1: 1, u2: 1, v1: 1, v2: 1) -> 1` for `spec ParallelogramSpec` (w0={w0}, probe u1={u1})."
    return _mk("math_lin_parallelogram_derive", "derive_proof", sp, idx, 3, prompt, spec, ref,
               entry="para_law", inputs={"u1": float(u1), "u2": 2.0, "v1": 3.0, "v2": -1.0},
               expected=exp, dummies=(d1, d2), params={"w0": w0, "u1": u1})


def _solve2x2_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a11 = split_int(rng, sp, (3, 7), (8, 14))
    a12 = split_int(rng, sp, (1, 3), (4, 6))
    a21 = split_int(rng, sp, (1, 2), (3, 5))
    a22 = a11 + split_int(rng, sp, (2, 5), (6, 10))
    xs = [[1.0, 2.0], [3.0, -1.0], [-2.0, 4.0]]
    bs = [[a11 * x[0] + a12 * x[1], a21 * x[0] + a22 * x[1]] for x in xs]
    props = "\n".join(
        f"  property: norm(solve_sys([{fmt(b[0])}, {fmt(b[1])}]) - [{fmt(x[0])}, {fmt(x[1])}]) < 1e-6;"
        for x, b in zip(xs, bs)
    )
    spec = f"spec Solve2x2Spec {{\n  fn solve_sys(rhs: vec2<1>) -> vec2<1>;\n{props}\n}}"
    ref = f"implements Solve2x2Spec;\nfn solve_sys(rhs: vec2<1>) -> vec2<1> {{ linear_solve([[{a11}, {a12}], [{a21}, {a22}]], rhs) }}"
    d1 = "implements Solve2x2Spec;\nfn solve_sys(rhs: vec2<1>) -> vec2<1> { rhs }"
    d2 = "implements Solve2x2Spec;\nfn solve_sys(rhs: vec2<1>) -> vec2<1> { [0, 0] }"
    prompt = f"Synthesize Arche `fn solve_sys(rhs: vec2<1>) -> vec2<1>` via `linear_solve` for `spec Solve2x2Spec` with matrix [[{a11}, {a12}], [{a21}, {a22}]]."
    return _mk("math_lin_solve2x2_fn", "fn_synthesis", sp, idx, 3, prompt, spec, ref,
               entry="solve_sys", inputs={"rhs": bs[0]}, expected=xs[0], dummies=(d1, d2),
               params={"a11": a11, "a12": a12, "a21": a21, "a22": a22})


def _vec2_proj_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    # Strictly disjoint slopes: vy/vx < 1 in train (vx in 11..24, vy in 1..10) vs vy/vx > 1 in eval (vx in 1..10, vy in 16..30).
    vx = split_int(rng, sp, (11, 24), (1, 10))
    vy = split_int(rng, sp, (1, 10), (16, 30))
    v_sq = vx * vx + vy * vy
    us = [[3.0, 1.0], [-2.0, 4.0], [5.0, -3.0]]
    ps = [[((u[0] * vx + u[1] * vy) / v_sq) * vx, ((u[0] * vx + u[1] * vy) / v_sq) * vy] for u in us]
    props = "\n".join(
        f"  property: norm(proj_dir([{fmt(u[0])}, {fmt(u[1])}]) - [{fmt(p[0], 9)}, {fmt(p[1], 9)}]) < 1e-6;"
        for u, p in zip(us, ps)
    )
    spec = f"spec ProjVec2Spec {{\n  fn proj_dir(u: vec2<1>) -> vec2<1>;\n{props}\n}}"
    ref = f"implements ProjVec2Spec;\nfn proj_dir(u: vec2<1>) -> vec2<1> {{ let v0 = [{vx}, {vy}]; (dot(u, v0) / dot(v0, v0)) * v0 }}"
    d1 = "implements ProjVec2Spec;\nfn proj_dir(u: vec2<1>) -> vec2<1> { u }"
    d2 = f"implements ProjVec2Spec;\nfn proj_dir(u: vec2<1>) -> vec2<1> {{ [{vx}, {vy}] }}"
    prompt = f"Implement Arche `fn proj_dir(u: vec2<1>) -> vec2<1>` for `spec ProjVec2Spec` projecting u orthogonally onto [{vx}, {vy}]."
    return _mk("math_lin_vec2_proj_fn", "fn_synthesis", sp, idx, 3, prompt, spec, ref,
               entry="proj_dir", inputs={"u": us[0]}, expected=ps[0], dummies=(d1, d2),
               params={"vx": vx, "vy": vy})


def _vec3_cross_area_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    scale = split_uniform(rng, sp, (1.5, 5.0), (6.5, 14.0), decimals=2)
    pairs = [([1.0, 2.0, 0.0], [3.0, -1.0, 2.0]), ([2.0, 0.0, 1.0], [0.0, 3.0, 1.0]), ([1.0, 1.0, 1.0], [2.0, -1.0, 3.0])]
    def _area(u: list[float], v: list[float]) -> float:
        cx, cy, cz = u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]
        return 0.5 * scale * math.sqrt(cx * cx + cy * cy + cz * cz)
    outs = [_area(u, v) for u, v in pairs]
    props = "\n".join(
        f"  property: abs(tri_area([{fmt(u[0])}, {fmt(u[1])}, {fmt(u[2])}], [{fmt(v[0])}, {fmt(v[1])}, {fmt(v[2])}]) - {fmt(o, 9)}) < 1e-5;"
        for (u, v), o in zip(pairs, outs)
    )
    spec = f"spec TriAreaSpec {{\n  fn tri_area(u: vec3<1>, v: vec3<1>) -> 1;\n{props}\n}}"
    ref = f"implements TriAreaSpec;\nfn tri_area(u: vec3<1>, v: vec3<1>) -> 1 {{ 0.5 * {fmt(scale)} * norm(cross(u, v)) }}"
    d1 = f"implements TriAreaSpec;\nfn tri_area(u: vec3<1>, v: vec3<1>) -> 1 {{ {fmt(scale)} * norm(cross(u, v)) }}"
    d2 = "implements TriAreaSpec;\nfn tri_area(u: vec3<1>, v: vec3<1>) -> 1 { dot(u, v) }"
    prompt = f"Synthesize Arche `fn tri_area(u: vec3<1>, v: vec3<1>) -> 1` for `spec TriAreaSpec` computing 0.5 * {fmt(scale)} * ||u x v||."
    return _mk("math_lin_vec3_cross_area_fn", "fn_synthesis", sp, idx, 3, prompt, spec, ref,
               entry="tri_area", inputs={"u": pairs[0][0], "v": pairs[0][1]}, expected=outs[0], dummies=(d1, d2),
               params={"scale": scale})


def _mat2_quadform_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    bias = split_uniform(rng, sp, (1.0, 7.0), (9.0, 21.0), decimals=2)
    cases = [
        ([[2.0, 1.0], [1.0, 3.0]], [1.0, 2.0]),
        ([[4.0, -1.0], [2.0, 1.0]], [2.0, -1.0]),
        ([[1.0, 3.0], [0.0, 2.0]], [-1.0, 3.0]),
    ]
    outs = [v[0] * (m[0][0] * v[0] + m[0][1] * v[1]) + v[1] * (m[1][0] * v[0] + m[1][1] * v[1]) + bias for m, v in cases]
    props = "\n".join(
        f"  property: abs(quad_form([[{fmt(m[0][0])}, {fmt(m[0][1])}], [{fmt(m[1][0])}, {fmt(m[1][1])}]], [{fmt(v[0])}, {fmt(v[1])}]) - {fmt(o, 8)}) < 1e-6;"
        for (m, v), o in zip(cases, outs)
    )
    spec = f"spec QuadFormSpec {{\n  fn quad_form(M: mat2<1>, v: vec2<1>) -> 1;\n{props}\n}}"
    ref = (
        "implements QuadFormSpec;\nfn quad_form(M: mat2<1>, v: vec2<1>) -> 1 {\n"
        f"  let mv = [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];\n  dot(v, mv) + {fmt(bias)}\n}}"
    )
    d1 = "implements QuadFormSpec;\nfn quad_form(M: mat2<1>, v: vec2<1>) -> 1 { dot(v, v) }"
    d2 = f"implements QuadFormSpec;\nfn quad_form(M: mat2<1>, v: vec2<1>) -> 1 {{ {fmt(bias)} }}"
    prompt = f"Write Arche `fn quad_form(M: mat2<1>, v: vec2<1>) -> 1` for `spec QuadFormSpec` evaluating v^T M v + {fmt(bias)}."
    return _mk("math_lin_mat2_quadform_fn", "fn_synthesis", sp, idx, 3, prompt, spec, ref,
               entry="quad_form", inputs={"M": cases[0][0], "v": cases[0][1]}, expected=outs[0], dummies=(d1, d2),
               params={"bias": bias})


def _eigen_trace_det_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    l2 = split_uniform(rng, sp, (1.0, 4.0), (5.0, 12.0), decimals=2)
    l1 = round(l2 + split_uniform(rng, sp, (1.5, 5.0), (6.0, 15.0), decimals=2), 2)
    fld = (
        "field SymEigen2 {\n  lam1: 1;\n  lam2: 1;\n  tr_m: 1;\n  det_m: 1;\n  cond_num: 1;\n"
        "  regime: lam1 > 0;\n  regime: lam2 > 0;\n  regime: lam1 > lam2;\n"
        f"  regime: abs(lam1 - {fmt(l1)}) < 1e-6;\n  regime: abs(lam2 - {fmt(l2)}) < 1e-6;\n"
        "  regime: abs(tr_m - (lam1 + lam2)) < 1e-5;\n  regime: abs(det_m - lam1 * lam2) < 1e-5;\n"
        "  regime: abs(cond_num * lam2 - lam1) < 1e-5;\n  assume: cond_num < 100;\n}"
    )
    spec = (
        f"spec EigenInvSpec {{\n{fld}\n  system EigenBalance : SymEigen2 {{\n"
        "    params: lam1: 1, lam2: 1, tr_m: 1, det_m: 1, cond_num: 1;\n"
        "    eq: tr_m = lam1 + lam2;\n    eq: det_m = lam1 * lam2;\n    eq: cond_num * lam2 = lam1;\n  }\n}"
    )
    ref = (
        f"implements EigenInvSpec;\n{fld}\n  system EigenBalance : SymEigen2 {{\n    params:\n"
        f"      lam1 = {fmt(l1)}, lam2 = {fmt(l2)}, tr_m = lam1 + lam2, det_m = lam1 * lam2, cond_num = lam1 / lam2;\n"
        "    eq: tr_m = lam1 + lam2;\n    eq: det_m = lam1 * lam2;\n    eq: cond_num * lam2 = lam1;\n  }"
    )
    d1 = ref.replace("det_m = lam1 * lam2,", "det_m = lam1 + lam2,")
    d2 = ref.replace("eq: det_m = lam1 * lam2;", "eq: det_m = lam1 + lam2;")
    prompt = f"Construct Arche `field SymEigen2` and `system EigenBalance` for `spec EigenInvSpec` with eigenvalues lam1={fmt(l1)}, lam2={fmt(l2)}."
    return _mk("math_lin_eigen_trace_det_model", "physical_model", sp, idx, 3, prompt, spec, ref,
               dummies=(d1, d2), params={"lam1": l1, "lam2": l2})


def _markov_eigen_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a_out = split_uniform(rng, sp, (0.1, 0.35), (0.4, 0.75), decimals=2)
    b_in = split_uniform(rng, sp, (0.15, 0.4), (0.45, 0.8), decimals=2)
    fld = (
        "field Stochastic2x2 {\n  a_out: 1;\n  b_in: 1;\n  v0: 1;\n  v1: 1;\n  lam2: 1;\n"
        "  regime: a_out > 0;\n  regime: a_out < 1;\n  regime: b_in > 0;\n  regime: b_in < 1;\n"
        f"  regime: abs(a_out - {fmt(a_out)}) < 1e-6;\n  regime: abs(b_in - {fmt(b_in)}) < 1e-6;\n"
        "  regime: abs(v0 + v1 - 1) < 1e-5;\n  regime: abs(v0 * a_out - v1 * b_in) < 1e-5;\n"
        "  regime: abs(lam2 - (1 - a_out - b_in)) < 1e-5;\n  assume: abs(lam2) < 1;\n}"
    )
    spec = (
        f"spec StochEigenSpec {{\n{fld}\n  system SteadyEigenvector : Stochastic2x2 {{\n"
        "    params: a_out: 1, b_in: 1, v0: 1, v1: 1, lam2: 1;\n"
        "    eq: v0 + v1 = 1;\n    eq: v0 * a_out = v1 * b_in;\n    eq: lam2 = 1 - a_out - b_in;\n  }\n}"
    )
    ref = (
        f"implements StochEigenSpec;\n{fld}\n  system SteadyEigenvector : Stochastic2x2 {{\n    params:\n"
        f"      a_out = {fmt(a_out)}, b_in = {fmt(b_in)}, v0 = b_in / (a_out + b_in), v1 = a_out / (a_out + b_in), lam2 = 1 - a_out - b_in;\n"
        "    eq: v0 + v1 = 1;\n    eq: v0 * a_out = v1 * b_in;\n    eq: lam2 = 1 - a_out - b_in;\n  }"
    )
    d1 = ref.replace("v0 = b_in / (a_out + b_in), v1 = a_out / (a_out + b_in)", "v0 = 0.2, v1 = 0.8")
    d2 = ref.replace("eq: v0 * a_out = v1 * b_in;", "eq: v0 = v1;")
    prompt = f"Define Arche `field Stochastic2x2` and `system SteadyEigenvector` for `spec StochEigenSpec` with transition rates a_out={fmt(a_out)}, b_in={fmt(b_in)}."
    return _mk("math_lin_markov_eigen_model", "physical_model", sp, idx, 4, prompt, spec, ref,
               dummies=(d1, d2), params={"a_out": a_out, "b_in": b_in})


def _det2_sign_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    s0 = split_int(rng, sp, (2, 14), (15, 36))
    m0 = split_int(rng, sp, (2, 8), (9, 19))
    mats = [[[float(m0), 2.0], [1.0, 4.0]], [[5.0, float(m0)], [2.0, 2.0]], [[1.0, 4.0], [2.0, float(m0)]]]
    outs = [s0 * (m[0][0] * m[1][1] - m[0][1] * m[1][0]) for m in mats]
    props = "\n".join(
        f"  property: abs(det_scaled([[{fmt(m[0][0])}, {fmt(m[0][1])}], [{fmt(m[1][0])}, {fmt(m[1][1])}]]) - ({fmt(o)})) < 1e-6;"
        for m, o in zip(mats, outs)
    )
    spec = f"spec DetSignSpec {{\n  fn det_scaled(M: mat2<1>) -> 1;\n{props}\n}}"
    ref = f"implements DetSignSpec;\nfn det_scaled(M: mat2<1>) -> 1 {{ {s0} * (M[0][0] * M[1][1] - M[0][1] * M[1][0]) }}"
    starter = ref.replace(" - ", " + ")
    d1 = "implements DetSignSpec;\nfn det_scaled(M: mat2<1>) -> 1 { M[0][0] + M[1][1] }"
    prompt = f"Repair the off-diagonal sign error in Arche `fn det_scaled(M: mat2<1>) -> 1` for `spec DetSignSpec` (scale s0={s0}, probe m0={m0})."
    return _mk("math_lin_det2_sign_bug", "bug_repair", sp, idx, 2, prompt, spec, ref,
               starter=starter, entry="det_scaled", inputs={"M": mats[0]}, expected=outs[0],
               dummies=(d1,), params={"s0": s0, "m0": m0})


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("math_lin_det_scale_derive", DOM, SUB, "derive_proof", 2, _det_scale_derive),
    make_family("math_lin_char_poly_derive", DOM, SUB, "derive_proof", 3, _char_poly_derive),
    make_family("math_lin_parallelogram_derive", DOM, SUB, "derive_proof", 3, _parallelogram_derive),
    make_family("math_lin_solve2x2_fn", DOM, SUB, "fn_synthesis", 3, _solve2x2_fn),
    make_family("math_lin_vec2_proj_fn", DOM, SUB, "fn_synthesis", 3, _vec2_proj_fn),
    make_family("math_lin_vec3_cross_area_fn", DOM, SUB, "fn_synthesis", 3, _vec3_cross_area_fn),
    make_family("math_lin_mat2_quadform_fn", DOM, SUB, "fn_synthesis", 3, _mat2_quadform_fn),
    make_family("math_lin_eigen_trace_det_model", DOM, SUB, "physical_model", 3, _eigen_trace_det_model),
    make_family("math_lin_markov_eigen_model", DOM, SUB, "physical_model", 4, _markov_eigen_model, eval_only=True),
    make_family("math_lin_det2_sign_bug", DOM, SUB, "bug_repair", 2, _det2_sign_bug, eval_only=True),
)
