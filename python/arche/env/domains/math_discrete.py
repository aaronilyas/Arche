"""Discrete mathematics and number-theory task families for Arche's multi-domain STEM RLVR curriculum.
Inputs: seeded `random.Random`, `Split`, instance index; outputs: `FAMILIES` (`tuple[TaskFamily, ...]`) of `SpecTask`s."""

from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from arche.env.domains._helpers import fmt, make_family, make_task, split_int, split_uniform
from arche.env.task_types import Archetype, SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "mathematics", "discrete_number_theory"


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


def _euclid_gcd(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    k = split_int(rng, sp, (2, 22), (25, 65))
    c1 = split_int(rng, sp, (5, 11), (12, 21))
    a1, b1 = c1 * k, (c1 - 2) * k
    a2, b2 = 5 * k + 7, 3 * k + 7
    a3, b3 = 9 * k, 15 * k
    g1, g2, g3 = math.gcd(a1, b1), math.gcd(a2, b2), math.gcd(a3, b3)
    spec = (
        "spec EuclidGcdSpec {\n  fn gcd_pair(a: int, b: int) -> int;\n"
        f"  property: gcd_pair({a1}, {b1}) == {g1};\n"
        f"  property: gcd_pair({a2}, {b2}) == {g2};\n"
        f"  property: gcd_pair({a3}, {b3}) == {g3};\n}}"
    )
    ref = (
        "implements EuclidGcdSpec;\nfn gcd_pair(a: int, b: int) -> int {\n"
        "  let mut x = abs(a);\n  let mut y = abs(b);\n"
        "  while y != 0 { let rem = x % y; x = y; y = rem; }\n  x\n}"
    )
    d1 = "implements EuclidGcdSpec;\nfn gcd_pair(a: int, b: int) -> int { a }"
    d2 = f"implements EuclidGcdSpec;\nfn gcd_pair(a: int, b: int) -> int {{ {g1} }}"
    prompt = f"Implement Arche `fn gcd_pair(a: int, b: int) -> int` for `spec EuclidGcdSpec` using a `while` loop; anchor scale k={k} with checks ({a1},{b1})->{g1}, ({a2},{b2})->{g2}, ({a3},{b3})->{g3}."
    return _mk("math_disc_euclid_gcd", "fn_synthesis", sp, idx, 1, prompt, spec, ref,
               entry="gcd_pair", inputs={"a": a2, "b": b2}, expected=g2, dummies=(d1, d2),
               params={"k": k, "c1": c1, "a1": a1, "b1": b1})


def _mod_exp(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    mod = split_int(rng, sp, (17, 61), (67, 131))
    b1 = split_int(rng, sp, (2, 9), (10, 19))
    e1, e2, e3 = 5, 9, 13
    r1, r2, r3 = pow(b1, e1, mod), pow(b1 + 2, e2, mod), pow(b1 + 3, e3, mod)
    spec = (
        "spec ModExpSpec {\n  fn pow_mod(base: int, exp_n: int) -> int;\n"
        f"  property: pow_mod({b1}, {e1}) == {r1};\n"
        f"  property: pow_mod({b1 + 2}, {e2}) == {r2};\n"
        f"  property: pow_mod({b1 + 3}, {e3}) == {r3};\n}}"
    )
    ref = (
        "implements ModExpSpec;\nfn pow_mod(base: int, exp_n: int) -> int {\n"
        f"  let mut acc: int = 1;\n  let mut cur = ((base % {mod}) + {mod}) % {mod};\n"
        f"  let mut n = exp_n;\n  while n > 0 {{ if n % 2 == 1 {{ acc = (acc * cur) % {mod}; }} cur = (cur * cur) % {mod}; n = n / 2; }}\n  acc\n}}"
    )
    d1 = f"implements ModExpSpec;\nfn pow_mod(base: int, exp_n: int) -> int {{ (base * exp_n) % {mod} }}"
    d2 = f"implements ModExpSpec;\nfn pow_mod(base: int, exp_n: int) -> int {{ {r1} }}"
    prompt = f"Synthesize Arche `fn pow_mod(base: int, exp_n: int) -> int` satisfying `spec ModExpSpec` to compute base^exp_n mod {mod} (base seed={b1})."
    return _mk("math_disc_mod_exp", "fn_synthesis", sp, idx, 3, prompt, spec, ref,
               entry="pow_mod", inputs={"base": b1 + 2, "exp_n": e2}, expected=r2, dummies=(d1, d2),
               params={"mod": mod, "b1": b1})


def _rat_harmonic(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    # Train: p/q < 1 (p in 1..6, q in 7..17); eval: p/q > 1 (p in 9..21, q in 3..6) -> disjoint exact Fractions.
    p = split_int(rng, sp, (1, 6), (9, 21))
    q = split_int(rng, sp, (7, 17), (3, 6))
    r = split_int(rng, sp, (1, 6), (7, 15))
    s = split_int(rng, sp, (7, 15), (17, 31))
    w1, w2 = Fraction(p, q), Fraction(r, s)
    pts = [(Fraction(1, 2), Fraction(1, 3)), (Fraction(2, 5), Fraction(3, 4)), (Fraction(3, 7), Fraction(5, 6))]
    outs = [w1 * x + w2 * y for x, y in pts]
    props = "\n".join(
        f"  property: rat_mix(rat({x.numerator}, {x.denominator}), rat({y.numerator}, {y.denominator})) == rat({o.numerator}, {o.denominator});"
        for (x, y), o in zip(pts, outs)
    )
    spec = f"spec RatMixSpec {{\n  fn rat_mix(x: rat, y: rat) -> rat;\n{props}\n}}"
    ref = f"implements RatMixSpec;\nfn rat_mix(x: rat, y: rat) -> rat {{ rat({p}, {q}) * x + rat({r}, {s}) * y }}"
    d1 = "implements RatMixSpec;\nfn rat_mix(x: rat, y: rat) -> rat { x + y }"
    d2 = f"implements RatMixSpec;\nfn rat_mix(x: rat, y: rat) -> rat {{ rat({p}, {q}) * x - rat({r}, {s}) * y }}"
    prompt = f"Write Arche `fn rat_mix(x: rat, y: rat) -> rat` for `spec RatMixSpec` computing exact rational combination ({p}/{q})*x + ({r}/{s})*y."
    return _mk("math_disc_rat_harmonic", "fn_synthesis", sp, idx, 2, prompt, spec, ref,
               entry="rat_mix", inputs={"x": pts[1][0], "y": pts[1][1]}, expected=outs[1], dummies=(d1, d2),
               params={"p": p, "q": q, "r": r, "s": s})


def _list_filtered_sum(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    d = split_int(rng, sp, (2, 7), (8, 19))
    k = split_int(rng, sp, (1, 8), (9, 20))
    xs1 = [k * d, d + 1, (k + 1) * d, 3 * d - 1, (k + 3) * d]
    xs2 = [1, 2, (k + 2) * d, (k + 4) * d, 5 * d + 2]
    xs3 = [d - 1, (k + 5) * d, 2 * d + 1, (k + 6) * d]
    s1, s2, s3 = (sum(v for v in xs if v % d == 0) for xs in (xs1, xs2, xs3))
    spec = f"spec DivSumSpec {{\n  fn sum_mult(xs: List<int>) -> int;\n  property: sum_mult({xs1}) == {s1};\n  property: sum_mult({xs2}) == {s2};\n  property: sum_mult({xs3}) == {s3};\n}}"
    ref = f"implements DivSumSpec;\nfn sum_mult(xs: List<int>) -> int {{\n  let mut acc: int = 0;\n  for v in xs {{ if v % {d} == 0 {{ acc += v; }} }}\n  acc\n}}"
    d1 = "implements DivSumSpec;\nfn sum_mult(xs: List<int>) -> int { sum(xs) }"
    d2 = f"implements DivSumSpec;\nfn sum_mult(xs: List<int>) -> int {{ {s1} }}"
    prompt = f"Synthesize Arche `fn sum_mult(xs: List<int>) -> int` for `spec DivSumSpec` summing all list entries divisible by {d} (scale k={k})."
    return _mk("math_disc_list_filtered_sum", "fn_synthesis", sp, idx, 2, prompt, spec, ref,
               entry="sum_mult", inputs={"xs": xs2}, expected=s2, dummies=(d1, d2), params={"d": d, "k": k, "xs1_sum": s1})


def _arith_sum_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (1, 15), (16, 40))
    d = split_int(rng, sp, (2, 12), (13, 30))
    rhs = f"n * ({2 * a0} + {d} * (n - 1)) / 2"
    spec = f"spec ArithSumSpec {{\n  derive arith_sum(n: 1) -> 1\n    ensures: result == {rhs};\n}}"
    ref = (
        f"implements ArithSumSpec;\nderive arith_sum(n: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step s = {a0} * n + {d} * n * (n - 1) / 2 by: definition;\n"
        f"  step   = {rhs} by: algebra;\n  conclude s\n}}"
    )
    d1 = f"implements ArithSumSpec;\nderive arith_sum(n: 1) -> 1\n  ensures: result == {rhs}\n{{\n  step s = {a0} * n + {d} * n * n / 2 by: definition;\n  conclude s\n}}"
    d2 = f"implements ArithSumSpec;\nderive arith_sum(n: 1) -> 1 {{\n  step s = {rhs} by: definition;\n  conclude s\n}}"
    n_test = 6.0
    exp_val = n_test * (2 * a0 + d * (n_test - 1)) / 2.0
    prompt = f"Write Arche `derive arith_sum(n: 1) -> 1` for `spec ArithSumSpec` proving the arithmetic sum with initial term a0={a0} and step d={d}."
    return _mk("math_disc_arith_sum_derive", "derive_proof", sp, idx, 2, prompt, spec, ref,
               entry="arith_sum", inputs={"n": n_test}, expected=exp_val, dummies=(d1, d2),
               params={"a0": a0, "d": d})


def _sq_diff_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    s = split_int(rng, sp, (2, 18), (20, 48))
    kp = split_int(rng, sp, (2, 14), (15, 34))
    rhs = f"{2 * s} * k + {s * s}"
    exp = float(2 * s * kp + s * s)
    spec = (
        f"spec SqShiftSpec {{\n  derive sq_shift(k: 1) -> 1\n    ensures: result == {rhs};\n"
        f"  property: abs(sq_shift({kp}) - {fmt(exp, 9)}) < 1e-5;\n}}"
    )
    ref = (
        f"implements SqShiftSpec;\nderive sq_shift(k: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step d = (k + {s})^2 - k^2 by: definition;\n  step   = {rhs} by: algebra;\n  conclude d\n}}"
    )
    d1 = f"implements SqShiftSpec;\nderive sq_shift(k: 1) -> 1 {{\n  step d = {s} * k + {s * s} by: definition;\n  conclude d\n}}"
    d2 = f"implements SqShiftSpec;\nderive sq_shift(k: 1) -> 1 {{\n  step d = {rhs} by: definition;\n  conclude d\n}}"
    prompt = f"Complete Arche `derive sq_shift(k: 1) -> 1` for `spec SqShiftSpec` proving (k + {s})^2 - k^2 == {rhs} (probe k={kp})."
    return _mk("math_disc_sum_squares_diff_derive", "derive_proof", sp, idx, 3, prompt, spec, ref,
               entry="sq_shift", inputs={"k": float(kp)}, expected=exp, dummies=(d1, d2),
               params={"shift": s, "kp": kp})


def _telescoping_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a = split_int(rng, sp, (2, 14), (15, 35))
    xp = split_int(rng, sp, (2, 12), (13, 28))
    rhs = f"1 / x - 1 / (x + {a})"
    exp = 1.0 / xp - 1.0 / (xp + a)
    spec = (
        f"spec TelescopeSpec {{\n  derive partial_step(x: 1) -> 1\n"
        f"    requires: x > 0\n    ensures: result == {rhs};\n"
        f"  property: abs(partial_step({xp}) - {fmt(exp, 9)}) < 1e-6;\n}}"
    )
    ref = (
        f"implements TelescopeSpec;\nderive partial_step(x: 1) -> 1\n  requires: x > 0\n  ensures: result == {rhs}\n{{\n"
        f"  step frac = {a} / (x * (x + {a})) by: definition;\n  step      = {rhs} by: algebra;\n  conclude frac\n}}"
    )
    d1 = f"implements TelescopeSpec;\nderive partial_step(x: 1) -> 1\n  requires: x > 0 {{\n  step frac = 1 / x + 1 / (x + {a}) by: definition;\n  conclude frac\n}}"
    d2 = f"implements TelescopeSpec;\nderive partial_step(x: 1) -> 1\n  requires: x > 0 {{\n  step frac = {rhs} by: definition;\n  conclude frac\n}}"
    prompt = f"Prove partial-fraction telescoping step in Arche `derive partial_step(x: 1) -> 1` for `spec TelescopeSpec` (shift a={a}, probe x={xp})."
    return _mk("math_disc_telescoping_rat_derive", "derive_proof", sp, idx, 4, prompt, spec, ref,
               entry="partial_step", inputs={"x": float(xp)}, expected=exp, dummies=(d1, d2),
               params={"a": a, "xp": xp})


def _geom_series_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_uniform(rng, sp, (1.5, 8.0), (9.5, 22.0), decimals=2)
    r0 = split_uniform(rng, sp, (0.15, 0.45), (0.55, 0.85), decimals=2)
    fld = (
        "field GeomSeriesModel {\n  a0: 1;\n  r_ratio: 1;\n  limit_sum: 1;\n  tail3: 1;\n"
        "  regime: a0 > 0;\n  regime: r_ratio > 0;\n  regime: r_ratio < 1;\n"
        f"  regime: abs(a0 - {fmt(a0)}) < 1e-6;\n"
        f"  regime: abs(r_ratio - {fmt(r0)}) < 1e-6;\n"
        "  regime: abs(limit_sum * (1 - r_ratio) - a0) < 1e-5;\n"
        "  regime: abs(tail3 - limit_sum * r_ratio^3) < 1e-5;\n"
        "  assume: r_ratio < 0.95;\n}"
    )
    spec = (
        f"spec GeomSeriesSpec {{\n{fld}\n"
        "  system ConvergentSeries : GeomSeriesModel {\n"
        "    params: a0: 1, r_ratio: 1, limit_sum: 1, tail3: 1;\n"
        "    eq: limit_sum * (1 - r_ratio) = a0;\n    eq: tail3 = limit_sum * r_ratio^3;\n  }\n}"
    )
    ref = (
        f"implements GeomSeriesSpec;\n{fld}\n"
        "system ConvergentSeries : GeomSeriesModel {\n  params:\n"
        f"    a0 = {fmt(a0)},\n    r_ratio = {fmt(r0)},\n    limit_sum = a0 / (1 - r_ratio),\n    tail3 = limit_sum * r_ratio^3;\n"
        "  eq: limit_sum * (1 - r_ratio) = a0;\n  eq: tail3 = limit_sum * r_ratio^3;\n}"
    )
    d1 = ref.replace("limit_sum = a0 / (1 - r_ratio)", "limit_sum = a0 * (1 + r_ratio)")
    d2 = ref.replace("eq: tail3 = limit_sum * r_ratio^3;", "eq: tail3 = 0;")
    prompt = f"Construct Arche `field GeomSeriesModel` and `system ConvergentSeries` for `spec GeomSeriesSpec` with a0={fmt(a0)} and ratio r_ratio={fmt(r0)}."
    return _mk("math_disc_geom_series_model", "physical_model", sp, idx, 3, prompt, spec, ref,
               dummies=(d1, d2), params={"a0": a0, "r_ratio": r0})


def _sum_sq_loop_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    w = split_int(rng, sp, (2, 14), (16, 36))
    n0 = split_int(rng, sp, (3, 9), (10, 18))
    ns = (n0, n0 + 2, n0 + 4)
    ys = [w * sum(i * i for i in range(1, n + 1)) for n in ns]
    spec = f"spec SumSqSpec {{\n  fn scaled_sq_sum(n: int) -> int;\n  property: scaled_sq_sum({ns[0]}) == {ys[0]};\n  property: scaled_sq_sum({ns[1]}) == {ys[1]};\n  property: scaled_sq_sum({ns[2]}) == {ys[2]};\n}}"
    ref = f"implements SumSqSpec;\nfn scaled_sq_sum(n: int) -> int {{\n  let mut acc: int = 0;\n  let mut i: int = 1;\n  while i <= n {{ acc += i * i; i += 1; }}\n  {w} * acc\n}}"
    starter = ref.replace("while i <= n", "while i < n")
    d1 = f"implements SumSqSpec;\nfn scaled_sq_sum(n: int) -> int {{ {w} * n * n }}"
    prompt = f"Repair the off-by-one loop bound in Arche `fn scaled_sq_sum(n: int) -> int` for `spec SumSqSpec` (scale w={w}, probes {ns})."
    return _mk("math_disc_factorial_bug", "bug_repair", sp, idx, 2, prompt, spec, ref,
               starter=starter, entry="scaled_sq_sum", inputs={"n": ns[1]}, expected=ys[1],
               dummies=(d1,), params={"w": w, "n0": n0})


def _binomial_step_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    m = split_int(rng, sp, (2, 18), (20, 45))
    xp = split_int(rng, sp, (2, 12), (13, 28))
    exp = float(4 * m * xp)
    spec = (
        f"spec CrossTermSpec {{\n  derive cross_diff(x: 1) -> 1\n    ensures: result == {4 * m} * x;\n"
        f"  property: abs(cross_diff({xp}) - {fmt(exp, 9)}) < 1e-5;\n}}"
    )
    ref = (
        f"implements CrossTermSpec;\nderive cross_diff(x: 1) -> 1\n  ensures: result == {4 * m} * x\n{{\n"
        f"  step d = (x + {m})^2 - (x - {m})^2 by: definition;\n  step   = {4 * m} * x by: algebra;\n  conclude d\n}}"
    )
    starter = (
        f"implements CrossTermSpec;\nderive cross_diff(x: 1) -> 1\n  ensures: result == {4 * m} * x\n{{\n"
        f"  step d = (x + {m})^2 - (x - {m})^2 by: definition;\n  step   = {2 * m} * x by: algebra;\n  conclude d\n}}"
    )
    d1 = f"implements CrossTermSpec;\nderive cross_diff(x: 1) -> 1 {{\n  step d = {4 * m} * x by: definition;\n  conclude d\n}}"
    prompt = f"Repair the dropped factor in Arche `derive cross_diff(x: 1) -> 1` for `spec CrossTermSpec` (m={m}, probe x={xp})."
    return _mk("math_disc_binomial_step_bug", "bug_repair", sp, idx, 3, prompt, spec, ref,
               starter=starter, entry="cross_diff", inputs={"x": float(xp)}, expected=exp,
               dummies=(d1,), params={"m": m, "xp": xp})


def _divisibility_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    d = split_int(rng, sp, (3, 12), (13, 28))
    k = split_int(rng, sp, (3, 11), (12, 24))
    ns = (k * d, (k + 1) * d + 2, (k + 3) * d - 1)
    ys = [n // d for n in ns]
    spec = f"spec CountMultSpec {{\n  fn count_div(n: int) -> int;\n  property: count_div({ns[0]}) == {ys[0]};\n  property: count_div({ns[1]}) == {ys[1]};\n  property: count_div({ns[2]}) == {ys[2]};\n}}"
    ref = f"implements CountMultSpec;\nfn count_div(n: int) -> int {{\n  let mut cnt: int = 0;\n  let mut i: int = 1;\n  while i <= n {{ if i % {d} == 0 {{ cnt += 1; }} i += 1; }}\n  cnt\n}}"
    starter = ref.replace(f"i % {d} == 0", f"i % {d} == 1")
    d1 = "implements CountMultSpec;\nfn count_div(n: int) -> int { n }"
    prompt = f"Repair the remainder condition in Arche `fn count_div(n: int) -> int` for `spec CountMultSpec` counting multiples of d={d} in 1..=n (probes {ns})."
    return _mk("math_disc_divisibility_loop_bug", "bug_repair", sp, idx, 3, prompt, spec, ref,
               starter=starter, entry="count_div", inputs={"n": ns[1]}, expected=ys[1],
               dummies=(d1,), params={"d": d, "k": k})


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("math_disc_euclid_gcd", DOM, SUB, "fn_synthesis", 1, _euclid_gcd),
    make_family("math_disc_mod_exp", DOM, SUB, "fn_synthesis", 3, _mod_exp),
    make_family("math_disc_rat_harmonic", DOM, SUB, "fn_synthesis", 2, _rat_harmonic),
    make_family("math_disc_list_filtered_sum", DOM, SUB, "fn_synthesis", 2, _list_filtered_sum, eval_only=True),
    make_family("math_disc_arith_sum_derive", DOM, SUB, "derive_proof", 2, _arith_sum_derive),
    make_family("math_disc_sum_squares_diff_derive", DOM, SUB, "derive_proof", 3, _sq_diff_derive),
    make_family("math_disc_telescoping_rat_derive", DOM, SUB, "derive_proof", 4, _telescoping_derive, eval_only=True),
    make_family("math_disc_geom_series_model", DOM, SUB, "physical_model", 3, _geom_series_model),
    make_family("math_disc_factorial_bug", DOM, SUB, "bug_repair", 2, _sum_sq_loop_bug),
    make_family("math_disc_binomial_step_bug", DOM, SUB, "bug_repair", 3, _binomial_step_bug),
    make_family("math_disc_divisibility_loop_bug", DOM, SUB, "bug_repair", 3, _divisibility_bug),
)
