"""Computer science domain pack for iterative integer/list algorithms, halving proofs, and loop bug repair.
Inputs: `random.Random`, `Split`, `instance_idx`; outputs: 8 `TaskFamily` builders emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "computer_science", "algorithms_combinatorics"


def _gcd_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    g = split_int(rng, sp, (3, 19), (23, 59))
    u = split_int(rng, sp, (2, 7), (8, 17))
    v = split_int(rng, sp, (3, 11), (12, 23))
    a1, b1 = g * u, g * v
    a2, b2 = g * (u + 1), g * (v + 2)
    a3, b3 = g * 5, g * 3
    spec = (
        f"spec GcdSpec {{\n  fn gcd_int(a: int, b: int) -> int;\n"
        f"  property: gcd_int({a1}, {b1}) == {math.gcd(a1, b1)};\n"
        f"  property: gcd_int({a2}, {b2}) == {math.gcd(a2, b2)};\n"
        f"  property: gcd_int({a3}, {b3}) == {math.gcd(a3, b3)};\n}}"
    )
    ref = "implements GcdSpec;\nfn gcd_int(a: int, b: int) -> int {\n  let mut x: int = abs(a); let mut y: int = abs(b);\n  while y != 0 { let r: int = x % y; x = y; y = r; }\n  x\n}"
    d1 = "implements GcdSpec;\nfn gcd_int(a: int, b: int) -> int { min(a, b) }"
    d2 = "implements GcdSpec;\nfn gcd_int(a: int, b: int) -> int { a % b }"
    return make_task(
        family_id="cs_algo_gcd_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=1,
        prompt=f"Synthesize iterative `fn gcd_int` with a `while` loop satisfying `GcdSpec` (anchored on pairs around `({a1}, {b1})` and `({a2}, {b2})`).",
        spec_source=spec, reference_source=ref, entry_fn="gcd_int",
        sample_inputs={"a": a1, "b": b1}, expected_output=math.gcd(a1, b1),
        dummy_candidates=(d1, d2), parameters={"a1": a1, "b1": b1, "g": g},
    )


def _pow_mod_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    base = split_int(rng, sp, (2, 9), (11, 25))
    exp_n = split_int(rng, sp, (5, 14), (16, 30))
    mod_m = split_int(rng, sp, (17, 97), (101, 251))
    cases = [(base, exp_n, mod_m), (base + 1, exp_n + 2, mod_m), (base, 0, mod_m)]
    props = [f"  property: pow_mod({b}, {k}, {m}) == {pow(b, k, m)};" for b, k, m in cases]
    spec = "spec PowModSpec {\n  fn pow_mod(base: int, exp_n: int, mod_m: int) -> int;\n" + "\n".join(props) + "\n}"
    ref = (
        "implements PowModSpec;\nfn pow_mod(base: int, exp_n: int, mod_m: int) -> int {\n"
        "  let mut res: int = 1 % mod_m; let mut b_cur: int = base % mod_m; let mut k: int = exp_n;\n"
        "  while k > 0 { if k % 2 == 1 { res = (res * b_cur) % mod_m; } b_cur = (b_cur * b_cur) % mod_m; k = k / 2; }\n"
        "  res\n}"
    )
    d1 = "implements PowModSpec;\nfn pow_mod(base: int, exp_n: int, mod_m: int) -> int { (base * exp_n) % mod_m }"
    d2 = "implements PowModSpec;\nfn pow_mod(base: int, exp_n: int, mod_m: int) -> int { base % mod_m }"
    return make_task(
        family_id="cs_algo_pow_mod_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Synthesize `fn pow_mod` via binary exponentiation (`while` loop) implementing `PowModSpec` (tested near `base={base}`, `exp_n={exp_n}`, `mod_m={mod_m}`).",
        spec_source=spec, reference_source=ref, entry_fn="pow_mod",
        sample_inputs={"base": base, "exp_n": exp_n, "mod_m": mod_m}, expected_output=pow(base, exp_n, mod_m),
        dummy_candidates=(d1, d2), parameters={"base": base, "exp_n": exp_n, "mod_m": mod_m},
    )


def _isqrt_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n1 = split_int(rng, sp, (10, 250), (300, 4000))
    n2, n3 = n1 + 17, n1 * 2 + 3
    spec = (
        f"spec IsqrtSpec {{\n  fn isqrt(n: int) -> int;\n"
        f"  property: isqrt({n1}) == {math.isqrt(n1)};\n"
        f"  property: isqrt({n2}) == {math.isqrt(n2)};\n"
        f"  property: isqrt({n3}) == {math.isqrt(n3)};\n}}"
    )
    ref = (
        "implements IsqrtSpec;\nfn isqrt(n: int) -> int {\n"
        "  if n <= 1 { n } else {\n"
        "    let mut lo: int = 1; let mut hi: int = n; let mut ans: int = 1;\n"
        "    while lo <= hi { let mid: int = lo + (hi - lo) / 2; if mid <= n / mid { ans = mid; lo = mid + 1; } else { hi = mid - 1; } }\n"
        "    ans\n  }\n}"
    )
    d1 = "implements IsqrtSpec;\nfn isqrt(n: int) -> int { n / 2 }"
    d2 = "implements IsqrtSpec;\nfn isqrt(n: int) -> int { 1 }"
    return make_task(
        family_id="cs_algo_isqrt_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Synthesize `fn isqrt` computing floor integer square root via binary search (`while` loop) for `IsqrtSpec` (checked at `n={n1}`, `{n2}`, `{n3}`).",
        spec_source=spec, reference_source=ref, entry_fn="isqrt",
        sample_inputs={"n": n1}, expected_output=math.isqrt(n1),
        dummy_candidates=(d1, d2), parameters={"n1": n1, "n2": n2, "n3": n3},
    )


def _kadane(xs: list[int]) -> int:
    best = cur = xs[0]
    for v in xs[1:]:
        cur = max(v, cur + v)
        best = max(best, cur)
    return best


def _max_sub_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    p = split_int(rng, sp, (2, 7), (9, 18))
    q = split_int(rng, sp, (1, 5), (6, 12))
    a1 = [-p, q, p + 1, -q - 1, p + q, -2]
    a2 = [-p - 2, -q, -1, -p]
    a3 = [q, -1, p, -q - p, p + 2, q]
    spec = (
        f"spec MaxSubSpec {{\n  fn max_subarray(xs: List<int>) -> int;\n"
        f"  property: max_subarray({a1}) == {_kadane(a1)};\n"
        f"  property: max_subarray({a2}) == {_kadane(a2)};\n"
        f"  property: max_subarray({a3}) == {_kadane(a3)};\n}}"
    )
    ref = (
        "implements MaxSubSpec;\nfn max_subarray(xs: List<int>) -> int {\n"
        "  let mut best: int = xs[0]; let mut cur: int = xs[0];\n"
        "  for i in 1..len(xs) { let v: int = xs[i]; cur = max(v, cur + v); best = max(best, cur); }\n  best\n}"
    )
    d1 = "implements MaxSubSpec;\nfn max_subarray(xs: List<int>) -> int { let mut s: int = 0; for i in 0..len(xs) { s += xs[i]; } s }"
    d2 = "implements MaxSubSpec;\nfn max_subarray(xs: List<int>) -> int { xs[0] }"
    return make_task(
        family_id="cs_algo_max_subarray_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=4,
        prompt=f"Synthesize Kadane's algorithm `fn max_subarray(xs: List<int>) -> int` using a `for` loop for `MaxSubSpec` (tested on lists seeded with `p={p}`, `q={q}`).",
        spec_source=spec, reference_source=ref, entry_fn="max_subarray",
        sample_inputs={"xs": a1}, expected_output=_kadane(a1),
        dummy_candidates=(d1, d2), parameters={"p": p, "q": q},
    )


def _bsearch_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n_lo = split_uniform(rng, sp, (4.0, 32.0), (64.0, 512.0), decimals=1)
    k_h = split_int(rng, sp, (1, 3), (4, 6))
    div_val = 2**k_h
    n_s = round(n_lo * 2.0, 1)
    spec = (
        f"spec HalvingSpec {{\n"
        f"  derive halved_log(n_items: 1) -> 1\n"
        f"    requires: n_items > {fmt(n_lo)}\n"
        f"    ensures: result == ln(n_items) - {k_h} * ln(2);\n}}"
    )
    ref = (
        f"implements HalvingSpec;\n"
        f"derive halved_log(n_items: 1) -> 1\n"
        f"  requires: n_items > {fmt(n_lo)}\n"
        f"  ensures: result == ln(n_items) - {k_h} * ln(2)\n{{\n"
        f"  step rem  = n_items / {div_val}            by: definition;\n"
        f"  step lrem = ln(rem)                        by: definition;\n"
        f"  step      = ln(n_items) - {k_h} * ln(2)    by: algebra;\n"
        f"  conclude lrem\n}}"
    )
    d1 = f"implements HalvingSpec;\nderive halved_log(n_items: 1) -> 1\n  requires: n_items > {fmt(n_lo)} {{\n  step lrem = ln(n_items) + {k_h} * ln(2) by: definition;\n  conclude lrem\n}}"
    d2 = f"implements HalvingSpec;\nderive halved_log(n_items: 1) -> 1\n  requires: n_items > {fmt(n_lo)} {{\n  step lrem = ln(n_items) - {k_h} * ln(2) by: definition;\n  conclude lrem\n}}"
    return make_task(
        family_id="cs_algo_bsearch_halving_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Implement `HalvingSpec` with a `derive` proof showing that `{k_h}` binary-search halvings reduce `ln(n_items)` by `{k_h} * ln(2)` for `n_items > {fmt(n_lo)}`.",
        spec_source=spec, reference_source=ref, entry_fn="halved_log",
        sample_inputs={"n_items": n_s}, expected_output=math.log(n_s) - k_h * math.log(2.0),
        dummy_candidates=(d1, d2), parameters={"n_lo": n_lo, "k_h": k_h},
    )


def _fact_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n1 = split_int(rng, sp, (3, 9), (10, 15))
    n2 = split_int(rng, sp, (4, 10), (11, 16))
    n3 = split_int(rng, sp, (5, 11), (12, 17))
    spec = (
        f"spec FactBugSpec {{\n  fn fact(n: int) -> int;\n"
        f"  property: fact({n1}) == {math.factorial(n1)};\n"
        f"  property: fact({n2}) == {math.factorial(n2)};\n"
        f"  property: fact({n3}) == {math.factorial(n3)};\n}}"
    )
    starter = "implements FactBugSpec;\nfn fact(n: int) -> int {\n  let mut acc: int = 1;\n  for i in 1..n { acc = acc * i; }\n  acc\n}"
    ref = "implements FactBugSpec;\nfn fact(n: int) -> int {\n  let mut acc: int = 1;\n  for i in 1..(n + 1) { acc = acc * i; }\n  acc\n}"
    d1 = "implements FactBugSpec;\nfn fact(n: int) -> int {\n  let mut acc: int = 1;\n  for i in 0..n { acc = acc * i; }\n  acc\n}"
    return make_task(
        family_id="cs_algo_fact_offbyone_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Repair the off-by-one `for` loop upper bound in `fact` so it passes `FactBugSpec` (`n={n1}, {n2}, {n3}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="fact",
        sample_inputs={"n": n1}, expected_output=math.factorial(n1),
        dummy_candidates=(d1,), parameters={"n1": n1, "n2": n2, "n3": n3},
    )


def _gcd_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    g = split_int(rng, sp, (4, 24), (28, 75))
    u = split_int(rng, sp, (3, 9), (10, 21))
    v = split_int(rng, sp, (2, 8), (9, 19))
    a1, b1 = g * u, g * v
    a2, b2 = g * (u + 2), g * (v + 1)
    a3, b3 = g * 4, g * 6
    spec = (
        f"spec GcdFixSpec {{\n  fn gcd_fix(a: int, b: int) -> int;\n"
        f"  property: gcd_fix({a1}, {b1}) == {math.gcd(a1, b1)};\n"
        f"  property: gcd_fix({a2}, {b2}) == {math.gcd(a2, b2)};\n"
        f"  property: gcd_fix({a3}, {b3}) == {math.gcd(a3, b3)};\n}}"
    )
    starter = "implements GcdFixSpec;\nfn gcd_fix(a: int, b: int) -> int {\n  let mut x: int = abs(a); let mut y: int = abs(b);\n  while y != 0 { x = y; y = x % y; }\n  x\n}"
    ref = "implements GcdFixSpec;\nfn gcd_fix(a: int, b: int) -> int {\n  let mut x: int = abs(a); let mut y: int = abs(b);\n  while y != 0 { let r: int = x % y; x = y; y = r; }\n  x\n}"
    d1 = "implements GcdFixSpec;\nfn gcd_fix(a: int, b: int) -> int { abs(a - b) }"
    return make_task(
        family_id="cs_algo_gcd_sign_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Repair the overwritten remainder update in `gcd_fix` for `GcdFixSpec` (tested on `({a1}, {b1})` and multiples of `g={g}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="gcd_fix",
        sample_inputs={"a": a1, "b": b1}, expected_output=math.gcd(a1, b1),
        dummy_candidates=(d1,), parameters={"g": g, "a1": a1, "b1": b1},
    )


def _pref_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a = split_int(rng, sp, (1, 8), (10, 25))
    b = split_int(rng, sp, (2, 9), (11, 24))
    c_i = split_int(rng, sp, (3, 10), (12, 26))
    xs1, xs2, xs3 = [a, b, c_i], [b, -a, c_i], [c_i, a]
    spec = (
        f"spec PrefFixSpec {{\n  fn pref_sum(xs: List<int>) -> List<int>;\n"
        f"  property: len(pref_sum({xs1})) == 3 && pref_sum({xs1})[0] == {a} && pref_sum({xs1})[1] == {a + b} && pref_sum({xs1})[2] == {a + b + c_i};\n"
        f"  property: len(pref_sum({xs2})) == 3 && pref_sum({xs2})[2] == {b - a + c_i};\n"
        f"  property: len(pref_sum({xs3})) == 2 && pref_sum({xs3})[1] == {c_i + a};\n}}"
    )
    starter = "implements PrefFixSpec;\nfn pref_sum(xs: List<int>) -> List<int> {\n  let mut out: List<int> = []; let mut acc: int = 0;\n  for i in 0..(len(xs) - 1) { acc += xs[i]; out.push(acc); }\n  out\n}"
    ref = "implements PrefFixSpec;\nfn pref_sum(xs: List<int>) -> List<int> {\n  let mut out: List<int> = []; let mut acc: int = 0;\n  for i in 0..len(xs) { acc += xs[i]; out.push(acc); }\n  out\n}"
    d1 = "implements PrefFixSpec;\nfn pref_sum(xs: List<int>) -> List<int> { xs }"
    return make_task(
        family_id="cs_algo_prefix_sum_offbyone_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Repair the off-by-one loop bound in `pref_sum(xs: List<int>)` for `PrefFixSpec` (tested on `{xs1}`, `{xs2}`, `{xs3}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="pref_sum",
        sample_inputs={"xs": xs1}, expected_output=[a, a + b, a + b + c_i],
        dummy_candidates=(d1,), parameters={"a": a, "b": b, "c_i": c_i},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("cs_algo_gcd_fn", DOM, SUB, "fn_synthesis", 1, _gcd_fn),
    make_family("cs_algo_pow_mod_fn", DOM, SUB, "fn_synthesis", 3, _pow_mod_fn),
    make_family("cs_algo_isqrt_fn", DOM, SUB, "fn_synthesis", 3, _isqrt_fn),
    make_family("cs_algo_max_subarray_fn", DOM, SUB, "fn_synthesis", 4, _max_sub_fn, eval_only=True),
    make_family("cs_algo_bsearch_halving_derive", DOM, SUB, "derive_proof", 3, _bsearch_derive),
    make_family("cs_algo_fact_offbyone_bug", DOM, SUB, "bug_repair", 2, _fact_bug),
    make_family("cs_algo_gcd_sign_bug", DOM, SUB, "bug_repair", 2, _gcd_bug),
    make_family("cs_algo_prefix_sum_offbyone_bug", DOM, SUB, "bug_repair", 3, _pref_bug, eval_only=True),
)
