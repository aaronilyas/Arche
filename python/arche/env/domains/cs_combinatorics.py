"""Computer science domain pack for series proofs, Amdahl scaling, sequences, polynomials, and queues.
Inputs: `random.Random`, `Split`, `instance_idx`; outputs: 6 `TaskFamily` builders emitting `SpecTask`s."""

from __future__ import annotations

import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "computer_science", "algorithms_combinatorics"


def _geom_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a_lo = split_uniform(rng, sp, (1.0, 5.0), (8.0, 25.0), decimals=2)
    r_lo = split_uniform(rng, sp, (0.5, 2.0), (2.5, 7.0), decimals=2)
    a_s, d_s = round(a_lo * 2.0, 2), round(r_lo * 1.5, 2)
    spec = (
        f"spec GeomSumSpec {{\n"
        f"  derive geom4(a0: 1, d_r: 1) -> 1\n"
        f"    requires: a0 > {fmt(a_lo)}, d_r > {fmt(r_lo)}\n"
        f"    ensures: result == a0 * ((1 + d_r)^4 - 1) / d_r;\n}}"
    )
    ref = (
        f"implements GeomSumSpec;\n"
        f"derive geom4(a0: 1, d_r: 1) -> 1\n"
        f"  requires: a0 > {fmt(a_lo)}, d_r > {fmt(r_lo)}\n"
        f"  ensures: result == a0 * ((1 + d_r)^4 - 1) / d_r\n{{\n"
        f"  step q_r   = 1 + d_r                             by: definition;\n"
        f"  step s_sum = a0 * (1 + q_r + q_r^2 + q_r^3)      by: definition;\n"
        f"  step       = a0 * ((1 + d_r)^4 - 1) / d_r        by: algebra;\n"
        f"  conclude s_sum\n}}"
    )
    d1 = f"implements GeomSumSpec;\nderive geom4(a0: 1, d_r: 1) -> 1\n  requires: a0 > {fmt(a_lo)}, d_r > {fmt(r_lo)} {{\n  step s_sum = a0 * ((1 + d_r)^3 - 1) / d_r by: definition;\n  conclude s_sum\n}}"
    d2 = f"implements GeomSumSpec;\nderive geom4(a0: 1, d_r: 1) -> 1\n  requires: a0 > {fmt(a_lo)}, d_r > {fmt(r_lo)} {{\n  step s_sum = a0 * ((1 + d_r)^4 - 1) / d_r by: definition;\n  conclude s_sum\n}}"
    return make_task(
        family_id="cs_comb_geom_series_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Implement `GeomSumSpec` with a `derive` proof of the 4-term geometric series closed form for ratio `1 + d_r` (`a0 > {fmt(a_lo)}`, `d_r > {fmt(r_lo)}`).",
        spec_source=spec, reference_source=ref, entry_fn="geom4",
        sample_inputs={"a0": a_s, "d_r": d_s}, expected_output=a_s * ((1.0 + d_s) ** 4 - 1.0) / d_s,
        dummy_candidates=(d1, d2), parameters={"a_lo": a_lo, "r_lo": r_lo},
    )


def _amdahl_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n_lo = split_uniform(rng, sp, (2.0, 12.0), (16.0, 128.0), decimals=1)
    s_lo = split_uniform(rng, sp, (0.05, 0.35), (0.4, 0.75), decimals=2)
    s_s, p_s, n_s = round(s_lo + 0.1, 2), round(0.9 - s_lo, 2), round(n_lo * 2.0, 1)
    spec = (
        f"spec AmdahlSpec {{\n"
        f"  derive speedup(s_ser: 1, p_par: 1, n_cores: 1) -> 1\n"
        f"    requires: s_ser > {fmt(s_lo)}, p_par > 0, n_cores > {fmt(n_lo)}\n"
        f"    ensures: result == n_cores / (n_cores * s_ser + p_par);\n}}"
    )
    ref = (
        f"implements AmdahlSpec;\n"
        f"derive speedup(s_ser: 1, p_par: 1, n_cores: 1) -> 1\n"
        f"  requires: s_ser > {fmt(s_lo)}, p_par > 0, n_cores > {fmt(n_lo)}\n"
        f"  ensures: result == n_cores / (n_cores * s_ser + p_par)\n{{\n"
        f"  step t_par = s_ser + p_par / n_cores                by: definition;\n"
        f"  step s_up  = 1 / t_par                              by: definition;\n"
        f"  step       = n_cores / (n_cores * s_ser + p_par)    by: algebra;\n"
        f"  conclude s_up\n}}"
    )
    d1 = f"implements AmdahlSpec;\nderive speedup(s_ser: 1, p_par: 1, n_cores: 1) -> 1\n  requires: s_ser > {fmt(s_lo)}, p_par > 0, n_cores > {fmt(n_lo)} {{\n  step s_up = p_par * n_cores by: definition;\n  conclude s_up\n}}"
    d2 = f"implements AmdahlSpec;\nderive speedup(s_ser: 1, p_par: 1, n_cores: 1) -> 1\n  requires: s_ser > {fmt(s_lo)}, p_par > 0, n_cores > {fmt(n_lo)} {{\n  step s_up = n_cores / (n_cores * s_ser + p_par) by: definition;\n  conclude s_up\n}}"
    return make_task(
        family_id="cs_comb_amdahl_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Implement `AmdahlSpec` with a `derive` proof of Amdahl's Law parallel speedup for serial fraction `s_ser > {fmt(s_lo)}` and `n_cores > {fmt(n_lo)}`.",
        spec_source=spec, reference_source=ref, entry_fn="speedup",
        sample_inputs={"s_ser": s_s, "p_par": p_s, "n_cores": n_s}, expected_output=n_s / (n_s * s_s + p_s),
        dummy_candidates=(d1, d2), parameters={"s_lo": s_lo, "n_lo": n_lo},
    )


def _fib_py(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _fib_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n1 = split_int(rng, sp, (5, 16), (18, 30))
    n2 = split_int(rng, sp, (4, 15), (17, 29))
    n3 = split_int(rng, sp, (6, 17), (19, 32))
    spec = (
        f"spec FibSpec {{\n  fn fib_n(n: int) -> int;\n"
        f"  property: fib_n({n1}) == {_fib_py(n1)};\n"
        f"  property: fib_n({n2}) == {_fib_py(n2)};\n"
        f"  property: fib_n({n3}) == {_fib_py(n3)};\n}}"
    )
    ref = (
        "implements FibSpec;\nfn fib_n(n: int) -> int {\n"
        "  if n <= 0 { 0 } else {\n"
        "    let mut a: int = 0; let mut b: int = 1;\n"
        "    for i in 1..n { let nxt: int = a + b; a = b; b = nxt; }\n    b\n  }\n}"
    )
    d1 = "implements FibSpec;\nfn fib_n(n: int) -> int { n * (n - 1) }"
    d2 = "implements FibSpec;\nfn fib_n(n: int) -> int { n }"
    return make_task(
        family_id="cs_comb_fib_iter_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=1,
        prompt=f"Synthesize iterative `fn fib_n` using a `for` loop implementing `FibSpec` (verified at `n={n1}, {n2}, {n3}`).",
        spec_source=spec, reference_source=ref, entry_fn="fib_n",
        sample_inputs={"n": n1}, expected_output=_fib_py(n1),
        dummy_candidates=(d1, d2), parameters={"n1": n1, "n2": n2, "n3": n3},
    )


def _horner_py(cs: list[int], x: int) -> int:
    acc = 0
    for c_v in cs:
        acc = acc * x + c_v
    return acc


def _horner_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    c0 = split_int(rng, sp, (1, 5), (6, 12))
    c1 = split_int(rng, sp, (-4, 4), (5, 11))
    c2 = split_int(rng, sp, (1, 6), (7, 15))
    x1 = split_int(rng, sp, (2, 5), (6, 10))
    cs = [c0, c1, c2, 1]
    spec = (
        f"spec HornerSpec {{\n  fn horner(coeffs: List<int>, x_val: int) -> int;\n"
        f"  property: horner({cs}, {x1}) == {_horner_py(cs, x1)};\n"
        f"  property: horner({cs}, {x1 + 1}) == {_horner_py(cs, x1 + 1)};\n"
        f"  property: horner([{c2}, {c0}], {x1}) == {_horner_py([c2, c0], x1)};\n}}"
    )
    ref = "implements HornerSpec;\nfn horner(coeffs: List<int>, x_val: int) -> int {\n  let mut acc: int = 0;\n  for i in 0..len(coeffs) { acc = acc * x_val + coeffs[i]; }\n  acc\n}"
    d1 = "implements HornerSpec;\nfn horner(coeffs: List<int>, x_val: int) -> int { let mut s: int = 0; for i in 0..len(coeffs) { s += coeffs[i]; } s }"
    d2 = "implements HornerSpec;\nfn horner(coeffs: List<int>, x_val: int) -> int { coeffs[0] * x_val }"
    return make_task(
        family_id="cs_comb_horner_poly_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Synthesize Horner polynomial evaluation `fn horner(coeffs: List<int>, x_val: int) -> int` for `HornerSpec` (anchored on `coeffs={cs}`, `x_val={x1}`).",
        spec_source=spec, reference_source=ref, entry_fn="horner",
        sample_inputs={"coeffs": cs, "x_val": x1}, expected_output=_horner_py(cs, x1),
        dummy_candidates=(d1, d2), parameters={"cs": cs, "x1": x1},
    )


def _queue_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    mu_s = split_uniform(rng, sp, (10.0, 40.0), (50.0, 150.0), decimals=2)
    rho_t = split_uniform(rng, sp, (0.2, 0.55), (0.65, 0.9), decimals=3)
    lam_s = round(mu_s * rho_t, 3)
    spec = (
        f"spec QueueLittleSpec {{\n"
        f"  field MM1Queue {{\n"
        f"    lam: Hz; mu_srv: Hz; rho_u: 1; w_sys: s; l_wip: 1;\n"
        f"    regime: lam > 0 Hz; regime: mu_srv > lam; assume: rho_u < 1;\n"
        f"  }}\n"
        f"  system Server : MM1Queue {{ params: lam = {fmt(lam_s)} Hz, mu_srv = {fmt(mu_s)} Hz; }}\n"
        f"  invariant: rho_u * mu_srv == lam;\n  invariant: w_sys * (mu_srv - lam) == 1;\n  invariant: l_wip == lam * w_sys;\n}}"
    )
    fld = "field MM1Queue {\n  lam: Hz; mu_srv: Hz; rho_u: 1; w_sys: s; l_wip: 1;\n  regime: lam > 0 Hz; regime: mu_srv > lam; assume: rho_u < 1;\n}"
    ref = f"implements QueueLittleSpec;\n{fld}\nsystem Server : MM1Queue {{\n  params: lam = {fmt(lam_s)} Hz, mu_srv = {fmt(mu_s)} Hz, rho_u = lam / mu_srv, w_sys = 1 / (mu_srv - lam), l_wip = lam * w_sys;\n  eq: rho_u = lam / mu_srv; eq: w_sys = 1 / (mu_srv - lam); eq: l_wip = lam * w_sys;\n}}"
    d1 = f"implements QueueLittleSpec;\n{fld}\nsystem Server : MM1Queue {{\n  params: lam = {fmt(lam_s)} Hz, mu_srv = {fmt(mu_s)} Hz, rho_u = lam / mu_srv, w_sys = 1 / (mu_srv + lam), l_wip = lam * w_sys;\n  eq: w_sys = 1 / (mu_srv + lam);\n}}"
    d2 = f"implements QueueLittleSpec;\n{fld}\nsystem Server : MM1Queue {{\n  params: lam = {fmt(lam_s)} Hz, mu_srv = {fmt(mu_s)} Hz, rho_u = lam / mu_srv, w_sys = 1 / (mu_srv - lam), l_wip = mu_srv * w_sys;\n  eq: l_wip = mu_srv * w_sys;\n}}"
    return make_task(
        family_id="cs_comb_queue_little_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Model an M/M/1 queue (`QueueLittleSpec`) with arrival rate `{fmt(lam_s)} Hz` and service rate `{fmt(mu_s)} Hz`, enforcing utilization stability `rho_u < 1` and Little's Law `l_wip == lam * w_sys`.",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"lam_s": lam_s, "mu_s": mu_s},
    )


def _derive_step_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n_lo = split_uniform(rng, sp, (2.0, 20.0), (25.0, 100.0), decimals=1)
    n_s = round(n_lo * 2.0, 1)
    spec = (
        f"spec TriStepSpec {{\n"
        f"  derive tri_sum(n_val: 1) -> 1\n"
        f"    requires: n_val > {fmt(n_lo)}\n"
        f"    ensures: result == n_val * (n_val + 1) / 2;\n}}"
    )
    starter = (
        f"implements TriStepSpec;\nderive tri_sum(n_val: 1) -> 1\n  requires: n_val > {fmt(n_lo)}\n"
        f"  ensures: result == n_val * (n_val + 1) / 2\n{{\n"
        f"  step dbl = n_val * (n_val + 1)     by: definition;\n"
        f"  step s   = n_val * (n_val - 1) / 2 by: definition;\n  step     = dbl / 2                 by: algebra;\n  conclude s\n}}"
    )
    ref = (
        f"implements TriStepSpec;\nderive tri_sum(n_val: 1) -> 1\n  requires: n_val > {fmt(n_lo)}\n"
        f"  ensures: result == n_val * (n_val + 1) / 2\n{{\n"
        f"  step dbl = n_val * n_val + n_val       by: definition;\n"
        f"  step s   = dbl / 2                     by: definition;\n"
        f"  step     = n_val * (n_val + 1) / 2     by: algebra;\n  conclude s\n}}"
    )
    d1 = f"implements TriStepSpec;\nderive tri_sum(n_val: 1) -> 1\n  requires: n_val > {fmt(n_lo)} {{\n  step s = n_val * (n_val + 1) / 2 by: definition;\n  conclude s\n}}"
    return make_task(
        family_id="cs_comb_derive_step_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Repair the failing `derive` algebra step in `tri_sum` so it proves `n_val * (n_val + 1) / 2` for `TriStepSpec` (`n_val > {fmt(n_lo)}`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="tri_sum",
        sample_inputs={"n_val": n_s}, expected_output=n_s * (n_s + 1.0) / 2.0,
        dummy_candidates=(d1,), parameters={"n_lo": n_lo},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("cs_comb_geom_series_derive", DOM, SUB, "derive_proof", 2, _geom_derive),
    make_family("cs_comb_amdahl_derive", DOM, SUB, "derive_proof", 3, _amdahl_derive),
    make_family("cs_comb_fib_iter_fn", DOM, SUB, "fn_synthesis", 1, _fib_fn),
    make_family("cs_comb_horner_poly_fn", DOM, SUB, "fn_synthesis", 3, _horner_fn, eval_only=True),
    make_family("cs_comb_queue_little_model", DOM, SUB, "physical_model", 3, _queue_model),
    make_family("cs_comb_derive_step_bug", DOM, SUB, "bug_repair", 3, _derive_step_bug, eval_only=True),
)
