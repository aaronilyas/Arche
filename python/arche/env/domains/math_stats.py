"""Probability, statistics, Bayesian inference, and information-theory families for Arche's STEM RLVR curriculum.
Inputs: seeded `random.Random`, `Split`, instance index; outputs: `FAMILIES` (`tuple[TaskFamily, ...]`) of `SpecTask`s."""

from __future__ import annotations

import math
import random
from fractions import Fraction
from typing import Any

from arche.env.domains._helpers import fmt, make_family, make_task, split_int, split_uniform
from arche.env.task_types import Archetype, SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "statistics", "probability_statistics"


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


def _var_id_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    # Monotonic p0*(1-p0) on (0, 0.5) guarantees zero spec collision between train and eval.
    p0 = split_uniform(rng, sp, (0.08, 0.27), (0.31, 0.49), decimals=3)
    q0 = round(1.0 - p0, 3)
    ps, qs, pqs = fmt(p0), fmt(q0), fmt(round(p0 * q0, 6))
    rhs = f"{pqs} * (x1 - x2)^2"
    spec = f"spec TwoPtVarSpec {{\n  derive two_pt_var(x1: 1, x2: 1) -> 1\n    ensures: result == {rhs};\n}}"
    ref = (
        f"implements TwoPtVarSpec;\nderive two_pt_var(x1: 1, x2: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step m = {ps} * x1 + {qs} * x2 by: definition;\n"
        f"  step v = {ps} * (x1 - m)^2 + {qs} * (x2 - m)^2 by: algebra;\n  step   = {rhs} by: algebra;\n  conclude v\n}}"
    )
    d1 = f"implements TwoPtVarSpec;\nderive two_pt_var(x1: 1, x2: 1) -> 1 {{\n  step v = {ps} * (x1 - x2)^2 by: definition;\n  conclude v\n}}"
    d2 = f"implements TwoPtVarSpec;\nderive two_pt_var(x1: 1, x2: 1) -> 1 {{\n  step v = {rhs} by: definition;\n  conclude v\n}}"
    return _mk("stat_var_identity_derive", "derive_proof", sp, idx, 2,
               f"Write Arche `derive two_pt_var(x1: 1, x2: 1) -> 1` for `spec TwoPtVarSpec` proving two-point variance with p0={ps}, q0={qs}.",
               spec, ref, entry="two_pt_var", inputs={"x1": 5.0, "x2": 1.0}, expected=p0 * q0 * 16.0,
               dummies=(d1, d2), params={"p0": p0, "q0": q0})


def _affine_var_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    a0 = split_int(rng, sp, (2, 10), (11, 24))
    b0 = split_int(rng, sp, (1, 14), (15, 35))
    rhs = f"{a0 * a0} * var_x"
    spec = f"spec AffineVarSpec {{\n  derive affine_var(mu_x: 1, var_x: 1) -> 1\n    requires: var_x > 0\n    ensures: result == {rhs};\n}}"
    ref = (
        f"implements AffineVarSpec;\nderive affine_var(mu_x: 1, var_x: 1) -> 1\n  requires: var_x > 0\n  ensures: result == {rhs}\n{{\n"
        f"  step e2 = {a0 * a0} * (var_x + mu_x^2) + {2 * a0 * b0} * mu_x + {b0 * b0} by: definition;\n"
        f"  step v  = e2 - ({a0} * mu_x + {b0})^2 by: algebra;\n  step    = {rhs} by: algebra;\n  conclude v\n}}"
    )
    d1 = f"implements AffineVarSpec;\nderive affine_var(mu_x: 1, var_x: 1) -> 1\n  requires: var_x > 0 {{\n  step v = {a0} * var_x by: definition;\n  conclude v\n}}"
    d2 = f"implements AffineVarSpec;\nderive affine_var(mu_x: 1, var_x: 1) -> 1\n  requires: var_x > 0 {{\n  step v = {rhs} by: definition;\n  conclude v\n}}"
    return _mk("stat_affine_var_derive", "derive_proof", sp, idx, 2,
               f"Prove Var({a0}*X + {b0}) == {a0 * a0}*var_x in Arche `derive affine_var(mu_x: 1, var_x: 1) -> 1` for `spec AffineVarSpec`.",
               spec, ref, entry="affine_var", inputs={"mu_x": 3.0, "var_x": 2.0}, expected=float(a0 * a0 * 2),
               dummies=(d1, d2), params={"a0": a0, "b0": b0})


def _pooled_mean_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n1 = split_int(rng, sp, (3, 12), (14, 30))
    n2 = split_int(rng, sp, (4, 15), (17, 35))
    nt = n1 + n2
    rhs = f"{n2} * (m2 - m1) / {nt}"
    spec = f"spec PooledMeanSpec {{\n  derive mean_shift(m1: 1, m2: 1) -> 1\n    ensures: result == {rhs};\n}}"
    ref = (
        f"implements PooledMeanSpec;\nderive mean_shift(m1: 1, m2: 1) -> 1\n  ensures: result == {rhs}\n{{\n"
        f"  step pooled = ({n1} * m1 + {n2} * m2) / {nt} by: definition;\n"
        f"  step delta  = pooled - m1 by: algebra;\n  step        = {rhs} by: algebra;\n  conclude delta\n}}"
    )
    d1 = f"implements PooledMeanSpec;\nderive mean_shift(m1: 1, m2: 1) -> 1 {{\n  step delta = {n1} * (m2 - m1) / {nt} by: definition;\n  conclude delta\n}}"
    d2 = f"implements PooledMeanSpec;\nderive mean_shift(m1: 1, m2: 1) -> 1 {{\n  step delta = {rhs} by: definition;\n  conclude delta\n}}"
    return _mk("stat_pooled_mean_derive", "derive_proof", sp, idx, 3,
               f"Construct Arche `derive mean_shift(m1: 1, m2: 1) -> 1` for `spec PooledMeanSpec` with sample sizes n1={n1}, n2={n2}.",
               spec, ref, entry="mean_shift", inputs={"m1": 10.0, "m2": 16.0}, expected=n2 * 6.0 / nt,
               dummies=(d1, d2), params={"n1": n1, "n2": n2})


def _bayes_posterior_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    sens = split_uniform(rng, sp, (0.72, 0.88), (0.91, 0.99), decimals=2)
    fpr = split_uniform(rng, sp, (0.02, 0.12), (0.15, 0.30), decimals=2)
    ss, fs = fmt(sens), fmt(fpr)
    pv = 0.2
    exp = (sens * pv) / (sens * pv + fpr * (1.0 - pv))
    spec = f"spec BayesSpec {{\n  fn bayes_post(prior: 1) -> 1\n    requires: prior > 0, prior < 1\n    ensures: result * ({ss} * prior + {fs} * (1 - prior)) == {ss} * prior;\n  property: abs(bayes_post({pv}) - {fmt(exp, 9)}) < 1e-5;\n}}"
    ref = f"implements BayesSpec;\nfn bayes_post(prior: 1) -> 1\n  requires: prior > 0, prior < 1\n{{ ({ss} * prior) / ({ss} * prior + {fs} * (1 - prior)) }}"
    d1 = f"implements BayesSpec;\nfn bayes_post(prior: 1) -> 1\n  requires: prior > 0, prior < 1\n{{ ({ss} * prior) / ({ss} * prior + {fs}) }}"
    d2 = "implements BayesSpec;\nfn bayes_post(prior: 1) -> 1\n  requires: prior > 0, prior < 1\n{ prior }"
    return _mk("stat_bayes_posterior_fn", "fn_synthesis", sp, idx, 2,
               f"Implement Arche `fn bayes_post(prior: 1) -> 1` for `spec BayesSpec` with sensitivity={ss} and false-positive rate={fs}.",
               spec, ref, entry="bayes_post", inputs={"prior": pv}, expected=exp, dummies=(d1, d2), params={"sens": sens, "fpr": fpr})


def _normal_pdf_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    mu0 = split_uniform(rng, sp, (-3.0, 3.0), (4.0, 12.0), decimals=2)
    sig0 = split_uniform(rng, sp, (0.8, 2.2), (2.8, 6.0), decimals=2)
    ms, ss, exp = fmt(mu0), fmt(sig0), math.exp(-0.5) / (sig0 * math.sqrt(2.0 * math.pi))
    spec = f"spec NormalPdfSpec {{\n  fn gauss_pdf(x: 1) -> 1\n    ensures: result * ({ss} * sqrt(2 * pi)) * exp(0.5 * ((x - ({ms})) / {ss})^2) == 1;\n  property: abs(gauss_pdf({fmt(mu0 + sig0)}) - {fmt(exp, 9)}) < 1e-5;\n}}"
    ref = f"implements NormalPdfSpec;\nfn gauss_pdf(x: 1) -> 1 {{ exp(-0.5 * ((x - ({ms})) / {ss})^2) / ({ss} * sqrt(2 * pi)) }}"
    d1 = f"implements NormalPdfSpec;\nfn gauss_pdf(x: 1) -> 1 {{ exp(-0.5 * ((x - ({ms})) / {ss})^2) }}"
    d2 = f"implements NormalPdfSpec;\nfn gauss_pdf(x: 1) -> 1 {{ 1 / ({ss} * sqrt(2 * pi)) }}"
    return _mk("stat_normal_pdf_fn", "fn_synthesis", sp, idx, 3,
               f"Synthesize Arche `fn gauss_pdf(x: 1) -> 1` for `spec NormalPdfSpec` matching N(mu={ms}, sigma={ss}).",
               spec, ref, entry="gauss_pdf", inputs={"x": mu0 + sig0}, expected=exp, dummies=(d1, d2), params={"mu0": mu0, "sig0": sig0})


def _list_sample_var_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    w0 = split_int(rng, sp, (1, 14), (16, 36))
    sh = split_int(rng, sp, (1, 9), (10, 22))
    samples = [[2 + sh, 4 + sh, 6 + sh, 8 + sh], [1, 3 + sh, 5 + sh, 9, 12 + sh], [10, 14 + sh, 18, 22 + sh]]
    outs = [w0 * sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / (len(xs) - 1) for xs in samples]
    props = "\n".join(f"  property: abs(scaled_svar({xs}) - {fmt(o, 9)}) < 1e-5;" for xs, o in zip(samples, outs))
    spec = f"spec SampleVarSpec {{\n  fn scaled_svar(xs: List<int>) -> 1;\n{props}\n}}"
    ref = (
        "implements SampleVarSpec;\nfn scaled_svar(xs: List<int>) -> 1 {\n"
        "  let n = float(len(xs));\n  let m = float(sum(xs)) / n;\n  let mut ss = 0;\n"
        f"  for v in xs {{ let d = float(v) - m; ss = ss + d * d; }}\n  {w0} * ss / (n - 1)\n}}"
    )
    return _mk("stat_list_sample_var_fn", "fn_synthesis", sp, idx, 3,
               f"Implement Arche `fn scaled_svar(xs: List<int>) -> 1` for `spec SampleVarSpec` returning {w0}x unbiased sample variance (probe shift={sh}).",
               spec, ref, entry="scaled_svar", inputs={"xs": samples[1]}, expected=outs[1],
               dummies=(ref.replace("n - 1", "n"), "implements SampleVarSpec;\nfn scaled_svar(xs: List<int>) -> 1 { float(sum(xs)) }"),
               params={"w0": w0, "shift": sh})


def _rat_binomial_pmf_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n0 = split_int(rng, sp, (3, 5), (6, 8))
    p_den = split_int(rng, sp, (3, 5), (6, 9))
    p_num = min(split_int(rng, sp, (1, 2), (3, 5)), p_den - 1)
    p_fr = Fraction(p_num, p_den)
    ks = (0, 2, n0 - 1)
    outs = [Fraction(math.comb(n0, k), 1) * (p_fr ** k) * ((1 - p_fr) ** (n0 - k)) for k in ks]
    props = "\n".join(f"  property: binom_pmf({k}) == rat({o.numerator}, {o.denominator});" for k, o in zip(ks, outs))
    spec = f"spec BinomRatSpec {{\n  fn binom_pmf(k: int) -> rat;\n{props}\n}}"
    ref = (
        "implements BinomRatSpec;\nfn binom_pmf(k: int) -> rat {\n"
        f"  let mut comb: int = 1;\n  let mut i: int = 1;\n  while i <= k {{ comb = (comb * ({n0} - i + 1)) / i; i += 1; }}\n"
        f"  let mut acc: rat = rat(comb, 1);\n  let mut j: int = 0;\n  while j < k {{ acc = acc * rat({p_num}, {p_den}); j += 1; }}\n"
        f"  let mut m: int = 0;\n  while m < {n0} - k {{ acc = acc * rat({p_den - p_num}, {p_den}); m += 1; }}\n  acc\n}}"
    )
    return _mk("stat_rat_binomial_pmf_fn", "fn_synthesis", sp, idx, 4,
               f"Synthesize Arche `fn binom_pmf(k: int) -> rat` for `spec BinomRatSpec` computing exact Binomial(n={n0}, p={p_num}/{p_den}) probability.",
               spec, ref, entry="binom_pmf", inputs={"k": ks[1]}, expected=outs[1],
               dummies=(f"implements BinomRatSpec;\nfn binom_pmf(k: int) -> rat {{ rat({p_num}, {p_den}) }}", "implements BinomRatSpec;\nfn binom_pmf(k: int) -> rat { rat(1, 1) }"),
               params={"n0": n0, "p_num": p_num, "p_den": p_den})


def _markov_stationary_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    p01 = split_uniform(rng, sp, (0.12, 0.38), (0.45, 0.78), decimals=2)
    p10 = split_uniform(rng, sp, (0.15, 0.42), (0.48, 0.82), decimals=2)
    fld = (
        "field MarkovTwoState {\n  p01: 1; p10: 1; pi0: 1; pi1: 1;\n"
        "  regime: p01 > 0; regime: p01 < 1; regime: p10 > 0; regime: p10 < 1;\n"
        f"  regime: abs(p01 - {fmt(p01)}) < 1e-6; regime: abs(p10 - {fmt(p10)}) < 1e-6;\n"
        "  regime: abs(pi0 + pi1 - 1) < 1e-5; regime: abs(pi0 * p01 - pi1 * p10) < 1e-5; assume: pi0 > 0;\n}"
    )
    spec = f"spec MarkovStatSpec {{\n{fld}\n  system StationaryDist : MarkovTwoState {{\n    params: p01: 1, p10: 1, pi0: 1, pi1: 1;\n    eq: pi0 + pi1 = 1;\n    eq: pi0 * p01 = pi1 * p10;\n  }}\n}}"
    ref = f"implements MarkovStatSpec;\n{fld}\n  system StationaryDist : MarkovTwoState {{\n    params: p01 = {fmt(p01)}, p10 = {fmt(p10)}, pi0 = p10 / (p01 + p10), pi1 = p01 / (p01 + p10);\n    eq: pi0 + pi1 = 1;\n    eq: pi0 * p01 = pi1 * p10;\n  }}"
    d1 = ref.replace("pi0 = p10 / (p01 + p10), pi1 = p01 / (p01 + p10)", "pi0 = 0.2, pi1 = 0.8")
    d2 = ref.replace("eq: pi0 * p01 = pi1 * p10;", "eq: pi0 = pi1;")
    return _mk("stat_markov_stationary_model", "physical_model", sp, idx, 3,
               f"Construct Arche `field MarkovTwoState` and `system StationaryDist` for `spec MarkovStatSpec` with p01={fmt(p01)}, p10={fmt(p10)}.",
               spec, ref, dummies=(d1, d2), params={"p01": p01, "p10": p10})


def _gaussian_sum_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    mu1 = split_uniform(rng, sp, (1.0, 5.0), (6.0, 14.0), decimals=2)
    mu2 = split_uniform(rng, sp, (2.0, 6.0), (7.0, 15.0), decimals=2)
    s1 = split_uniform(rng, sp, (0.5, 2.0), (2.5, 5.0), decimals=2)
    s2 = split_uniform(rng, sp, (0.6, 2.4), (3.0, 6.0), decimals=2)
    fld = (
        "field IndependentGaussians {\n  mu1: 1; mu2: 1; s1: 1; s2: 1; mu_tot: 1; var_tot: 1; sig_tot: 1;\n"
        f"  regime: s1 > 0; regime: s2 > 0; regime: abs(mu1 - {fmt(mu1)}) < 1e-6; regime: abs(mu2 - {fmt(mu2)}) < 1e-6;\n"
        f"  regime: abs(s1 - {fmt(s1)}) < 1e-6; regime: abs(s2 - {fmt(s2)}) < 1e-6;\n"
        "  regime: abs(mu_tot - (mu1 + mu2)) < 1e-5; regime: abs(var_tot - (s1^2 + s2^2)) < 1e-5;\n"
        "  regime: abs(sig_tot^2 - var_tot) < 1e-5; assume: sig_tot > 0;\n}"
    )
    spec = f"spec GaussSumSpec {{\n{fld}\n  system SumNormal : IndependentGaussians {{\n    params: mu1: 1, mu2: 1, s1: 1, s2: 1, mu_tot: 1, var_tot: 1, sig_tot: 1;\n    eq: mu_tot = mu1 + mu2;\n    eq: var_tot = s1^2 + s2^2;\n    eq: sig_tot^2 = var_tot;\n  }}\n}}"
    ref = f"implements GaussSumSpec;\n{fld}\n  system SumNormal : IndependentGaussians {{\n    params: mu1 = {fmt(mu1)}, mu2 = {fmt(mu2)}, s1 = {fmt(s1)}, s2 = {fmt(s2)}, mu_tot = mu1 + mu2, var_tot = s1^2 + s2^2, sig_tot = sqrt(var_tot);\n    eq: mu_tot = mu1 + mu2;\n    eq: var_tot = s1^2 + s2^2;\n    eq: sig_tot^2 = var_tot;\n  }}"
    d1 = ref.replace("sig_tot = sqrt(var_tot)", "sig_tot = s1 + s2")
    d2 = ref.replace("eq: var_tot = s1^2 + s2^2;", "eq: var_tot = s1 + s2;")
    return _mk("stat_gaussian_sum_model", "physical_model", sp, idx, 3,
               f"Build Arche `field IndependentGaussians` and `system SumNormal` for `spec GaussSumSpec` summing N({fmt(mu1)}, {fmt(s1)}^2) and N({fmt(mu2)}, {fmt(s2)}^2).",
               spec, ref, dummies=(d1, d2), params={"mu1": mu1, "mu2": mu2, "s1": s1, "s2": s2})


def _beta_binomial_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    # Guarantee b0 > a0 so prior mean a0/(a0+b0) < 0.5 < k_s/n_tr; dummy k_s/n_tr can never equal post_mean.
    a0 = split_int(rng, sp, (1, 4), (5, 10))
    b0 = a0 + split_int(rng, sp, (2, 6), (7, 14))
    n_tr = split_int(rng, sp, (8, 16), (20, 40))
    k_s = n_tr // 2 + 1
    fld = (
        "field BetaConjugate {\n  a0: 1; b0: 1; k_s: 1; n_tr: 1; a1: 1; b1: 1; post_mean: 1;\n"
        f"  regime: a0 > 0; regime: b0 > 0; regime: abs(a0 - {a0}) < 1e-6; regime: abs(b0 - {b0}) < 1e-6;\n"
        f"  regime: abs(k_s - {k_s}) < 1e-6; regime: abs(n_tr - {n_tr}) < 1e-6;\n"
        "  regime: abs(a1 - (a0 + k_s)) < 1e-5; regime: abs(b1 - (b0 + n_tr - k_s)) < 1e-5;\n"
        "  regime: abs(post_mean * (a1 + b1) - a1) < 1e-5; assume: post_mean > 0;\n}"
    )
    spec = f"spec BetaConjSpec {{\n{fld}\n  system ConjugateUpdate : BetaConjugate {{\n    params: a0: 1, b0: 1, k_s: 1, n_tr: 1, a1: 1, b1: 1, post_mean: 1;\n    eq: a1 = a0 + k_s;\n    eq: b1 = b0 + n_tr - k_s;\n    eq: post_mean * (a1 + b1) = a1;\n  }}\n}}"
    ref = f"implements BetaConjSpec;\n{fld}\n  system ConjugateUpdate : BetaConjugate {{\n    params: a0 = {a0}, b0 = {b0}, k_s = {k_s}, n_tr = {n_tr}, a1 = a0 + k_s, b1 = b0 + n_tr - k_s, post_mean = a1 / (a1 + b1);\n    eq: a1 = a0 + k_s;\n    eq: b1 = b0 + n_tr - k_s;\n    eq: post_mean * (a1 + b1) = a1;\n  }}"
    d1 = ref.replace("post_mean = a1 / (a1 + b1)", "post_mean = k_s / n_tr")
    d2 = ref.replace("eq: a1 = a0 + k_s;", "eq: a1 = k_s;")
    return _mk("stat_beta_binomial_model", "physical_model", sp, idx, 4,
               f"Construct Arche `field BetaConjugate` and `system ConjugateUpdate` for `spec BetaConjSpec` with prior Beta({a0}, {b0}) and {k_s}/{n_tr} successes.",
               spec, ref, dummies=(d1, d2), params={"a0": a0, "b0": b0, "k_s": k_s, "n_tr": n_tr})


def _zscore_sign_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    mu0 = split_uniform(rng, sp, (10.0, 40.0), (50.0, 120.0), decimals=2)
    sig0 = split_uniform(rng, sp, (1.5, 5.0), (6.0, 15.0), decimals=2)
    ms, ss = fmt(mu0), fmt(sig0)
    spec = f"spec ZScoreFixSpec {{\n  fn z_std(x: 1) -> 1\n    ensures: result * {ss} + {ms} == x;\n  property: abs(z_std({fmt(mu0 + 2.0 * sig0)}) - 2) < 1e-5;\n}}"
    ref = f"implements ZScoreFixSpec;\nfn z_std(x: 1) -> 1 {{ (x - {ms}) / {ss} }}"
    starter = f"implements ZScoreFixSpec;\nfn z_std(x: 1) -> 1 {{ ({ms} - x) / {ss} }}"
    return _mk("stat_zscore_sign_bug", "bug_repair", sp, idx, 1,
               f"Fix the reversed sign in Arche `fn z_std(x: 1) -> 1` for `spec ZScoreFixSpec` (mu0={ms}, sig0={ss}).",
               spec, ref, starter=starter, entry="z_std", inputs={"x": mu0 + 2.0 * sig0}, expected=2.0,
               dummies=(f"implements ZScoreFixSpec;\nfn z_std(x: 1) -> 1 {{ x / {ss} }}",), params={"mu0": mu0, "sig0": sig0})


def _bernoulli_var_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    n0 = split_int(rng, sp, (10, 60), (70, 200))
    p1 = split_uniform(rng, sp, (0.12, 0.44), (0.56, 0.88), decimals=2)
    ps = (p1, 0.5, round(1.0 - 0.5 * p1, 3))
    outs = [math.sqrt(n0 * p * (1.0 - p)) for p in ps]
    props = "\n".join(f"  property: abs(binom_std({fmt(p)}) - {fmt(o, 9)}) < 1e-5;" for p, o in zip(ps, outs))
    spec = f"spec BinomStdSpec {{\n  fn binom_std(p_prob: 1) -> 1;\n{props}\n}}"
    ref = f"implements BinomStdSpec;\nfn binom_std(p_prob: 1) -> 1 {{ sqrt({n0} * p_prob * (1 - p_prob)) }}"
    starter = f"implements BinomStdSpec;\nfn binom_std(p_prob: 1) -> 1 {{ sqrt({n0} * p_prob) }}"
    return _mk("stat_bernoulli_var_bug", "bug_repair", sp, idx, 2,
               f"Restore the dropped (1 - p_prob) factor in Arche `fn binom_std(p_prob: 1) -> 1` for `spec BinomStdSpec` (n0={n0}, probe p={fmt(p1)}).",
               spec, ref, starter=starter, entry="binom_std", inputs={"p_prob": p1}, expected=outs[0],
               dummies=(f"implements BinomStdSpec;\nfn binom_std(p_prob: 1) -> 1 {{ {n0} * p_prob * (1 - p_prob) }}",), params={"n0": n0, "p1": p1})


def _bayes_denom_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    sens = split_uniform(rng, sp, (0.75, 0.89), (0.91, 0.98), decimals=2)
    fpr = split_uniform(rng, sp, (0.03, 0.14), (0.18, 0.35), decimals=2)
    ss, fs, pv = fmt(sens), fmt(fpr), 0.3
    exp = (sens * pv) / (sens * pv + fpr * (1.0 - pv))
    spec = f"spec BayesFixSpec {{\n  fn posterior_p(prior: 1) -> 1\n    requires: prior > 0, prior < 1\n    ensures: result * ({ss} * prior + {fs} * (1 - prior)) == {ss} * prior;\n  property: abs(posterior_p({pv}) - {fmt(exp, 9)}) < 1e-5;\n}}"
    ref = f"implements BayesFixSpec;\nfn posterior_p(prior: 1) -> 1\n  requires: prior > 0, prior < 1\n{{ ({ss} * prior) / ({ss} * prior + {fs} * (1 - prior)) }}"
    starter = f"implements BayesFixSpec;\nfn posterior_p(prior: 1) -> 1\n  requires: prior > 0, prior < 1\n{{ ({ss} * prior) / ({ss} * prior + {fs}) }}"
    return _mk("stat_bayes_denom_bug", "bug_repair", sp, idx, 3,
               f"Repair the missing (1 - prior) denominator weight in Arche `fn posterior_p(prior: 1) -> 1` for `spec BayesFixSpec` (sens={ss}, fpr={fs}).",
               spec, ref, starter=starter, entry="posterior_p", inputs={"prior": pv}, expected=exp,
               dummies=("implements BayesFixSpec;\nfn posterior_p(prior: 1) -> 1\n  requires: prior > 0, prior < 1\n{ prior }",), params={"sens": sens, "fpr": fpr})


def _entropy_sign_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    w0 = split_int(rng, sp, (2, 12), (13, 28))
    p1 = split_uniform(rng, sp, (0.12, 0.42), (0.58, 0.88), decimals=2)
    ps = (p1, 0.5, round(1.0 - 0.5 * p1, 3))
    outs = [-w0 * (p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) for p in ps]
    props = "\n".join(f"  property: abs(scaled_ent({fmt(p)}) - {fmt(o, 9)}) < 1e-5;" for p, o in zip(ps, outs))
    spec = f"spec EntropyFixSpec {{\n  fn scaled_ent(p_prob: 1) -> 1;\n{props}\n}}"
    ref = f"implements EntropyFixSpec;\nfn scaled_ent(p_prob: 1) -> 1 {{ -{w0} * (p_prob * ln(p_prob) + (1 - p_prob) * ln(1 - p_prob)) }}"
    starter = f"implements EntropyFixSpec;\nfn scaled_ent(p_prob: 1) -> 1 {{ {w0} * (p_prob * ln(p_prob) + (1 - p_prob) * ln(1 - p_prob)) }}"
    return _mk("stat_entropy_sign_bug", "bug_repair", sp, idx, 3,
               f"Fix the sign error in Arche `fn scaled_ent(p_prob: 1) -> 1` for `spec EntropyFixSpec` (w0={w0}, probe p={fmt(p1)}).",
               spec, ref, starter=starter, entry="scaled_ent", inputs={"p_prob": p1}, expected=outs[0],
               dummies=(f"implements EntropyFixSpec;\nfn scaled_ent(p_prob: 1) -> 1 {{ {w0} * p_prob * (1 - p_prob) }}",), params={"w0": w0, "p1": p1})


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("stat_var_identity_derive", DOM, SUB, "derive_proof", 2, _var_id_derive),
    make_family("stat_affine_var_derive", DOM, SUB, "derive_proof", 2, _affine_var_derive),
    make_family("stat_pooled_mean_derive", DOM, SUB, "derive_proof", 3, _pooled_mean_derive, eval_only=True),
    make_family("stat_bayes_posterior_fn", DOM, SUB, "fn_synthesis", 2, _bayes_posterior_fn),
    make_family("stat_normal_pdf_fn", DOM, SUB, "fn_synthesis", 3, _normal_pdf_fn),
    make_family("stat_list_sample_var_fn", DOM, SUB, "fn_synthesis", 3, _list_sample_var_fn),
    make_family("stat_rat_binomial_pmf_fn", DOM, SUB, "fn_synthesis", 4, _rat_binomial_pmf_fn, eval_only=True),
    make_family("stat_markov_stationary_model", DOM, SUB, "physical_model", 3, _markov_stationary_model),
    make_family("stat_gaussian_sum_model", DOM, SUB, "physical_model", 3, _gaussian_sum_model),
    make_family("stat_beta_binomial_model", DOM, SUB, "physical_model", 4, _beta_binomial_model, eval_only=True),
    make_family("stat_zscore_sign_bug", DOM, SUB, "bug_repair", 1, _zscore_sign_bug),
    make_family("stat_bernoulli_var_bug", DOM, SUB, "bug_repair", 2, _bernoulli_var_bug),
    make_family("stat_bayes_denom_bug", DOM, SUB, "bug_repair", 3, _bayes_denom_bug),
    make_family("stat_entropy_sign_bug", DOM, SUB, "bug_repair", 3, _entropy_sign_bug, eval_only=True),
)
