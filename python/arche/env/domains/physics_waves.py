"""Waves, optics, and fluid mechanics STEM RLVR task families across all four Arche archetypes.
Inputs: seeded `random.Random`, `Split`, `int` index; outputs: `FAMILIES: tuple[TaskFamily, ...]` emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, qty, split_log_uniform, split_uniform
from arche.env.domains._physics_common import DomainPack, fmt10, tol
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

_PACK = DomainPack("physics", "waves_optics_fluids")
_H = 6.62607015e-34
_C = 299792458.0
_G0 = 9.80665


def _photon_debroglie(rng: random.Random, split: Split, idx: int) -> SpecTask:
    lam = split_log_uniform(rng, split, (2e-7, 8e-7), (1e-6, 1e-5))
    exp = _H * _C / lam
    return _PACK.derive_task(
        "phys_wave_photon_debroglie", split, idx, 2, "PhotonSpec", "photon_energy", "photon_energy(lam: m) -> J",
        "lam > 0 m", "h * c / lam",
        f"abs(photon_energy({fmt(lam)} m) - {fmt10(exp)} J) < {tol(exp, floor=1e-26)} J",
        "  step freq = c / lam by: definition;\n  step E_ph = h * freq by: algebra;\n  step = h * c / lam by: algebra;\n  conclude E_ph",
        "  step freq = c / lam by: definition;\n  step E_ph = 2 * h * freq by: algebra;\n  conclude E_ph",
        f"Write an Arche `derive photon_energy(lam: m) -> J` using built-in `h` and `c` for `PhotonSpec` (probe lam={fmt(lam)} m).",
        {"lam": qty(lam, "m")}, exp, {"lam": lam},
    )


def _thin_lens(rng: random.Random, split: Split, idx: int) -> SpecTask:
    do = split_uniform(rng, split, (0.2, 1.0), (1.5, 5.0))
    di = split_uniform(rng, split, (0.15, 0.8), (1.2, 4.0))
    exp = (do * di) / (do + di)
    return _PACK.derive_task(
        "phys_wave_thin_lens", split, idx, 3, "ThinLensSpec", "focal_len", "focal_len(d_o: m, d_i: m) -> m",
        "d_o > 0 m, d_i > 0 m", "d_o * d_i / (d_o + d_i)",
        f"abs(focal_len({fmt(do)} m, {fmt(di)} m) - {fmt10(exp)} m) < {tol(exp)} m",
        "  step num = d_o * d_i by: definition;\n  step den = d_o + d_i by: definition;\n  step f_l = num / den by: algebra;\n  step = d_o * d_i / (d_o + d_i) by: algebra;\n  conclude f_l",
        "  step num = d_o * d_i by: definition;\n  step den = 2 * (d_o + d_i) by: definition;\n  step f_l = num / den by: algebra;\n  conclude f_l",
        f"Author an Arche `derive focal_len(d_o: m, d_i: m) -> m` proving thin-lens focal length under `ThinLensSpec` (d_o={fmt(do)} m, d_i={fmt(di)} m).",
        {"d_o": qty(do, "m"), "d_i": qty(di, "m")}, exp, {"d_o": do, "d_i": di},
    )


def _doppler_shift(rng: random.Random, split: Split, idx: int) -> SpecTask:
    fs = split_uniform(rng, split, (200.0, 800.0), (1000.0, 3000.0))
    vw = split_uniform(rng, split, (330.0, 350.0), (1450.0, 1550.0))
    vo = split_uniform(rng, split, (2.0, 15.0), (20.0, 60.0))
    vs = split_uniform(rng, split, (5.0, 25.0), (30.0, 90.0))
    exp = fs * (vw + vo) / (vw + vs)
    return _PACK.derive_task(
        "phys_wave_doppler_shift", split, idx, 3, "DopplerSpec", "doppler_freq",
        "doppler_freq(f_s: Hz, v_w: m/s, v_o: m/s, v_src: m/s) -> Hz",
        "f_s > 0 Hz, v_w > 0 m/s, v_o >= 0 m/s, v_src >= 0 m/s",
        "f_s * (v_w + v_o) / (v_w + v_src)",
        f"abs(doppler_freq({fmt(fs)} Hz, {fmt(vw)} m/s, {fmt(vo)} m/s, {fmt(vs)} m/s) - {fmt10(exp)} Hz) < {tol(exp)} Hz",
        "  step ratio = (v_w + v_o) / (v_w + v_src) by: definition;\n  step f_obs = f_s * ratio by: algebra;\n  step = f_s * (v_w + v_o) / (v_w + v_src) by: algebra;\n  conclude f_obs",
        "  step ratio = (v_w + v_o) / (v_w + 2 * v_src) by: definition;\n  step f_obs = f_s * ratio by: algebra;\n  conclude f_obs",
        f"Write an Arche `derive doppler_freq(f_s: Hz, v_w: m/s, v_o: m/s, v_src: m/s) -> Hz` for a receding source under `DopplerSpec` (f_s={fmt(fs)} Hz, v_w={fmt(vw)} m/s, v_o={fmt(vo)} m/s, v_src={fmt(vs)} m/s).",
        {"f_s": qty(fs, "Hz"), "v_w": qty(vw, "m/s"), "v_o": qty(vo, "m/s"), "v_src": qty(vs, "m/s")}, exp,
        {"f_s": fs, "v_w": vw, "v_o": vo, "v_src": vs},
    )


def _poiseuille_drop(rng: random.Random, split: Split, idx: int) -> SpecTask:
    mu = split_log_uniform(rng, split, (5e-4, 2e-3), (3e-3, 2e-2))
    ln = split_uniform(rng, split, (0.5, 3.0), (4.0, 12.0))
    vm = split_uniform(rng, split, (0.05, 0.3), (0.4, 1.2))
    d = split_uniform(rng, split, (0.004, 0.01), (0.015, 0.04))
    dp = 32.0 * mu * ln * vm / (d * d)
    spec = (
        "spec PoiseuilleSpec {\n  fn pipe_drop(mu_v: Pa*s, len_p: m, v_m: m/s, diam: m) -> Pa\n"
        "    requires: mu_v > 0 Pa*s, len_p > 0 m, v_m >= 0 m/s, diam > 0 m ensures: result * diam^2 == 32 * mu_v * len_p * v_m;\n"
        f"  property: abs(pipe_drop({fmt(mu)} Pa*s, {fmt(ln)} m, {fmt(vm)} m/s, {fmt(d)} m) - {fmt10(dp)} Pa) < {tol(dp)} Pa;\n}}"
    )
    ref = "implements PoiseuilleSpec;\nfn pipe_drop(mu_v: Pa*s, len_p: m, v_m: m/s, diam: m) -> Pa { 32 * mu_v * len_p * v_m / diam^2 }"
    d1 = "implements PoiseuilleSpec;\nfn pipe_drop(mu_v: Pa*s, len_p: m, v_m: m/s, diam: m) -> Pa { 16 * mu_v * len_p * v_m / diam^2 }"
    d2 = "implements PoiseuilleSpec;\nfn pipe_drop(mu_v: Pa*s, len_p: m, v_m: m/s, diam: m) -> Pa { 32 * mu_v * v_m / diam }"
    return _PACK.task(
        "phys_wave_poiseuille_drop", "fn_synthesis", split, idx, 2,
        f"Synthesize `fn pipe_drop(mu_v: Pa*s, len_p: m, v_m: m/s, diam: m) -> Pa` for Hagen-Poiseuille pressure drop under `PoiseuilleSpec` (mu_v={fmt(mu)} Pa*s, len_p={fmt(ln)} m, v_m={fmt(vm)} m/s, diam={fmt(d)} m).",
        spec, ref, entry_fn="pipe_drop",
        sample_inputs={"mu_v": qty(mu, "Pa*s"), "len_p": qty(ln, "m"), "v_m": qty(vm, "m/s"), "diam": qty(d, "m")},
        expected_output=dp, dummy_candidates=(d1, d2), parameters={"mu_v": mu, "len_p": ln, "v_m": vm, "diam": d},
    )


def _snell_root(rng: random.Random, split: Split, idx: int) -> SpecTask:
    n1 = split_uniform(rng, split, (1.0, 1.25), (1.3, 1.45))
    n2 = split_uniform(rng, split, (1.5, 1.8), (1.9, 2.4))
    th1 = split_uniform(rng, split, (0.2, 0.7), (0.8, 1.2))
    th2, th2_b = math.asin(n1 * math.sin(th1) / n2), math.asin(n1 * math.sin(0.5 * th1) / n2)
    spec = (
        "spec SnellRootSpec {\n  fn refract_angle(n1: 1, th1: rad, n2: 1) -> rad;\n"
        f"  property: abs(refract_angle({fmt(n1)}, {fmt(th1)} rad, {fmt(n2)}) - {fmt10(th2)} rad) < 1e-4 rad;\n"
        f"  property: abs(refract_angle({fmt(n1)}, {fmt(0.5 * th1)} rad, {fmt(n2)}) - {fmt10(th2_b)} rad) < 1e-4 rad;\n"
        f"  property: abs(refract_angle({fmt(n1)}, 0 rad, {fmt(n2)}) - 0 rad) < 1e-4 rad;\n}}"
    )
    ref = "implements SnellRootSpec;\nfn refract_angle(n1: 1, th1: rad, n2: 1) -> rad { solve_root(|th: rad| n2 * sin(th) - n1 * sin(th1), 0 rad, 1.5 rad, 1e-10 rad) }"
    d1 = "implements SnellRootSpec;\nfn refract_angle(n1: 1, th1: rad, n2: 1) -> rad { th1 * n1 / n2 }"
    d2 = "implements SnellRootSpec;\nfn refract_angle(n1: 1, th1: rad, n2: 1) -> rad { th1 }"
    return _PACK.task(
        "phys_wave_snell_root", "fn_synthesis", split, idx, 4,
        f"Implement `fn refract_angle(n1: 1, th1: rad, n2: 1) -> rad` using Arche `solve_root` on Snell's law for `SnellRootSpec` (n1={fmt(n1)}, th1={fmt(th1)} rad, n2={fmt(n2)}).",
        spec, ref, entry_fn="refract_angle", sample_inputs={"n1": n1, "th1": qty(th1, "rad"), "n2": n2},
        expected_output=th2, dummy_candidates=(d1, d2), parameters={"n1": n1, "th1": th1, "n2": n2},
    )


def _weir_head_scaling(rng: random.Random, split: Split, idx: int) -> SpecTask:
    h1 = split_uniform(rng, split, (0.2, 1.5), (2.0, 6.0))
    exp = h1 ** 1.5
    spec = (
        "spec WeirScaleSpec {\n  fn weir_head(h_w: m) -> m^(3/2) requires: h_w > 0 m ensures: result^2 == h_w^3;\n"
        f"  property: abs(weir_head({fmt(h1)} m) - {fmt10(exp)} m^(3/2)) < {tol(exp)} m^(3/2);\n}}"
    )
    ref = "implements WeirScaleSpec;\nfn weir_head(h_w: m) -> m^(3/2) { h_w^(3/2) }"
    d1 = "implements WeirScaleSpec;\nfn weir_head(h_w: m) -> m^(3/2) { 2 * h_w^(3/2) }"
    d2 = "implements WeirScaleSpec;\nfn weir_head(h_w: m) -> m^(3/2) { 0.5 * h_w^(3/2) }"
    return _PACK.task(
        "phys_wave_weir_head_scaling", "fn_synthesis", split, idx, 3,
        f"Implement `fn weir_head(h_w: m) -> m^(3/2)` using Arche rational SI dimensions for open-channel weir scaling under `WeirScaleSpec` (h_w={fmt(h1)} m).",
        spec, ref, entry_fn="weir_head", sample_inputs={"h_w": qty(h1, "m")},
        expected_output=exp, dummy_candidates=(d1, d2), parameters={"h_w": h1},
    )


def _laminar_pipe_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    vm = split_uniform(rng, split, (0.08, 0.25), (0.3, 0.45))
    d = split_uniform(rng, split, (0.002, 0.004), (0.0042, 0.0048))
    ln = split_uniform(rng, split, (0.5, 2.0), (2.5, 6.0))
    fld = "field PipeFlow { rho: kg/m^3; mu_v: Pa*s; c_snd: m/s; D_p: m; L_p: m; v_m: m/s; Re: 1; Ma: 1; delta_P: Pa; regime: rho > 0; regime: mu_v > 0; regime: D_p > 0; regime: L_p > 0; assume: Re < 2300; assume: Ma < 0.3; }\n"
    pvals = f"rho = 998 kg/m^3, mu_v = 1e-3 Pa*s, c_snd = 1480 m/s, D_p = {fmt(d)} m, L_p = {fmt(ln)} m, v_m = {fmt(vm)} m/s, Re = rho * v_m * D_p / mu_v, Ma = v_m / c_snd, delta_P = 32 * mu_v * L_p * v_m / D_p^2"
    eqs = "  eq: Re * mu_v = rho * v_m * D_p;\n  eq: Ma * c_snd = v_m;\n  eq: delta_P * D_p^2 = 32 * mu_v * L_p * v_m;"
    inv = f"  invariant: D_p == {fmt(d)} m;\n  invariant: L_p == {fmt(ln)} m;\n  invariant: v_m == {fmt(vm)} m/s;\n  invariant: abs(delta_P - 32 * mu_v * L_p * v_m / D_p^2) < 1e-2 Pa;"
    ref = f"implements LaminarPipeSpec;\n{fld}system WaterPipe : PipeFlow {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_wave_laminar_pipe_model", split, idx, 2, "LaminarPipeSpec", fld, "WaterPipe", "PipeFlow",
        "rho: kg/m^3, mu_v: Pa*s, c_snd: m/s, D_p: m, L_p: m, v_m: m/s, Re: 1, Ma: 1, delta_P: Pa", pvals, eqs, inv,
        f"Build `field PipeFlow` and `system WaterPipe` satisfying `LaminarPipeSpec` (`Re < 2300`, `Ma < 0.3`) for D_p={fmt(d)} m, L_p={fmt(ln)} m, v_m={fmt(vm)} m/s.",
        ref.replace(f"v_m = {fmt(vm)} m/s", "v_m = 5 m/s"), ref.replace("assume: Re < 2300;", "assume: Re < 10000;"),
        {"D_p": d, "L_p": ln, "v_m": vm},
    )


def _bernoulli_pipe_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    p1 = split_uniform(rng, split, (1.1e5, 1.8e5), (2.0e5, 3.5e5))
    v1 = split_uniform(rng, split, (1.0, 4.0), (5.0, 9.0))
    v2 = split_uniform(rng, split, (2.0, 6.0), (8.0, 12.0))
    fld = "field InviscidPipe { rho: kg/m^3; c_snd: m/s; P1: Pa; P2: Pa; v1: m/s; v2: m/s; Ma: 1; regime: rho > 0; regime: P1 > 0; regime: P2 > 0; assume: Ma < 0.3; }\n"
    pvals = f"rho = 998 kg/m^3, c_snd = 1480 m/s, P1 = {fmt(p1)} Pa, v1 = {fmt(v1)} m/s, v2 = {fmt(v2)} m/s, Ma = v2 / c_snd, P2 = P1 + 0.5 * rho * (v1^2 - v2^2)"
    eqs = "  eq: P1 + 0.5 * rho * v1^2 = P2 + 0.5 * rho * v2^2;"
    inv = f"  invariant: P1 == {fmt(p1)} Pa;\n  invariant: v1 == {fmt(v1)} m/s;\n  invariant: v2 == {fmt(v2)} m/s;\n  invariant: abs(P2 - (P1 + 0.5 * rho * (v1^2 - v2^2))) < 1e-1 Pa;"
    ref = f"implements BernoulliSpec;\n{fld}system Venturi : InviscidPipe {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_wave_bernoulli_pipe_model", split, idx, 3, "BernoulliSpec", fld, "Venturi", "InviscidPipe",
        "rho: kg/m^3, c_snd: m/s, P1: Pa, P2: Pa, v1: m/s, v2: m/s, Ma: 1", pvals, eqs, inv,
        f"Model `field InviscidPipe` and `system Venturi` satisfying Bernoulli's equation under `BernoulliSpec` for P1={fmt(p1)} Pa, v1={fmt(v1)} m/s, v2={fmt(v2)} m/s.",
        ref.replace("(v1^2 - v2^2)", "(v2^2 - v1^2)"), ref.replace("Ma = v2 / c_snd", "Ma = 0.5"),
        {"P1": p1, "v1": v1, "v2": v2},
    )


def _ray_optics_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    fl = split_uniform(rng, split, (0.05, 0.2), (0.25, 0.6))
    do = split_uniform(rng, split, (0.3, 1.0), (1.2, 3.0))
    lam = split_log_uniform(rng, split, (4e-7, 6e-7), (6.5e-7, 9e-7))
    fld = "field RayOptics { n_idx: 1; f_l: m; d_o: m; d_i: m; lam: m; ap: m; regime: n_idx >= 1; regime: d_o > 0; regime: d_i > 0; assume: lam < 0.01 * ap; }\n"
    pvals = f"n_idx = 1.5, f_l = {fmt(fl)} m, d_o = {fmt(do)} m, d_i = f_l * d_o / (d_o - f_l), lam = {fmt(lam)} m, ap = 0.02 m"
    eqs = "  eq: 1 / d_i + 1 / d_o = 1 / f_l;"
    inv = f"  invariant: f_l == {fmt(fl)} m;\n  invariant: d_o == {fmt(do)} m;\n  invariant: lam == {fmt(lam)} m;\n  invariant: abs(d_i - f_l * d_o / (d_o - f_l)) < 1e-5 m;"
    ref = f"implements LensBenchSpec;\n{fld}system LensBench : RayOptics {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_wave_ray_optics_model", split, idx, 3, "LensBenchSpec", fld, "LensBench", "RayOptics",
        "n_idx: 1, f_l: m, d_o: m, d_i: m, lam: m, ap: m", pvals, eqs, inv,
        f"Define `field RayOptics` and `system LensBench` for `LensBenchSpec` (`lam < 0.01 * ap`) at f_l={fmt(fl)} m, d_o={fmt(do)} m, lam={fmt(lam)} m.",
        ref.replace("ap = 0.02 m", "ap = 1e-6 m"), ref.replace("d_i = f_l * d_o / (d_o - f_l)", "d_i = f_l + d_o"),
        {"f_l": fl, "d_o": do, "lam": lam},
    )


def _acoustic_medium_model(rng: random.Random, split: Split, idx: int) -> SpecTask:
    freq = split_uniform(rng, split, (100.0, 600.0), (800.0, 2500.0))
    vw = split_uniform(rng, split, (330.0, 355.0), (1450.0, 1550.0))
    fld = "field AcousticWave { freq: Hz; lam: m; v_w: m/s; k_w: 1/m; regime: freq > 0; regime: lam > 0; regime: v_w > 0; assume: v_w <= c; }\n"
    pvals = f"freq = {fmt(freq)} Hz, v_w = {fmt(vw)} m/s, lam = v_w / freq, k_w = 2 * pi / lam"
    eqs = "  eq: v_w = freq * lam;\n  eq: k_w * lam = 2 * pi;"
    inv = f"  invariant: freq == {fmt(freq)} Hz;\n  invariant: v_w == {fmt(vw)} m/s;\n  invariant: abs(lam - v_w / freq) < 1e-5 m;"
    ref = f"implements AcousticSpec;\n{fld}system SoundMode : AcousticWave {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_wave_acoustic_medium_model", split, idx, 2, "AcousticSpec", fld, "SoundMode", "AcousticWave",
        "freq: Hz, lam: m, v_w: m/s, k_w: 1/m", pvals, eqs, inv,
        f"Construct `field AcousticWave` and `system SoundMode` under `AcousticSpec` with freq={fmt(freq)} Hz, v_w={fmt(vw)} m/s.",
        ref.replace("lam = v_w / freq", "lam = v_w * freq * 1 s^2"), ref.replace("assume: v_w <= c;", ""),
        {"freq": freq, "v_w": vw},
    )


def _repair_doppler_sign(rng: random.Random, split: Split, idx: int) -> SpecTask:
    fs = split_uniform(rng, split, (300.0, 700.0), (900.0, 2000.0))
    vw = split_uniform(rng, split, (335.0, 348.0), (1470.0, 1520.0))
    vs = split_uniform(rng, split, (10.0, 30.0), (40.0, 80.0))
    exp = fs * vw / (vw + vs)
    return _PACK.fn_task(
        "phys_wave_repair_doppler_sign", split, idx, 2, "DopplerRepairSpec", "receding_freq",
        "receding_freq(f_s: Hz, v_w: m/s, v_src: m/s) -> Hz",
        "f_s > 0 Hz, v_w > 0 m/s, v_src > 0 m/s", "result * (v_w + v_src) == f_s * v_w",
        f"abs(receding_freq({fmt(fs)} Hz, {fmt(vw)} m/s, {fmt(vs)} m/s) - {fmt10(exp)} Hz) < {tol(exp)} Hz",
        "f_s * v_w / (v_w + v_src)", "f_s * v_w / (v_w - v_src)", "f_s",
        f"Fix the denominator sign bug in `fn receding_freq(f_s: Hz, v_w: m/s, v_src: m/s) -> Hz` under `DopplerRepairSpec` (f_s={fmt(fs)} Hz, v_w={fmt(vw)} m/s, v_src={fmt(vs)} m/s).",
        {"f_s": qty(fs, "Hz"), "v_w": qty(vw, "m/s"), "v_src": qty(vs, "m/s")}, exp,
        {"f_s": fs, "v_w": vw, "v_src": vs}, is_repair=True,
    )


def _repair_laminar_re(rng: random.Random, split: Split, idx: int) -> SpecTask:
    d = split_uniform(rng, split, (0.002, 0.0035), (0.004, 0.005))
    v_ok = split_uniform(rng, split, (0.1, 0.25), (0.3, 0.42))
    fld = "field TubeFlow { rho: kg/m^3; mu_v: Pa*s; D_p: m; v_m: m/s; Re: 1; regime: rho > 0; regime: mu_v > 0; regime: D_p > 0; assume: Re < 2300; }\n"
    pvals = f"rho = 998 kg/m^3, mu_v = 1e-3 Pa*s, D_p = {fmt(d)} m, v_m = {fmt(v_ok)} m/s, Re = rho * v_m * D_p / mu_v"
    eqs = "  eq: Re * mu_v = rho * v_m * D_p;"
    inv = f"  invariant: D_p == {fmt(d)} m;\n  invariant: v_m == {fmt(v_ok)} m/s;\n  invariant: abs(Re - rho * v_m * D_p / mu_v) < 1e-3;"
    ref = f"implements TubeRepairSpec;\n{fld}system Pipe : TubeFlow {{ params: {pvals};\n{eqs}\n}}"
    return _PACK.model_task(
        "phys_wave_repair_laminar_re", split, idx, 3, "TubeRepairSpec", fld, "Pipe", "TubeFlow",
        "rho: kg/m^3, mu_v: Pa*s, D_p: m, v_m: m/s, Re: 1", pvals, eqs, inv,
        f"Repair the turbulent velocity violating `assume: Re < 2300` in `system Pipe : TubeFlow` for `TubeRepairSpec` (D_p={fmt(d)} m, target v_m={fmt(v_ok)} m/s).",
        ref.replace(f"v_m = {fmt(v_ok)} m/s", "v_m = 3.5 m/s"), ref.replace("assume: Re < 2300;", "assume: Re < 50000;"),
        {"D_p": d, "v_m": v_ok}, is_repair=True,
    )


def _repair_wave_unit(rng: random.Random, split: Split, idx: int) -> SpecTask:
    ten = split_uniform(rng, split, (10.0, 80.0), (100.0, 400.0))
    mu = split_log_uniform(rng, split, (1e-3, 1e-2), (2e-2, 1e-1))
    exp = math.sqrt(ten / mu)
    spec = (
        "spec StringSpeedSpec {\n  fn string_speed(tension: N, mu_lin: kg/m) -> m/s requires: tension > 0 N, mu_lin > 0 kg/m ensures: result^2 * mu_lin == tension;\n"
        f"  property: abs(string_speed({fmt(ten)} N, {fmt(mu)} kg/m) - {fmt10(exp)} m/s) < {tol(exp)} m/s;\n}}"
    )
    starter = "implements StringSpeedSpec;\nfn string_speed(tension: N, mu_lin: kg/m) -> m/s { tension / mu_lin }"
    ref = "implements StringSpeedSpec;\nfn string_speed(tension: N, mu_lin: kg/m) -> m/s { sqrt(tension / mu_lin) }"
    d1 = "implements StringSpeedSpec;\nfn string_speed(tension: N, mu_lin: kg/m) -> m/s { 2 * sqrt(tension / mu_lin) }"
    return _PACK.task(
        "phys_wave_repair_wave_unit", "bug_repair", split, idx, 2,
        f"Repair the dimensional error in `fn string_speed(tension: N, mu_lin: kg/m) -> m/s` against `StringSpeedSpec` (tension={fmt(ten)} N, mu_lin={fmt(mu)} kg/m).",
        spec, ref, starter_source=starter, entry_fn="string_speed",
        sample_inputs={"tension": qty(ten, "N"), "mu_lin": qty(mu, "kg/m")},
        expected_output=exp, dummy_candidates=(d1,), parameters={"tension": ten, "mu_lin": mu},
    )


def _repair_bernoulli_derive(rng: random.Random, split: Split, idx: int) -> SpecTask:
    hc = split_uniform(rng, split, (0.5, 5.0), (8.0, 30.0))
    exp = math.sqrt(2 * _G0 * hc)
    return _PACK.derive_task(
        "phys_wave_repair_bernoulli_derive", split, idx, 4, "TorricelliSpec", "efflux_speed", "efflux_speed(h_col: m) -> m/s",
        "h_col > 0 m", "sqrt(2 * g_0 * h_col)",
        f"abs(efflux_speed({fmt(hc)} m) - {fmt10(exp)} m/s) < {tol(exp)} m/s",
        "  step v_sq = 2 * g_0 * h_col by: definition;\n  step v_out = sqrt(v_sq) by: algebra;\n  step = sqrt(2 * g_0 * h_col) by: algebra;\n  conclude v_out",
        "  step v_sq = g_0 * h_col by: definition;\n  step v_out = sqrt(v_sq) by: algebra;\n  step = sqrt(2 * g_0 * h_col) by: algebra;\n  conclude v_out",
        f"Repair the missing factor in `derive efflux_speed(h_col: m) -> m/s` using built-in `g_0` for `TorricelliSpec` (h_col={fmt(hc)} m).",
        {"h_col": qty(hc, "m")}, exp, {"h_col": hc}, is_repair=True,
    )


FAMILIES: tuple[TaskFamily, ...] = (
    _PACK.fam("phys_wave_photon_debroglie", "derive_proof", 2, _photon_debroglie),
    _PACK.fam("phys_wave_thin_lens", "derive_proof", 3, _thin_lens),
    _PACK.fam("phys_wave_doppler_shift", "derive_proof", 3, _doppler_shift, eval_only=True),
    _PACK.fam("phys_wave_poiseuille_drop", "fn_synthesis", 2, _poiseuille_drop),
    _PACK.fam("phys_wave_snell_root", "fn_synthesis", 4, _snell_root),
    _PACK.fam("phys_wave_weir_head_scaling", "fn_synthesis", 3, _weir_head_scaling, eval_only=True),
    _PACK.fam("phys_wave_laminar_pipe_model", "physical_model", 2, _laminar_pipe_model),
    _PACK.fam("phys_wave_bernoulli_pipe_model", "physical_model", 3, _bernoulli_pipe_model),
    _PACK.fam("phys_wave_ray_optics_model", "physical_model", 3, _ray_optics_model),
    _PACK.fam("phys_wave_acoustic_medium_model", "physical_model", 2, _acoustic_medium_model),
    _PACK.fam("phys_wave_repair_doppler_sign", "bug_repair", 2, _repair_doppler_sign),
    _PACK.fam("phys_wave_repair_laminar_re", "bug_repair", 3, _repair_laminar_re),
    _PACK.fam("phys_wave_repair_wave_unit", "bug_repair", 2, _repair_wave_unit),
    _PACK.fam("phys_wave_repair_bernoulli_derive", "bug_repair", 4, _repair_bernoulli_derive, eval_only=True),
)
