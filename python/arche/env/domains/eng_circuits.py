"""Engineering domain pack for linear circuits, AC impedance, nodal solvers, and Kirchhoff conservation.
Inputs: `random.Random`, `Split`, `instance_idx`; outputs: 10 `TaskFamily` builders emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_int, split_log_uniform, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "engineering", "circuits_signals"


def _vd_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    v_min = split_uniform(rng, sp, (1.0, 12.0), (15.0, 48.0), decimals=2)
    r_min = split_log_uniform(rng, sp, (10.0, 200.0), (300.0, 2000.0), sig=4)
    v_s, r1_s, r2_s = round(v_min * 2.0, 2), round(r_min * 2.0, 2), round(r_min * 3.0, 2)
    spec = (
        f"spec VoltDivSpec {{\n  derive v_out(v_in: V, r1: Ohm, r2: Ohm) -> V\n"
        f"    requires: v_in > {fmt(v_min)} V, r1 > {fmt(r_min)} Ohm, r2 > {fmt(r_min)} Ohm\n"
        f"    ensures: result == v_in * r2 / (r1 + r2);\n}}"
    )
    ref = (
        f"implements VoltDivSpec;\nderive v_out(v_in: V, r1: Ohm, r2: Ohm) -> V\n"
        f"  requires: v_in > {fmt(v_min)} V, r1 > {fmt(r_min)} Ohm, r2 > {fmt(r_min)} Ohm\n"
        f"  ensures: result == v_in * r2 / (r1 + r2)\n{{\n"
        f"  step i_loop = v_in / (r1 + r2)      by: definition;\n"
        f"  step vo     = i_loop * r2           by: algebra;\n"
        f"  step        = v_in * r2 / (r1 + r2) by: algebra;\n  conclude vo\n}}"
    )
    d1 = f"implements VoltDivSpec;\nderive v_out(v_in: V, r1: Ohm, r2: Ohm) -> V\n  requires: v_in > {fmt(v_min)} V, r1 > {fmt(r_min)} Ohm, r2 > {fmt(r_min)} Ohm {{\n  step vo = v_in * r1 / (r1 + r2) by: definition;\n  conclude vo\n}}"
    d2 = f"implements VoltDivSpec;\nderive v_out(v_in: V, r1: Ohm, r2: Ohm) -> V\n  requires: v_in > {fmt(v_min)} V, r1 > {fmt(r_min)} Ohm, r2 > {fmt(r_min)} Ohm {{\n  step vo = v_in * r2 / (r1 + r2) by: definition;\n  conclude vo\n}}"
    return make_task(
        family_id="eng_circ_voltage_divider_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Implement `VoltDivSpec` with a `derive` proof of resistive divider output voltage `v_out` for `v_in > {fmt(v_min)} V` and resistors above `{fmt(r_min)} Ohm`.",
        spec_source=spec, reference_source=ref, entry_fn="v_out",
        sample_inputs={"v_in": qty(v_s, "V"), "r1": qty(r1_s, "Ohm"), "r2": qty(r2_s, "Ohm")},
        expected_output=v_s * r2_s / (r1_s + r2_s), dummy_candidates=(d1, d2),
        parameters={"v_min": v_min, "r_min": r_min},
    )


def _par_res_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    r_lo = split_log_uniform(rng, sp, (5.0, 150.0), (250.0, 2500.0), sig=4)
    r1_s, r2_s = round(r_lo * 2.0, 2), round(r_lo * 4.0, 2)
    spec = (
        f"spec ParResSpec {{\n  derive r_parallel(r1: Ohm, r2: Ohm) -> Ohm\n"
        f"    requires: r1 > {fmt(r_lo)} Ohm, r2 > {fmt(r_lo)} Ohm\n"
        f"    ensures: result == (r1 * r2) / (r1 + r2);\n}}"
    )
    ref = (
        f"implements ParResSpec;\nderive r_parallel(r1: Ohm, r2: Ohm) -> Ohm\n"
        f"  requires: r1 > {fmt(r_lo)} Ohm, r2 > {fmt(r_lo)} Ohm\n"
        f"  ensures: result == (r1 * r2) / (r1 + r2)\n{{\n"
        f"  step g_eq = 1 / r1 + 1 / r2       by: definition;\n"
        f"  step r_eq = 1 / g_eq              by: definition;\n"
        f"  step      = (r1 * r2) / (r1 + r2) by: algebra;\n  conclude r_eq\n}}"
    )
    d1 = f"implements ParResSpec;\nderive r_parallel(r1: Ohm, r2: Ohm) -> Ohm\n  requires: r1 > {fmt(r_lo)} Ohm, r2 > {fmt(r_lo)} Ohm {{\n  step r_eq = r1 + r2 by: definition;\n  conclude r_eq\n}}"
    d2 = f"implements ParResSpec;\nderive r_parallel(r1: Ohm, r2: Ohm) -> Ohm\n  requires: r1 > {fmt(r_lo)} Ohm, r2 > {fmt(r_lo)} Ohm {{\n  step r_eq = (r1 * r2) / (r1 + r2) by: definition;\n  conclude r_eq\n}}"
    return make_task(
        family_id="eng_circ_parallel_res_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Implement `ParResSpec` with a `derive` proof deriving equivalent parallel resistance `r_parallel` from branch conductances for `r1, r2 > {fmt(r_lo)} Ohm`.",
        spec_source=spec, reference_source=ref, entry_fn="r_parallel",
        sample_inputs={"r1": qty(r1_s, "Ohm"), "r2": qty(r2_s, "Ohm")},
        expected_output=(r1_s * r2_s) / (r1_s + r2_s), dummy_candidates=(d1, d2),
        parameters={"r_lo": r_lo},
    )


def _rc_ode_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    v_lo = split_uniform(rng, sp, (1.0, 5.0), (6.0, 24.0), decimals=2)
    r_lo = split_log_uniform(rng, sp, (100.0, 500.0), (800.0, 5000.0), sig=4)
    c_lo = split_log_uniform(rng, sp, (1e-6, 1e-5), (2e-5, 2e-4), sig=4)
    v_s, r_s, c_s = round(v_lo * 2.0, 2), round(r_lo * 2.0, 2), c_lo * 2.0
    t_s = r_s * c_s
    spec = (
        f"spec RcOdeSpec {{\n  derive rc_voltage(v0: V, r_ohm: Ohm, c_cap: F, t: s) -> V\n"
        f"    requires: v0 > {fmt(v_lo)} V, r_ohm > {fmt(r_lo)} Ohm, c_cap > {fmt(c_lo)} F\n"
        f"    ensures: result == v0 * exp(-t / (r_ohm * c_cap));\n}}"
    )
    ref = (
        f"implements RcOdeSpec;\nderive rc_voltage(v0: V, r_ohm: Ohm, c_cap: F, t: s) -> V\n"
        f"  requires: v0 > {fmt(v_lo)} V, r_ohm > {fmt(r_lo)} Ohm, c_cap > {fmt(c_lo)} F\n"
        f"  ensures: result == v0 * exp(-t / (r_ohm * c_cap))\n{{\n"
        f"  step v_cap = v0 * exp(-t / (r_ohm * c_cap)) by: definition;\n"
        f"  step ddt(v_cap) == -v_cap / (r_ohm * c_cap) by: calculus;\n  conclude v_cap\n}}"
    )
    d1 = f"implements RcOdeSpec;\nderive rc_voltage(v0: V, r_ohm: Ohm, c_cap: F, t: s) -> V\n  requires: v0 > {fmt(v_lo)} V, r_ohm > {fmt(r_lo)} Ohm, c_cap > {fmt(c_lo)} F {{\n  step v_cap = v0 * exp(t / (r_ohm * c_cap)) by: definition;\n  step ddt(v_cap) == -v_cap / (r_ohm * c_cap) by: calculus;\n  conclude v_cap\n}}"
    d2 = f"implements RcOdeSpec;\nderive rc_voltage(v0: V, r_ohm: Ohm, c_cap: F, t: s) -> V\n  requires: v0 > {fmt(v_lo)} V, r_ohm > {fmt(r_lo)} Ohm, c_cap > {fmt(c_lo)} F {{\n  step v_cap = v0 * exp(-t / (r_ohm * c_cap)) by: definition;\n  conclude v_cap\n}}"
    return make_task(
        family_id="eng_circ_rc_ode_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=4,
        prompt=f"Implement `RcOdeSpec` with a `derive` block proving via `ddt` and `by: calculus` that `rc_voltage` solves the RC discharge ODE for `v0 > {fmt(v_lo)} V`, `r_ohm > {fmt(r_lo)} Ohm`, `c_cap > {fmt(c_lo)} F`.",
        spec_source=spec, reference_source=ref, entry_fn="rc_voltage",
        sample_inputs={"v0": qty(v_s, "V"), "r_ohm": qty(r_s, "Ohm"), "c_cap": qty(c_s, "F"), "t": qty(t_s, "s")},
        expected_output=v_s * math.exp(-1.0), dummy_candidates=(d1, d2),
        parameters={"v_lo": v_lo, "r_lo": r_lo, "c_lo": c_lo},
    )


def _ac_imp_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    r_v = split_uniform(rng, sp, (10.0, 80.0), (100.0, 400.0), decimals=2)
    l_v = split_uniform(rng, sp, (0.005, 0.04), (0.05, 0.2), decimals=4)
    c_v = split_log_uniform(rng, sp, (1e-5, 1e-4), (2e-4, 2e-3), sig=4)
    w_v = split_uniform(rng, sp, (50.0, 200.0), (250.0, 1000.0), decimals=2)
    cases = [(r_v, l_v, c_v, w_v), (round(r_v * 1.5, 2), l_v, c_v, round(w_v * 2.0, 2)), (round(r_v * 0.5, 2), round(l_v * 2.0, 4), c_v, w_v)]
    props = []
    for rv, lv, cv, wv in cases:
        im_v = wv * lv - 1.0 / (wv * cv)
        props.append(f"  property: abs(re(series_z({fmt(rv)} Ohm, {fmt(lv)} H, {fmt(cv)} F, {fmt(wv)} rad/s)) - {fmt(rv)} Ohm) < 1e-4 Ohm && abs(im(series_z({fmt(rv)} Ohm, {fmt(lv)} H, {fmt(cv)} F, {fmt(wv)} rad/s)) - ({fmt(im_v, 10)} Ohm)) < 1e-3 Ohm;")
    spec = "spec AcImpSpec {\n  fn series_z(r_ohm: Ohm, l_ind: H, c_cap: F, omega: rad/s) -> complex<Ohm>;\n" + "\n".join(props) + "\n}"
    ref = "implements AcImpSpec;\nfn series_z(r_ohm: Ohm, l_ind: H, c_cap: F, omega: rad/s) -> complex<Ohm> {\n  complex(r_ohm, omega * l_ind - 1 / (omega * c_cap))\n}"
    d1 = "implements AcImpSpec;\nfn series_z(r_ohm: Ohm, l_ind: H, c_cap: F, omega: rad/s) -> complex<Ohm> {\n  complex(r_ohm, omega * l_ind + 1 / (omega * c_cap))\n}"
    d2 = "implements AcImpSpec;\nfn series_z(r_ohm: Ohm, l_ind: H, c_cap: F, omega: rad/s) -> complex<Ohm> {\n  complex(r_ohm, 0 Ohm)\n}"
    return make_task(
        family_id="eng_circ_ac_series_impedance_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Synthesize `fn series_z` implementing `AcImpSpec` returning `complex<Ohm>` series RLC impedance (anchored near `R={fmt(r_v)} Ohm`, `L={fmt(l_v)} H`, `C={fmt(c_v)} F`, `omega={fmt(w_v)} rad/s`).",
        spec_source=spec, reference_source=ref, entry_fn="series_z",
        sample_inputs={"r_ohm": qty(r_v, "Ohm"), "l_ind": qty(l_v, "H"), "c_cap": qty(c_v, "F"), "omega": qty(w_v, "rad/s")},
        expected_output=complex(r_v, w_v * l_v - 1.0 / (w_v * c_v)), dummy_candidates=(d1, d2),
        parameters={"r_v": r_v, "l_v": l_v, "c_v": c_v, "w_v": w_v},
    )


def _rc_sim_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    v0 = split_uniform(rng, sp, (2.0, 10.0), (12.0, 30.0), decimals=2)
    n_steps = split_int(rng, sp, (10, 25), (30, 50))
    dt = 0.0005
    cases = [(v0, dt, n_steps), (round(v0 * 1.5, 2), dt, n_steps), (v0, dt, n_steps + 5)]
    props = [f"  property: abs(rc_decay_v({fmt(vv)} V, {fmt(dd)} s, {nn}) - {fmt(vv * math.exp(-dd * nn / 0.01), 10)} V) < 1e-3 V;" for vv, dd, nn in cases]
    spec = "import engineering::circuits;\nspec RcSimSpec {\n  fn rc_decay_v(v0: V, dt: s, steps: int) -> V;\n" + "\n".join(props) + "\n}"
    ref = "implements RcSimSpec;\nfn rc_decay_v(v0: V, dt: s, steps: int) -> V {\n  let sys = RCDischarge { V_cap: v0 };\n  let stepped = simulate(sys, dt, steps);\n  stepped.V_cap\n}"
    d1 = "implements RcSimSpec;\nfn rc_decay_v(v0: V, dt: s, steps: int) -> V { v0 }"
    d2 = "implements RcSimSpec;\nfn rc_decay_v(v0: V, dt: s, steps: int) -> V { 0.5 * v0 }"
    return make_task(
        family_id="eng_circ_rc_simulate_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=5,
        prompt=f"Implement `RcSimSpec` by writing `fn rc_decay_v` using Arche's `simulate` over stdlib `RCDischarge` (tested around `v0={fmt(v0)} V`, `steps={n_steps}`).",
        spec_source=spec, reference_source=ref, entry_fn="rc_decay_v",
        sample_inputs={"v0": qty(v0, "V"), "dt": qty(dt, "s"), "steps": n_steps},
        expected_output=v0 * math.exp(-dt * n_steps / 0.01), dummy_candidates=(d1, d2),
        parameters={"v0": v0, "n_steps": n_steps},
    )


def _nodal_solve_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    r1 = split_uniform(rng, sp, (2.0, 8.0), (10.0, 25.0), decimals=2)
    r2 = split_uniform(rng, sp, (3.0, 9.0), (12.0, 30.0), decimals=2)
    rc = split_uniform(rng, sp, (0.5, 1.5), (2.0, 4.0), decimals=2)
    i1, i2 = 2.0, 1.0
    v1, v2 = (r1 + rc) * i1 + rc * i2, rc * i1 + (r2 + rc) * i2
    v1b, v2b = (r1 + rc) * 1.0 + rc * 3.0, rc * 1.0 + (r2 + rc) * 3.0
    v1c, v2c = (r1 + rc) * 0.5 + rc * 1.5, rc * 0.5 + (r2 + rc) * 1.5
    m_lit = f"[[{fmt(r1 + rc)} Ohm, {fmt(rc)} Ohm], [{fmt(rc)} Ohm, {fmt(r2 + rc)} Ohm]]"
    spec = (
        f"spec MeshSolveSpec {{\n"
        f"  fn mesh_currents(r_mat: mat2<Ohm>, v_src: vec2<V>) -> vec2<A>;\n"
        f"  property: norm(mesh_currents({m_lit}, [{fmt(v1)} V, {fmt(v2)} V]) - [2 A, 1 A]) < 1e-4 A;\n"
        f"  property: norm(mesh_currents({m_lit}, [{fmt(v1b)} V, {fmt(v2b)} V]) - [1 A, 3 A]) < 1e-4 A;\n"
        f"  property: norm(mesh_currents({m_lit}, [{fmt(v1c)} V, {fmt(v2c)} V]) - [0.5 A, 1.5 A]) < 1e-4 A;\n"
        f"}}"
    )
    ref = "implements MeshSolveSpec;\nfn mesh_currents(r_mat: mat2<Ohm>, v_src: vec2<V>) -> vec2<A> { linear_solve(r_mat, v_src) }"
    d1 = "implements MeshSolveSpec;\nfn mesh_currents(r_mat: mat2<Ohm>, v_src: vec2<V>) -> vec2<A> { [0 A, 0 A] }"
    d2 = "implements MeshSolveSpec;\nfn mesh_currents(r_mat: mat2<Ohm>, v_src: vec2<V>) -> vec2<A> { [v_src[0] / 1 Ohm, v_src[1] / 1 Ohm] }"
    return make_task(
        family_id="eng_circ_nodal_linear_solve_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=4,
        prompt=f"Synthesize `fn mesh_currents` for `MeshSolveSpec` solving 2-loop circuit `mat2<Ohm>` equations via `linear_solve` (checked with `r1={fmt(r1)}`, `r2={fmt(r2)}`, shared `rc={fmt(rc)} Ohm`).",
        spec_source=spec, reference_source=ref, entry_fn="mesh_currents",
        sample_inputs={"r_mat": {"value": [[r1 + rc, rc], [rc, r2 + rc]], "unit": "Ohm"}, "v_src": {"value": [v1, v2], "unit": "V"}},
        expected_output=[i1, i2], dummy_candidates=(d1, d2),
        parameters={"r1": r1, "r2": r2, "rc": rc},
    )


def _kcl_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    v_sup = split_uniform(rng, sp, (5.0, 24.0), (28.0, 60.0), decimals=2)
    r_a = split_uniform(rng, sp, (4.0, 20.0), (25.0, 100.0), decimals=2)
    r_b = split_uniform(rng, sp, (6.0, 30.0), (35.0, 120.0), decimals=2)
    spec = (
        f"import core::traits;\nspec KclBranchSpec {{\n"
        f"  field ParallelBranch : Conserves {{\n"
        f"    v_sup: V; r_a: Ohm; r_b: Ohm; i_a: A; i_b: A; i_tot: A;\n"
        f"    regime: v_sup > 0 V; regime: r_a > 0 Ohm; regime: r_b > 0 Ohm; assume: v_sup < 100 V;\n"
        f"  }}\n"
        f"  system TwoLoad : ParallelBranch {{ params: v_sup = {fmt(v_sup)} V, r_a = {fmt(r_a)} Ohm, r_b = {fmt(r_b)} Ohm; }}\n"
        f"  diagram SplitNode;\n  conservation: I;\n  invariant: i_tot == i_a + i_b;\n  invariant: i_a * r_a == v_sup;\n  invariant: i_b * r_b == v_sup;\n}}"
    )
    fld = "field ParallelBranch : Conserves {\n  v_sup: V; r_a: Ohm; r_b: Ohm; i_a: A; i_b: A; i_tot: A;\n  regime: v_sup > 0 V; regime: r_a > 0 Ohm; regime: r_b > 0 Ohm; assume: v_sup < 100 V;\n}"
    diag_ok = "diagram SplitNode {\n  node src (out i: Current);\n  node junc : Conserves (in i: Current, out a: Current, out b: Current);\n  node la (in i: Current); node lb (in i: Current);\n  wire src.i -> junc.i; wire junc.a -> la.i; wire junc.b -> lb.i;\n}"
    ref = f"implements KclBranchSpec;\n{fld}\nsystem TwoLoad : ParallelBranch {{\n  params: v_sup = {fmt(v_sup)} V, r_a = {fmt(r_a)} Ohm, r_b = {fmt(r_b)} Ohm, i_a = v_sup / r_a, i_b = v_sup / r_b, i_tot = i_a + i_b;\n  eq: i_a = v_sup / r_a; eq: i_b = v_sup / r_b; eq: i_tot = i_a + i_b;\n}}\n{diag_ok}"
    d1 = f"implements KclBranchSpec;\n{fld}\nsystem TwoLoad : ParallelBranch {{\n  params: v_sup = {fmt(v_sup)} V, r_a = {fmt(r_a)} Ohm, r_b = {fmt(r_b)} Ohm, i_a = v_sup / r_a, i_b = v_sup / r_b, i_tot = i_a - i_b;\n  eq: i_tot = i_a - i_b;\n}}\n{diag_ok}"
    d2 = f"implements KclBranchSpec;\n{fld}\nsystem TwoLoad : ParallelBranch {{\n  params: v_sup = {fmt(v_sup)} V, r_a = {fmt(r_a)} Ohm, r_b = {fmt(r_b)} Ohm, i_a = v_sup / r_a, i_b = v_sup / r_b, i_tot = i_a + i_b;\n  eq: i_a = v_sup / r_a; eq: i_b = v_sup / r_b; eq: i_tot = i_a + i_b;\n}}\ndiagram SplitNode {{ node src (out i: Current); node la (in i: Current); wire src.i -> la.i; }}"
    return make_task(
        family_id="eng_circ_kcl_branch_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=1,
        prompt=f"Author a `field`, `system`, and `: Conserves` `diagram` satisfying `KclBranchSpec` for a `{fmt(v_sup)} V` source feeding `{fmt(r_a)} Ohm` and `{fmt(r_b)} Ohm` parallel loads.",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"v_sup": v_sup, "r_a": r_a, "r_b": r_b},
    )


def _rlc_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    # Ensure sqrt(L/C) >= 31.6 Ohm > max(r_v) so Q > 2.1 everywhere and d2 (1/Q) never collides with Q.
    l_v = split_log_uniform(rng, sp, (5e-3, 2e-2), (3e-2, 0.2), sig=4)
    c_v = split_log_uniform(rng, sp, (1e-6, 5e-6), (6e-6, 2e-5), sig=4)
    r_v = split_uniform(rng, sp, (1.5, 6.0), (8.0, 15.0), decimals=2)
    spec = (
        f"spec RlcTankSpec {{\n"
        f"  field RlcTank {{\n"
        f"    r_ohm: Ohm; l_ind: H; c_cap: F; omega_0: rad/s; q_fac: 1;\n"
        f"    regime: r_ohm > 0 Ohm; regime: l_ind > 0 H; regime: c_cap > 0 F; assume: q_fac > 0.1;\n"
        f"  }}\n"
        f"  system SeriesTank : RlcTank {{ params: r_ohm = {fmt(r_v)} Ohm, l_ind = {fmt(l_v)} H, c_cap = {fmt(c_v)} F; }}\n"
        f"  invariant: omega_0^2 * l_ind * c_cap == 1;\n  invariant: q_fac * r_ohm == omega_0 * l_ind;\n}}"
    )
    fld = "field RlcTank {\n  r_ohm: Ohm; l_ind: H; c_cap: F; omega_0: rad/s; q_fac: 1;\n  regime: r_ohm > 0 Ohm; regime: l_ind > 0 H; regime: c_cap > 0 F; assume: q_fac > 0.1;\n}"
    ref = f"implements RlcTankSpec;\n{fld}\nsystem SeriesTank : RlcTank {{\n  params: r_ohm = {fmt(r_v)} Ohm, l_ind = {fmt(l_v)} H, c_cap = {fmt(c_v)} F, omega_0 = 1 / sqrt(l_ind * c_cap), q_fac = omega_0 * l_ind / r_ohm;\n  eq: omega_0 = 1 / sqrt(l_ind * c_cap); eq: q_fac = omega_0 * l_ind / r_ohm;\n}}"
    d1 = f"implements RlcTankSpec;\n{fld}\nsystem SeriesTank : RlcTank {{\n  params: r_ohm = {fmt(r_v)} Ohm, l_ind = {fmt(l_v)} H, c_cap = {fmt(c_v)} F, omega_0 = 1 / (l_ind * c_cap) * 1 s, q_fac = 1;\n  eq: q_fac = 1;\n}}"
    d2 = f"implements RlcTankSpec;\n{fld}\nsystem SeriesTank : RlcTank {{\n  params: r_ohm = {fmt(r_v)} Ohm, l_ind = {fmt(l_v)} H, c_cap = {fmt(c_v)} F, omega_0 = 1 / sqrt(l_ind * c_cap), q_fac = r_ohm / (omega_0 * l_ind);\n  eq: omega_0 = 1 / sqrt(l_ind * c_cap); eq: q_fac = r_ohm / (omega_0 * l_ind);\n}}"
    return make_task(
        family_id="eng_circ_rlc_resonance_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Model a series RLC resonant tank (`RlcTankSpec`) with `r_ohm={fmt(r_v)} Ohm`, `l_ind={fmt(l_v)} H`, `c_cap={fmt(c_v)} F`, deriving resonant frequency `omega_0` and quality factor `q_fac`.",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"r_v": r_v, "l_v": l_v, "c_v": c_v},
    )


def _cond_unit_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    r_lo = split_log_uniform(rng, sp, (5.0, 100.0), (200.0, 2000.0), sig=4)
    r_s = round(r_lo * 2.0, 2)
    spec = f"spec CondBugSpec {{\n  fn conductance(r_ohm: Ohm) -> S\n    requires: r_ohm > {fmt(r_lo)} Ohm\n    ensures: result * r_ohm == 1;\n}}"
    starter = "implements CondBugSpec;\nfn conductance(r_ohm: Ohm) -> S { r_ohm }"
    ref = "implements CondBugSpec;\nfn conductance(r_ohm: Ohm) -> S { 1 / r_ohm }"
    d1 = "implements CondBugSpec;\nfn conductance(r_ohm: Ohm) -> S { 2 / r_ohm }"
    return make_task(
        family_id="eng_circ_unit_conductance_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Repair the unit mismatch (`Ohm` vs `S`) in `conductance` so it satisfies `CondBugSpec` for `r_ohm > {fmt(r_lo)} Ohm`.",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="conductance",
        sample_inputs={"r_ohm": qty(r_s, "Ohm")}, expected_output=1.0 / r_s, dummy_candidates=(d1,),
        parameters={"r_lo": r_lo},
    )


def _kcl_diag_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    v_s = split_uniform(rng, sp, (6.0, 18.0), (24.0, 48.0), decimals=2)
    r_s = split_uniform(rng, sp, (3.0, 15.0), (20.0, 80.0), decimals=2)
    spec = (
        f"import core::traits;\nspec KclFixSpec {{\n"
        f"  field SimpleLoop : Conserves {{ v_src: V; r_load: Ohm; i_loop: A; p_diss: W; regime: v_src > 0 V; regime: r_load > 0 Ohm; assume: v_src < 80 V; }}\n"
        f"  system LoopSys : SimpleLoop {{ params: v_src = {fmt(v_s)} V, r_load = {fmt(r_s)} Ohm; }}\n"
        f"  diagram LoopDiag;\n  conservation: I;\n  invariant: i_loop * r_load == v_src;\n  invariant: p_diss == v_src * i_loop;\n}}"
    )
    fld = "field SimpleLoop : Conserves { v_src: V; r_load: Ohm; i_loop: A; p_diss: W; regime: v_src > 0 V; regime: r_load > 0 Ohm; assume: v_src < 80 V; }"
    starter = f"implements KclFixSpec;\n{fld}\nsystem LoopSys : SimpleLoop {{\n  params: v_src = {fmt(v_s)} V, r_load = {fmt(r_s)} Ohm, i_loop = v_src / r_load, p_diss = -v_src * i_loop;\n  eq: i_loop = v_src / r_load; eq: p_diss = -v_src * i_loop;\n}}\ndiagram LoopDiag {{ node src (out i: Current); node load (in i: Current); wire src.i -> load.i; }}"
    ref = f"implements KclFixSpec;\n{fld}\nsystem LoopSys : SimpleLoop {{\n  params: v_src = {fmt(v_s)} V, r_load = {fmt(r_s)} Ohm, i_loop = v_src / r_load, p_diss = v_src * i_loop;\n  eq: i_loop = v_src / r_load; eq: p_diss = v_src * i_loop;\n}}\ndiagram LoopDiag {{\n  node src (out i: Current);\n  node bus : Conserves (in i: Current, out i_out: Current);\n  node load (in i: Current);\n  wire src.i -> bus.i; wire bus.i_out -> load.i;\n}}"
    d1 = f"implements KclFixSpec;\n{fld}\nsystem LoopSys : SimpleLoop {{\n  params: v_src = {fmt(v_s)} V, r_load = {fmt(r_s)} Ohm, i_loop = v_src / r_load, p_diss = v_src * i_loop;\n  eq: i_loop = v_src / r_load; eq: p_diss = v_src * i_loop;\n}}\ndiagram LoopDiag {{ node src (out i: Current); node bus (in i: Current, out i_out: Current); node load (in i: Current); wire src.i -> bus.i; wire bus.i_out -> load.i; }}"
    return make_task(
        family_id="eng_circ_kcl_diagram_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Repair the broken `: Conserves` `diagram` and sign error in `p_diss` for `KclFixSpec` (`v_src={fmt(v_s)} V`, `r_load={fmt(r_s)} Ohm`).",
        spec_source=spec, starter_source=starter, reference_source=ref, dummy_candidates=(d1,),
        parameters={"v_s": v_s, "r_s": r_s},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("eng_circ_voltage_divider_derive", DOM, SUB, "derive_proof", 2, _vd_derive),
    make_family("eng_circ_parallel_res_derive", DOM, SUB, "derive_proof", 2, _par_res_derive),
    make_family("eng_circ_rc_ode_derive", DOM, SUB, "derive_proof", 4, _rc_ode_derive, eval_only=True),
    make_family("eng_circ_ac_series_impedance_fn", DOM, SUB, "fn_synthesis", 3, _ac_imp_fn),
    make_family("eng_circ_rc_simulate_fn", DOM, SUB, "fn_synthesis", 5, _rc_sim_fn),
    make_family("eng_circ_nodal_linear_solve_fn", DOM, SUB, "fn_synthesis", 4, _nodal_solve_fn, eval_only=True),
    make_family("eng_circ_kcl_branch_model", DOM, SUB, "physical_model", 1, _kcl_model),
    make_family("eng_circ_rlc_resonance_model", DOM, SUB, "physical_model", 3, _rlc_model),
    make_family("eng_circ_unit_conductance_bug", DOM, SUB, "bug_repair", 2, _cond_unit_bug),
    make_family("eng_circ_kcl_diagram_bug", DOM, SUB, "bug_repair", 3, _kcl_diag_bug, eval_only=True),
)
