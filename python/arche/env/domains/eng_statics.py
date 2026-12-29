"""Engineering domain pack for statics, axial mechanics, beam bending, and Euler column buckling.
Inputs: `random.Random`, `Split`, `instance_idx`; outputs: 9 `TaskFamily` builders emitting `SpecTask`s."""

from __future__ import annotations

import math
import random

from arche.env.domains._helpers import fmt, make_family, make_task, qty, split_log_uniform, split_uniform
from arche.env.task_types import SpecTask, Split, TaskFamily

__all__ = ["FAMILIES"]

DOM, SUB = "engineering", "statics_materials"


def _axial_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    f_lo = split_uniform(rng, sp, (100.0, 2000.0), (3000.0, 15000.0), decimals=1)
    l_lo = split_uniform(rng, sp, (0.2, 1.5), (2.0, 6.0), decimals=2)
    f_s, l_s, a_s, e_s = round(f_lo * 2.0, 1), round(l_lo * 2.0, 2), 1e-4, 200e9
    spec = (
        f"spec AxialElongSpec {{\n"
        f"  derive elongation(f_ax: N, l_bar: m, a_sec: m^2, e_mod: Pa) -> m\n"
        f"    requires: f_ax > {fmt(f_lo)} N, l_bar > {fmt(l_lo)} m, a_sec > 0 m^2, e_mod > 0 Pa\n"
        f"    ensures: result == f_ax * l_bar / (a_sec * e_mod);\n"
        f"}}"
    )
    ref = (
        f"implements AxialElongSpec;\n"
        f"derive elongation(f_ax: N, l_bar: m, a_sec: m^2, e_mod: Pa) -> m\n"
        f"  requires: f_ax > {fmt(f_lo)} N, l_bar > {fmt(l_lo)} m, a_sec > 0 m^2, e_mod > 0 Pa\n"
        f"  ensures: result == f_ax * l_bar / (a_sec * e_mod)\n"
        f"{{\n"
        f"  step sigma = f_ax / a_sec                 by: definition;\n"
        f"  step eps   = sigma / e_mod                by: definition;\n"
        f"  step delta = eps * l_bar                  by: definition;\n"
        f"  step       = f_ax * l_bar / (a_sec * e_mod) by: algebra;\n"
        f"  conclude delta\n"
        f"}}"
    )
    d1 = f"implements AxialElongSpec;\nderive elongation(f_ax: N, l_bar: m, a_sec: m^2, e_mod: Pa) -> m\n  requires: f_ax > {fmt(f_lo)} N, l_bar > {fmt(l_lo)} m, a_sec > 0 m^2, e_mod > 0 Pa {{\n  step delta = 2 * f_ax * l_bar / (a_sec * e_mod) by: definition;\n  conclude delta\n}}"
    d2 = f"implements AxialElongSpec;\nderive elongation(f_ax: N, l_bar: m, a_sec: m^2, e_mod: Pa) -> m\n  requires: f_ax > {fmt(f_lo)} N, l_bar > {fmt(l_lo)} m, a_sec > 0 m^2, e_mod > 0 Pa {{\n  step delta = f_ax * l_bar / (a_sec * e_mod) by: definition;\n  conclude delta\n}}"
    return make_task(
        family_id="eng_stat_axial_elongation_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Implement `AxialElongSpec` with a `derive` proof of axial bar elongation from Hooke's law for `f_ax > {fmt(f_lo)} N`, `l_bar > {fmt(l_lo)} m`.",
        spec_source=spec, reference_source=ref, entry_fn="elongation",
        sample_inputs={"f_ax": qty(f_s, "N"), "l_bar": qty(l_s, "m"), "a_sec": qty(a_s, "m^2"), "e_mod": qty(e_s, "Pa")},
        expected_output=f_s * l_s / (a_s * e_s), dummy_candidates=(d1, d2),
        parameters={"f_lo": f_lo, "l_lo": l_lo},
    )


def _euler_derive(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    l_lo = split_uniform(rng, sp, (0.5, 2.5), (3.0, 8.0), decimals=2)
    e_lo = split_log_uniform(rng, sp, (1e9, 5e10), (7e10, 3e11), sig=4)
    l_s, e_s, i_s, a_s = round(l_lo * 1.5, 2), e_lo * 1.2, 2e-6, 4e-4
    spec = (
        f"spec EulerStressSpec {{\n"
        f"  derive crit_stress(e_mod: Pa, i_area: m^4, a_sec: m^2, l_col: m) -> Pa\n"
        f"    requires: e_mod > {fmt(e_lo)} Pa, i_area > 0 m^4, a_sec > 0 m^2, l_col > {fmt(l_lo)} m\n"
        f"    ensures: result == pi^2 * e_mod * i_area / (a_sec * l_col^2);\n"
        f"}}"
    )
    ref = (
        f"implements EulerStressSpec;\n"
        f"derive crit_stress(e_mod: Pa, i_area: m^4, a_sec: m^2, l_col: m) -> Pa\n"
        f"  requires: e_mod > {fmt(e_lo)} Pa, i_area > 0 m^4, a_sec > 0 m^2, l_col > {fmt(l_lo)} m\n"
        f"  ensures: result == pi^2 * e_mod * i_area / (a_sec * l_col^2)\n"
        f"{{\n"
        f"  step p_cr  = pi^2 * e_mod * i_area / l_col^2          by: definition;\n"
        f"  step s_cr  = p_cr / a_sec                             by: algebra;\n"
        f"  step       = pi^2 * e_mod * i_area / (a_sec * l_col^2) by: algebra;\n"
        f"  conclude s_cr\n"
        f"}}"
    )
    d1 = f"implements EulerStressSpec;\nderive crit_stress(e_mod: Pa, i_area: m^4, a_sec: m^2, l_col: m) -> Pa\n  requires: e_mod > {fmt(e_lo)} Pa, i_area > 0 m^4, a_sec > 0 m^2, l_col > {fmt(l_lo)} m {{\n  step s_cr = pi * e_mod * i_area / (a_sec * l_col^2) by: definition;\n  conclude s_cr\n}}"
    d2 = f"implements EulerStressSpec;\nderive crit_stress(e_mod: Pa, i_area: m^4, a_sec: m^2, l_col: m) -> Pa\n  requires: e_mod > {fmt(e_lo)} Pa, i_area > 0 m^4, a_sec > 0 m^2, l_col > {fmt(l_lo)} m {{\n  step s_cr = pi^2 * e_mod * i_area / (a_sec * l_col^2) by: definition;\n  conclude s_cr\n}}"
    return make_task(
        family_id="eng_stat_euler_buckling_derive", domain=DOM, subdomain=SUB, archetype="derive_proof",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Implement `EulerStressSpec` with a `derive` proof of pinned-pinned Euler critical buckling stress `crit_stress` for `e_mod > {fmt(e_lo)} Pa`, `l_col > {fmt(l_lo)} m`.",
        spec_source=spec, reference_source=ref, entry_fn="crit_stress",
        sample_inputs={"e_mod": qty(e_s, "Pa"), "i_area": qty(i_s, "m^4"), "a_sec": qty(a_s, "m^2"), "l_col": qty(l_s, "m")},
        expected_output=math.pi**2 * e_s * i_s / (a_s * l_s**2), dummy_candidates=(d1, d2),
        parameters={"e_lo": e_lo, "l_lo": l_lo},
    )


def _cantilever_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    f_lo = split_uniform(rng, sp, (50.0, 500.0), (800.0, 4000.0), decimals=1)
    l_lo = split_uniform(rng, sp, (0.5, 2.0), (2.5, 6.0), decimals=2)
    f_s, l_s, e_s, i_s = round(f_lo * 1.5, 1), round(l_lo * 1.2, 2), 200e9, 4e-6
    spec = (
        f"spec CantileverSpec {{\n"
        f"  fn tip_defl(f_tip: N, l_beam: m, e_mod: Pa, i_area: m^4) -> m\n"
        f"    requires: f_tip > {fmt(f_lo)} N, l_beam > {fmt(l_lo)} m, e_mod > 0 Pa, i_area > 0 m^4\n"
        f"    ensures: result * (3 * e_mod * i_area) == f_tip * l_beam^3;\n"
        f"}}"
    )
    ref = "implements CantileverSpec;\nfn tip_defl(f_tip: N, l_beam: m, e_mod: Pa, i_area: m^4) -> m { f_tip * l_beam^3 / (3 * e_mod * i_area) }"
    d1 = "implements CantileverSpec;\nfn tip_defl(f_tip: N, l_beam: m, e_mod: Pa, i_area: m^4) -> m { f_tip * l_beam^3 / (8 * e_mod * i_area) }"
    d2 = "implements CantileverSpec;\nfn tip_defl(f_tip: N, l_beam: m, e_mod: Pa, i_area: m^4) -> m { f_tip * l_beam^3 / (48 * e_mod * i_area) }"
    return make_task(
        family_id="eng_stat_cantilever_deflection_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=2,
        prompt=f"Synthesize `fn tip_defl` for `CantileverSpec` computing cantilever tip deflection under end load (`f_tip > {fmt(f_lo)} N`, `l_beam > {fmt(l_lo)} m`).",
        spec_source=spec, reference_source=ref, entry_fn="tip_defl",
        sample_inputs={"f_tip": qty(f_s, "N"), "l_beam": qty(l_s, "m"), "e_mod": qty(e_s, "Pa"), "i_area": qty(i_s, "m^4")},
        expected_output=f_s * l_s**3 / (3.0 * e_s * i_s), dummy_candidates=(d1, d2),
        parameters={"f_lo": f_lo, "l_lo": l_lo},
    )


def _beam_work_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    w0 = split_uniform(rng, sp, (100.0, 500.0), (600.0, 2000.0), decimals=1)
    l_v = split_uniform(rng, sp, (1.0, 4.0), (5.0, 10.0), decimals=2)
    cases = [(w0, l_v), (round(w0 * 1.5, 1), l_v), (w0, round(l_v * 1.5, 2))]
    # Triangular load w(x) = w0 * (1 - x / L) has total shear force integral = 0.5 * w0 * L and moment integral w(x)*x = w0 * L^2 / 6
    props = [f"  property: abs(tri_moment({fmt(ww)} N/m, {fmt(ll)} m) - {fmt(ww * ll * ll / 6.0, 10)} N*m) < 1e-2 N*m;" for ww, ll in cases]
    spec = "spec BeamIntSpec {\n  fn tri_moment(w0: N/m, l_beam: m) -> N*m;\n" + "\n".join(props) + "\n}"
    ref = "implements BeamIntSpec;\nfn tri_moment(w0: N/m, l_beam: m) -> N*m {\n  integrate(|x: m| -> N { w0 * (1 - x / l_beam) * x }, 0 m, l_beam, 8)\n}"
    d1 = "implements BeamIntSpec;\nfn tri_moment(w0: N/m, l_beam: m) -> N*m { 0.5 * w0 * l_beam^2 }"
    d2 = "implements BeamIntSpec;\nfn tri_moment(w0: N/m, l_beam: m) -> N*m { 0 N*m }"
    return make_task(
        family_id="eng_stat_beam_work_integrate_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Synthesize `fn tri_moment` for `BeamIntSpec` using Arche's `integrate` to compute base bending moment of triangular distributed load `w0*(1 - x/l_beam)` (tested near `w0={fmt(w0)} N/m`, `l_beam={fmt(l_v)} m`).",
        spec_source=spec, reference_source=ref, entry_fn="tri_moment",
        sample_inputs={"w0": qty(w0, "N/m"), "l_beam": qty(l_v, "m")},
        expected_output=w0 * l_v**2 / 6.0, dummy_candidates=(d1, d2),
        parameters={"w0": w0, "l_v": l_v},
    )


def _truss_solve_fn(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    ang = split_uniform(rng, sp, (0.4, 0.8), (0.9, 1.25), decimals=3)
    f1 = split_uniform(rng, sp, (100.0, 500.0), (600.0, 1500.0), decimals=1)
    f2 = split_uniform(rng, sp, (50.0, 300.0), (400.0, 1200.0), decimals=1)
    ca, sa = round(math.cos(ang), 4), round(math.sin(ang), 4)
    # Matrix [[ca, -sa], [sa, ca]] is orthogonal -> easy exact inverse!
    m_lit = f"[[{fmt(ca)}, {fmt(-sa)}], [{fmt(sa)}, {fmt(ca)}]]"
    rhs1 = [ca * f1 - sa * f2, sa * f1 + ca * f2]
    rhs2 = [ca * (2 * f1) - sa * f2, sa * (2 * f1) + ca * f2]
    rhs3 = [ca * f1 - sa * (2 * f2), sa * f1 + ca * (2 * f2)]
    spec = (
        f"spec TrussSolveSpec {{\n"
        f"  fn member_forces(geom: mat2<1>, ext_f: vec2<N>) -> vec2<N>;\n"
        f"  property: norm(member_forces({m_lit}, [{fmt(rhs1[0])} N, {fmt(rhs1[1])} N]) - [{fmt(f1)} N, {fmt(f2)} N]) < 1e-2 N;\n"
        f"  property: norm(member_forces({m_lit}, [{fmt(rhs2[0])} N, {fmt(rhs2[1])} N]) - [{fmt(2 * f1)} N, {fmt(f2)} N]) < 1e-2 N;\n"
        f"  property: norm(member_forces({m_lit}, [{fmt(rhs3[0])} N, {fmt(rhs3[1])} N]) - [{fmt(f1)} N, {fmt(2 * f2)} N]) < 1e-2 N;\n"
        f"}}"
    )
    ref = "implements TrussSolveSpec;\nfn member_forces(geom: mat2<1>, ext_f: vec2<N>) -> vec2<N> { linear_solve(geom, ext_f) }"
    d1 = "implements TrussSolveSpec;\nfn member_forces(geom: mat2<1>, ext_f: vec2<N>) -> vec2<N> { ext_f }"
    d2 = "implements TrussSolveSpec;\nfn member_forces(geom: mat2<1>, ext_f: vec2<N>) -> vec2<N> { [0 N, 0 N] }"
    return make_task(
        family_id="eng_stat_truss_equilibrium_solve_fn", domain=DOM, subdomain=SUB, archetype="fn_synthesis",
        split=sp, instance_idx=idx, difficulty=4,
        prompt=f"Synthesize `fn member_forces` for `TrussSolveSpec` solving 2-bar static equilibrium `geom * f = ext_f` via `linear_solve` (angle `{fmt(ang)} rad`, loads `{fmt(f1)} N`, `{fmt(f2)} N`).",
        spec_source=spec, reference_source=ref, entry_fn="member_forces",
        sample_inputs={"geom": {"value": [[ca, -sa], [sa, ca]], "unit": "1"}, "ext_f": {"value": rhs1, "unit": "N"}},
        expected_output=[f1, f2], dummy_candidates=(d1, d2),
        parameters={"ang": ang, "f1": f1, "f2": f2},
    )


def _beam_eq_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    f_load = split_uniform(rng, sp, (1000.0, 5000.0), (6000.0, 18000.0), decimals=1)
    l_span = split_uniform(rng, sp, (1.5, 4.0), (4.5, 8.0), decimals=2)
    s_mod = 5e-4  # section modulus m^3
    spec = (
        f"spec BeamEqSpec {{\n"
        f"  field SimpleBeam {{\n"
        f"    f_load: N; l_span: m; r_left: N; r_right: N; m_max: N*m; s_mod: m^3; sigma_max: Pa; sigma_y: Pa;\n"
        f"    regime: f_load > 0 N; regime: l_span > 0 m; regime: s_mod > 0 m^3; assume: sigma_max < sigma_y;\n"
        f"  }}\n"
        f"  system MidLoad : SimpleBeam {{ params: f_load = {fmt(f_load)} N, l_span = {fmt(l_span)} m, s_mod = {fmt(s_mod)} m^3, sigma_y = 250 MPa; }}\n"
        f"  invariant: r_left + r_right == f_load;\n  invariant: r_left == r_right;\n  invariant: m_max == f_load * l_span / 4;\n  invariant: sigma_max * s_mod == m_max;\n}}"
    )
    fld = "field SimpleBeam {\n  f_load: N; l_span: m; r_left: N; r_right: N; m_max: N*m; s_mod: m^3; sigma_max: Pa; sigma_y: Pa;\n  regime: f_load > 0 N; regime: l_span > 0 m; regime: s_mod > 0 m^3; assume: sigma_max < sigma_y;\n}"
    ref = f"implements BeamEqSpec;\n{fld}\nsystem MidLoad : SimpleBeam {{\n  params: f_load = {fmt(f_load)} N, l_span = {fmt(l_span)} m, s_mod = {fmt(s_mod)} m^3, sigma_y = 250 MPa, r_left = f_load / 2, r_right = f_load / 2, m_max = f_load * l_span / 4, sigma_max = m_max / s_mod;\n  eq: r_left + r_right = f_load; eq: m_max = f_load * l_span / 4; eq: sigma_max = m_max / s_mod;\n}}"
    d1 = f"implements BeamEqSpec;\n{fld}\nsystem MidLoad : SimpleBeam {{\n  params: f_load = {fmt(f_load)} N, l_span = {fmt(l_span)} m, s_mod = {fmt(s_mod)} m^3, sigma_y = 250 MPa, r_left = f_load, r_right = 0 N, m_max = f_load * l_span / 4, sigma_max = m_max / s_mod;\n  eq: r_left + r_right = f_load;\n}}"
    d2 = f"implements BeamEqSpec;\n{fld}\nsystem MidLoad : SimpleBeam {{\n  params: f_load = {fmt(f_load)} N, l_span = {fmt(l_span)} m, s_mod = {fmt(s_mod)} m^3, sigma_y = 250 MPa, r_left = f_load / 2, r_right = f_load / 2, m_max = f_load * l_span / 2, sigma_max = m_max / s_mod;\n  eq: m_max = f_load * l_span / 2;\n}}"
    return make_task(
        family_id="eng_stat_beam_equilibrium_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Build `SimpleBeam` `field` and `MidLoad` `system` for `BeamEqSpec` (`f_load={fmt(f_load)} N`, `l_span={fmt(l_span)} m`) enforcing symmetric support reactions, midspan bending moment, and elastic yield margin.",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"f_load": f_load, "l_span": l_span},
    )


def _col_stab_model(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    l_col = split_uniform(rng, sp, (1.5, 3.0), (3.5, 5.0), decimals=2)
    p_load = split_uniform(rng, sp, (5000.0, 20000.0), (25000.0, 45000.0), decimals=1)
    e_mod, i_area = 200e9, 4e-6
    spec = (
        f"spec ColStabSpec {{\n"
        f"  field StrutColumn {{\n"
        f"    e_mod: Pa; i_area: m^4; l_col: m; p_load: N; p_cr: N; sf: 1;\n"
        f"    regime: e_mod > 0 Pa; regime: i_area > 0 m^4; regime: l_col > 0 m; regime: p_load > 0 N; assume: p_load < p_cr;\n"
        f"  }}\n"
        f"  system SteelStrut : StrutColumn {{ params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N; }}\n"
        f"  invariant: p_cr * l_col^2 == pi^2 * e_mod * i_area;\n  invariant: sf * p_load == p_cr;\n  invariant: sf > 1;\n}}"
    )
    fld = "field StrutColumn {\n  e_mod: Pa; i_area: m^4; l_col: m; p_load: N; p_cr: N; sf: 1;\n  regime: e_mod > 0 Pa; regime: i_area > 0 m^4; regime: l_col > 0 m; regime: p_load > 0 N; assume: p_load < p_cr;\n}"
    ref = f"implements ColStabSpec;\n{fld}\nsystem SteelStrut : StrutColumn {{\n  params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N, p_cr = pi^2 * e_mod * i_area / l_col^2, sf = p_cr / p_load;\n  eq: p_cr = pi^2 * e_mod * i_area / l_col^2; eq: sf = p_cr / p_load;\n}}"
    d1 = f"implements ColStabSpec;\n{fld}\nsystem SteelStrut : StrutColumn {{\n  params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N, p_cr = pi * e_mod * i_area / l_col^2, sf = p_cr / p_load;\n  eq: p_cr = pi * e_mod * i_area / l_col^2;\n}}"
    d2 = f"implements ColStabSpec;\n{fld}\nsystem SteelStrut : StrutColumn {{\n  params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N, p_cr = pi^2 * e_mod * i_area / l_col^2, sf = p_load / p_cr;\n  eq: sf = p_load / p_cr;\n}}"
    return make_task(
        family_id="eng_stat_column_stability_model", domain=DOM, subdomain=SUB, archetype="physical_model",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Model `StrutColumn` and `SteelStrut` for `ColStabSpec` (`l_col={fmt(l_col)} m`, `p_load={fmt(p_load)} N`), verifying Euler critical load `p_cr` and buckling safety factor `sf > 1`.",
        spec_source=spec, reference_source=ref, dummy_candidates=(d1, d2),
        parameters={"l_col": l_col, "p_load": p_load},
    )


def _stress_unit_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    f_lo = split_uniform(rng, sp, (50.0, 500.0), (800.0, 5000.0), decimals=1)
    f_s, a_s = round(f_lo * 2.0, 1), 0.002
    spec = f"spec StressBugSpec {{\n  fn normal_stress(f_ax: N, a_sec: m^2) -> Pa\n    requires: f_ax > {fmt(f_lo)} N, a_sec > 0 m^2\n    ensures: result * a_sec == f_ax;\n}}"
    starter = "implements StressBugSpec;\nfn normal_stress(f_ax: N, a_sec: m^2) -> Pa { f_ax * a_sec }"
    ref = "implements StressBugSpec;\nfn normal_stress(f_ax: N, a_sec: m^2) -> Pa { f_ax / a_sec }"
    d1 = "implements StressBugSpec;\nfn normal_stress(f_ax: N, a_sec: m^2) -> Pa { 2 * f_ax / a_sec }"
    return make_task(
        family_id="eng_stat_stress_unit_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=1,
        prompt=f"Repair the dimensional error (`N * m^2` vs `Pa`) in `normal_stress` for `StressBugSpec` (`f_ax > {fmt(f_lo)} N`).",
        spec_source=spec, starter_source=starter, reference_source=ref, entry_fn="normal_stress",
        sample_inputs={"f_ax": qty(f_s, "N"), "a_sec": qty(a_s, "m^2")}, expected_output=f_s / a_s,
        dummy_candidates=(d1,), parameters={"f_lo": f_lo},
    )


def _buckling_reg_bug(rng: random.Random, sp: Split, idx: int) -> SpecTask:
    l_col = split_uniform(rng, sp, (1.5, 2.5), (2.8, 3.8), decimals=2)
    p_load = split_uniform(rng, sp, (10000.0, 40000.0), (50000.0, 90000.0), decimals=1)
    e_mod, i_area = 200e9, 5e-6
    spec = (
        f"spec BuckleFixSpec {{\n"
        f"  field ColumnCheck {{\n"
        f"    e_mod: Pa; i_area: m^4; l_col: m; p_load: N; p_cr: N;\n"
        f"    regime: e_mod > 0 Pa; regime: i_area > 0 m^4; regime: l_col > 0 m; assume: p_load < p_cr;\n"
        f"  }}\n"
        f"  system SafeCol : ColumnCheck {{ params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N; }}\n"
        f"  invariant: p_cr == pi^2 * e_mod * i_area / l_col^2;\n}}"
    )
    fld = "field ColumnCheck {\n  e_mod: Pa; i_area: m^4; l_col: m; p_load: N; p_cr: N;\n  regime: e_mod > 0 Pa; regime: i_area > 0 m^4; regime: l_col > 0 m; assume: p_load < p_cr;\n}"
    starter = f"implements BuckleFixSpec;\n{fld}\nsystem SafeCol : ColumnCheck {{\n  params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N, p_cr = 0.01 * pi^2 * e_mod * i_area / l_col^2;\n  eq: p_cr = 0.01 * pi^2 * e_mod * i_area / l_col^2;\n}}"
    ref = f"implements BuckleFixSpec;\n{fld}\nsystem SafeCol : ColumnCheck {{\n  params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N, p_cr = pi^2 * e_mod * i_area / l_col^2;\n  eq: p_cr = pi^2 * e_mod * i_area / l_col^2;\n}}"
    d1 = f"implements BuckleFixSpec;\n{fld}\nsystem SafeCol : ColumnCheck {{\n  params: e_mod = {fmt(e_mod)} Pa, i_area = {fmt(i_area)} m^4, l_col = {fmt(l_col)} m, p_load = {fmt(p_load)} N, p_cr = 2 * p_load;\n  eq: p_cr = 2 * p_load;\n}}"
    return make_task(
        family_id="eng_stat_buckling_regime_bug", domain=DOM, subdomain=SUB, archetype="bug_repair",
        split=sp, instance_idx=idx, difficulty=3,
        prompt=f"Repair the mis-scaled `p_cr` formula violating `assume: p_load < p_cr` in `SafeCol` for `BuckleFixSpec` (`l_col={fmt(l_col)} m`, `p_load={fmt(p_load)} N`).",
        spec_source=spec, starter_source=starter, reference_source=ref, dummy_candidates=(d1,),
        parameters={"l_col": l_col, "p_load": p_load},
    )


FAMILIES: tuple[TaskFamily, ...] = (
    make_family("eng_stat_axial_elongation_derive", DOM, SUB, "derive_proof", 2, _axial_derive),
    make_family("eng_stat_euler_buckling_derive", DOM, SUB, "derive_proof", 3, _euler_derive),
    make_family("eng_stat_cantilever_deflection_fn", DOM, SUB, "fn_synthesis", 2, _cantilever_fn),
    make_family("eng_stat_beam_work_integrate_fn", DOM, SUB, "fn_synthesis", 3, _beam_work_fn),
    make_family("eng_stat_truss_equilibrium_solve_fn", DOM, SUB, "fn_synthesis", 4, _truss_solve_fn, eval_only=True),
    make_family("eng_stat_beam_equilibrium_model", DOM, SUB, "physical_model", 3, _beam_eq_model),
    make_family("eng_stat_column_stability_model", DOM, SUB, "physical_model", 3, _col_stab_model),
    make_family("eng_stat_stress_unit_bug", DOM, SUB, "bug_repair", 1, _stress_unit_bug),
    make_family("eng_stat_buckling_regime_bug", DOM, SUB, "bug_repair", 3, _buckling_reg_bug, eval_only=True),
)
