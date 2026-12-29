//! Deterministic multi-scale, tight-interval, and coupled-constraint tuple sampling for Tier-1 property testing.
//! Inputs: `Context`, parameter signatures, preconditions, hints, extra constants; outputs: candidate `Vec<Vec<Value<f64>>>` tuples.

use crate::algebra::{Tensor, Value};
use crate::ast::{BinaryOp, CmpOp, Constraint, Expr, ExprKind, FnParam};
use crate::eval::Evaluation;
use crate::rational::Rat;
use crate::scope::Scope;
use crate::signature::Context;
use crate::types::ValueType;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy)]
struct CoupledRule { target: usize, source: usize, c_target: f64, c_source: f64, offset: f64, op: CmpOp }

#[derive(Debug, Clone, Copy, Default)]
struct ScalarBounds { lo: Option<(f64, bool)>, hi: Option<(f64, bool)> }

impl ScalarBounds {
    fn add(&mut self, val: f64, op: CmpOp) {
        match op {
            CmpOp::Gt | CmpOp::Ge => {
                let strict = op == CmpOp::Gt;
                if self.lo.is_none_or(|(l, ls)| val > l || (val == l && strict && !ls)) { self.lo = Some((val, strict)); }
            }
            CmpOp::Lt | CmpOp::Le => {
                let strict = op == CmpOp::Lt;
                if self.hi.is_none_or(|(h, hs)| val < h || (val == h && strict && !hs)) { self.hi = Some((val, strict)); }
            }
            _ => {}
        }
    }
    fn contains(self, v: f64) -> bool {
        self.lo.is_none_or(|(l, s)| if s { v > l } else { v >= l })
            && self.hi.is_none_or(|(h, s)| if s { v < h } else { v <= h })
    }
}

/// Builds deterministic candidate input tuples covering tight intervals, coupled constraints, and multi-scale probes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_param_tuples(
    context: Context, spec: &str, func: &str, params: &[FnParam], tys: &[Option<ValueType>],
    pres: &[Constraint], hints: &BTreeMap<String, Vec<f64>>, extra_consts: &BTreeMap<String, Vec<f64>>, cap: usize,
) -> Option<Vec<Vec<Value<f64>>>> {
    if params.len() != tys.len() { return None; }
    let scope = Scope::default();
    let mut bounds_by_idx = vec![ScalarBounds::default(); params.len()];
    let mut grid = Vec::with_capacity(params.len());
    for (idx, (p, ty)) in params.iter().zip(tys).enumerate() {
        let col = match ty {
            Some(ValueType::Scalar(_)) => {
                let (pts, bnd) = scalar_probes(context, spec, func, &p.name.name, pres, hints, extra_consts);
                bounds_by_idx[idx] = bnd;
                pts.into_iter().map(|v| Value::Tensor(Tensor::scalar(v))).collect()
            }
            Some(ValueType::Int) => {
                let mut s = fnv1a_hash(&[spec, func, &p.name.name]);
                [1, -1, 0, 2, -2, 3, (next_u64(&mut s) % 97) as i64 + 4, -((next_u64(&mut s) % 89) as i64 + 2), 17, -13, 50]
                    .into_iter().map(Value::Int).collect()
            }
            Some(ValueType::Rat) => [(1, 1), (-1, 1), (0, 1), (2, 1), (-2, 1), (1, 2), (-1, 2), (1, 3), (3, 2)]
                .into_iter().filter_map(|(n, d)| Rat::new(n, d).map(Value::Rat)).collect(),
            Some(ValueType::Bool) => vec![Value::Bool(true), Value::Bool(false)],
            _ => return None,
        };
        grid.push(col);
    }
    let param_map: BTreeMap<&str, usize> = params.iter().enumerate()
        .filter(|(i, _)| matches!(tys[*i], Some(ValueType::Scalar(_))))
        .map(|(i, p)| (p.name.name.as_str(), i)).collect();
    let rules = extract_coupled_rules(context.source, &scope, pres, &param_map, &bounds_by_idx);
    let mut tuples = generate_coupled_tuples(&grid, &rules, &bounds_by_idx, cap / 2);
    for row in sample_tuples(&grid, cap) {
        if tuples.len() >= cap { break; }
        if !tuples.contains(&row) { tuples.push(row); }
    }
    Some(tuples)
}

/// Generates a bounded, deterministic Cartesian + shifted-diagonal tuple sequence from per-column grids.
pub(crate) fn sample_tuples(grid: &[Vec<Value<f64>>], cap: usize) -> Vec<Vec<Value<f64>>> {
    if cap == 0 || grid.iter().any(Vec::is_empty) { return Vec::new(); }
    if grid.is_empty() { return vec![Vec::new()]; }
    if grid.len() == 1 { return grid[0].iter().take(cap).map(|v| vec![v.clone()]).collect(); }
    let (max_len, cart_cap, mut k) = (grid.iter().map(Vec::len).max().unwrap_or(0), (cap * 3 / 4).max(1), 2usize);
    for cand in 3..=max_len {
        if grid.iter().fold(1usize, |a, c| a.saturating_mul(c.len().min(cand))) <= cart_cap { k = cand; } else { break; }
    }
    let mut acc: Vec<Vec<Value<f64>>> = vec![Vec::new()];
    for col in grid {
        let mut next = Vec::new();
        'outer: for prefix in &acc {
            for item in col.iter().take(k) {
                let mut row = prefix.clone(); row.push(item.clone()); next.push(row);
                if next.len() >= cart_cap { break 'outer; }
            }
        }
        acc = next;
    }
    for shift in 0..max_len {
        for i in 0..max_len {
            if acc.len() >= cap { return acc; }
            let row: Vec<Value<f64>> = grid.iter().enumerate().map(|(j, c)| c[(i + shift * j) % c.len()].clone()).collect();
            if !acc.contains(&row) { acc.push(row); }
        }
    }
    acc
}

fn scalar_probes(
    context: Context, spec: &str, func: &str, param: &str, pres: &[Constraint],
    hints: &BTreeMap<String, Vec<f64>>, extra_consts: &BTreeMap<String, Vec<f64>>,
) -> (Vec<f64>, ScalarBounds) {
    let (mut raw, scope, mut bnd) = (hints.get(param).cloned().unwrap_or_default(), Scope::default(), ScalarBounds::default());
    for pre in pres {
        if let Some((b, op)) = extract_param_bound(context.source, &scope, param, pre) {
            if op == CmpOp::Eq { raw.push(b); } else { bnd.add(b, op); }
        }
    }
    if let (Some((l, ls)), Some((h, hs))) = (bnd.lo, bnd.hi) {
        if l < h && (h - l).is_finite() {
            let w = h - l;
            raw.extend([l + 0.5 * w, l + 0.25 * w, l + 0.75 * w, l + 0.1 * w, l + 0.9 * w, l + 1e-3 * w, h - 1e-3 * w]);
            let mut s = fnv1a_hash(&[spec, func, param, "interval"]);
            for _ in 0..3 { raw.push(l + (0.02 + 0.96 * next_unit_f64(&mut s)) * w); }
            if !ls { raw.push(l); }
            if !hs { raw.push(h); }
        } else if l == h && !ls && !hs { raw.push(l); }
    } else if let Some((l, ls)) = bnd.lo {
        let s = l.abs().max(1.0);
        if !ls { raw.push(l); }
        raw.extend([l + 0.37 * s, l + 1e-4 * s, l + 1.73 * s, l + 7.31 * s, l + 1e-8 * s]);
    } else if let Some((h, hs)) = bnd.hi {
        let s = h.abs().max(1.0);
        if !hs { raw.push(h); }
        raw.extend([h - 0.37 * s, h - 1e-4 * s, h - 1.73 * s, h - 7.31 * s, h - 1e-8 * s]);
    }
    if let Some(cs) = extra_consts.get(param) { raw.extend(cs.iter().copied()); }
    raw.extend([1.0, -1.0, 0.0, 2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 7.5, 0.13, 1e-2, -1e-2, 1e-4, -1e-4, 1e-6, 11.0, -11.0, 50.0, -50.0]);
    let mut seed = fnv1a_hash(&[spec, func, param]);
    for scale in [1e-3, 1.0, 10.0] { let u = (0.1 + 8.9 * next_unit_f64(&mut seed)) * scale; raw.extend([u, -u]); }
    (dedup_f64(raw), bnd)
}

fn extract_coupled_rules(
    source: &str, scope: &Scope, pres: &[Constraint], param_map: &BTreeMap<&str, usize>, bounds: &[ScalarBounds],
) -> Vec<CoupledRule> {
    let mut rules = Vec::new();
    for pre in pres {
        let Some((mut coeffs, mut offset)) = extract_linear_diff(source, scope, &pre.lhs, &pre.rhs, param_map) else { continue };
        coeffs.retain(|_, c| c.is_finite() && *c != 0.0);
        if coeffs.len() != 2 || !offset.is_finite() { continue; }
        let mut it = coeffs.into_iter();
        let (Some((i, ci)), Some((j, cj))) = (it.next(), it.next()) else { continue };
        let (ib, jb) = (bounds[i].lo.is_some() || bounds[i].hi.is_some(), bounds[j].lo.is_some() || bounds[j].hi.is_some());
        let (source_idx, c_source, target_idx, c_target) = if jb && !ib { (j, cj, i, ci) } else { (i, ci, j, cj) };
        if offset == -0.0 { offset = 0.0; }
        rules.push(CoupledRule { target: target_idx, source: source_idx, c_target, c_source, offset, op: pre.op });
    }
    rules
}

fn generate_coupled_tuples(
    grid: &[Vec<Value<f64>>], rules: &[CoupledRule], bounds: &[ScalarBounds], cap: usize,
) -> Vec<Vec<Value<f64>>> {
    if rules.is_empty() || cap == 0 || grid.iter().any(Vec::is_empty) { return Vec::new(); }
    let mut out = Vec::new();
    let base_row: Vec<Value<f64>> = grid.iter().map(|c| c[0].clone()).collect();
    for sample_idx in 0..8 {
        for &d_frac in &[0.1, 1.0, 0.01, 3.0, 10.0, 0.25] {
            if out.len() >= cap { return out; }
            let mut row = base_row.clone();
            for (ci, col) in grid.iter().enumerate() { row[ci] = col[sample_idx % col.len()].clone(); }
            let mut changed = false;
            for _ in 0..2 {
                for rule in rules {
                    let Some(src) = (match &row[rule.source] { Value::Tensor(t) if t.items.len() == 1 => Some(t.items[0]), _ => None }) else { continue };
                    let base_tgt = -(rule.c_source * src + rule.offset) / rule.c_target;
                    if !base_tgt.is_finite() { continue; }
                    let scale = base_tgt.abs().max(src.abs()).max(1.0);
                    let cand = match rule.op {
                        CmpOp::Eq => base_tgt,
                        CmpOp::Ne => base_tgt + d_frac * scale,
                        _ => {
                            let need_gt = matches!(rule.op, CmpOp::Gt | CmpOp::Ge) == (rule.c_target > 0.0);
                            let raw_cand = base_tgt + if need_gt { 1.0 } else { -1.0 } * d_frac * scale;
                            let tb = bounds[rule.target];
                            if tb.contains(raw_cand) { raw_cand }
                            else if need_gt { tb.hi.filter(|(h, _)| *h > base_tgt).map_or(raw_cand, |(h, _)| base_tgt + (h - base_tgt) * (0.25 + 0.5 * (d_frac / 10.0).min(1.0))) }
                            else { tb.lo.filter(|(l, _)| *l < base_tgt).map_or(raw_cand, |(l, _)| base_tgt - (base_tgt - l) * (0.25 + 0.5 * (d_frac / 10.0).min(1.0))) }
                        }
                    };
                    if cand.is_finite() { row[rule.target] = Value::Tensor(Tensor::scalar(cand)); changed = true; }
                }
            }
            if changed && !out.contains(&row) { out.push(row); }
        }
    }
    out
}

fn extract_linear_diff(source: &str, scope: &Scope, lhs: &Expr, rhs: &Expr, params: &BTreeMap<&str, usize>) -> Option<(BTreeMap<usize, f64>, f64)> {
    let (mut lc, lk) = extract_linear(source, scope, lhs, params)?;
    let (rc, rk) = extract_linear(source, scope, rhs, params)?;
    for (k, v) in rc { *lc.entry(k).or_insert(0.0) -= v; }
    Some((lc, lk - rk))
}

fn extract_linear(source: &str, scope: &Scope, expr: &Expr, params: &BTreeMap<&str, usize>) -> Option<(BTreeMap<usize, f64>, f64)> {
    match &expr.kind {
        ExprKind::Symbol(s) => {
            if let Some(&idx) = params.get(s.as_str()) { let mut m = BTreeMap::new(); m.insert(idx, 1.0); return Some((m, 0.0)); }
            let mut ev = Evaluation { source, scope, unknowns: Vec::new() };
            Some((BTreeMap::new(), ev.eval(expr).ok()??.value))
        }
        ExprKind::Literal { .. } => { let mut ev = Evaluation { source, scope, unknowns: Vec::new() }; Some((BTreeMap::new(), ev.eval(expr).ok()??.value)) }
        ExprKind::Neg(e) => { let (mut c, k) = extract_linear(source, scope, e, params)?; for v in c.values_mut() { *v = -*v; } Some((c, -k)) }
        ExprKind::Binary { op: BinaryOp::Add, lhs, rhs } => { let (mut lc, lk) = extract_linear(source, scope, lhs, params)?; let (rc, rk) = extract_linear(source, scope, rhs, params)?; for (k, v) in rc { *lc.entry(k).or_insert(0.0) += v; } Some((lc, lk + rk)) }
        ExprKind::Binary { op: BinaryOp::Sub, lhs, rhs } => extract_linear_diff(source, scope, lhs, rhs, params),
        ExprKind::Binary { op: BinaryOp::Mul, lhs, rhs } => {
            let ((lc, lk), (rc, rk)) = (extract_linear(source, scope, lhs, params)?, extract_linear(source, scope, rhs, params)?);
            if lc.is_empty() { Some((rc.into_iter().map(|(i, v)| (i, v * lk)).collect(), lk * rk)) }
            else if rc.is_empty() { Some((lc.into_iter().map(|(i, v)| (i, v * rk)).collect(), lk * rk)) }
            else { None }
        }
        ExprKind::Binary { op: BinaryOp::Div, lhs, rhs } => {
            let ((lc, lk), (rc, rk)) = (extract_linear(source, scope, lhs, params)?, extract_linear(source, scope, rhs, params)?);
            (rc.is_empty() && rk != 0.0).then(|| (lc.into_iter().map(|(i, v)| (i, v / rk)).collect(), lk / rk))
        }
        _ => None,
    }
}

pub(crate) fn extract_param_bound(source: &str, scope: &Scope, param: &str, pre: &Constraint) -> Option<(f64, CmpOp)> {
    let mut map = BTreeMap::new(); map.insert(param, 0);
    let (mut coeffs, offset) = extract_linear_diff(source, scope, &pre.lhs, &pre.rhs, &map)?;
    coeffs.retain(|_, c| c.is_finite() && *c != 0.0);
    let &c = coeffs.get(&0)?;
    if coeffs.len() != 1 || !offset.is_finite() { return None; }
    let val = -offset / c;
    let flip = |op| match op { CmpOp::Lt => CmpOp::Gt, CmpOp::Le => CmpOp::Ge, CmpOp::Gt => CmpOp::Lt, CmpOp::Ge => CmpOp::Le, o => o };
    val.is_finite().then_some((val, if c > 0.0 { pre.op } else { flip(pre.op) }))
}

pub(crate) fn dedup_f64(raw: Vec<f64>) -> Vec<f64> {
    let mut s = BTreeSet::new();
    raw.into_iter().filter(|v| v.is_finite() && s.insert((if *v == 0.0 { 0.0_f64 } else { *v }).to_bits())).collect()
}

pub(crate) fn fnv1a_hash(parts: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts { for &b in part.as_bytes() { h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3); } h = (h ^ 0xff).wrapping_mul(0x0100_0000_01b3); }
    if h == 0 { 0x9e37_79b9_7f4a_7c15 } else { h }
}

pub(crate) fn next_u64(s: &mut u64) -> u64 { *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27; s.wrapping_mul(0x2545_f491_4f6c_dd1d) }
pub(crate) fn next_unit_f64(s: &mut u64) -> f64 { ((next_u64(s) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) }
