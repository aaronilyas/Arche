//! Tier-1 deterministic property testing and counterexample shrinking for `ensures:`, `property:`, and `derive` steps.
//! Inputs: `Context`, `&FnDecl`/`&SpecDecl`/`&[FnParam]`, constraints, expressions; outputs: `Option<Counterexample>`, `Option<Span>`.

use crate::algebra::{Tensor, Value};
use crate::ast::{BinaryOp, CmpOp, Constraint, Counterexample, Expr, ExprKind, FnDecl, FnParam, Item, Program, SpecDecl, SpecDomainIR};
use crate::error::ArcheError;
use crate::{eval::{Halt, Number}, geometry::Geometry, interp::{Interpreter, Local}, interp_block::Flow};
use crate::prop_sample::{build_param_tuples, dedup_f64, extract_param_bound, fnv1a_hash, next_unit_f64, sample_tuples};
use crate::{numeric::Numeric, parse_derive::expr_contains_derivative, rational::Rat, regime::holds, signature::Context, span::Span, types::ValueType};
use std::{borrow::Cow, collections::BTreeMap};

const PROP_STEP_LIMIT: usize = 10_000;
const MAX_RAW_TUPLES: usize = 192;
const MAX_VALID_PROBES: usize = 32;
const MAX_SHRINK_ATTEMPTS: usize = 24;

struct Fail { actual: Option<f64>, expected: Option<f64>, residual: Option<f64>, reason: String }
impl Fail { fn msg(reason: String) -> Self { Self { actual: None, expected: None, residual: None, reason } } }
enum Probe { Skip, Pass, Fail(Fail) }
enum Cmp { Hold, Inconclusive, Violated(Option<f64>, Option<f64>, Option<f64>) }

/// Property-tests `decl`'s `ensures` clause on valid multi-scale inputs, returning a shrunk counterexample on failure.
pub(crate) fn test_fn_ensures(
    context: Context, decl: &FnDecl, ensures: &Constraint, preconditions: &[Constraint],
    spec_name: Option<&str>, domain_hints: &BTreeMap<String, Vec<f64>>, span: Span,
) -> Option<Counterexample> {
    if expr_contains_derivative(&ensures.lhs) || expr_contains_derivative(&ensures.rhs) { return None; }
    let sig = context.functions.get(decl.name.name.as_str())?;
    let empty = BTreeMap::new();
    let tuples = build_param_tuples(context, spec_name.unwrap_or(""), &decl.name.name, &decl.params, &sig.params, preconditions, domain_hints, &empty, MAX_RAW_TUPLES)?;
    let clause = ensures.span.slice(context.source).trim().to_owned();
    run_param_probes(&decl.params, &tuples, &clause, span, |args| {
        let Some(mut interp) = prepare_interp(context, sig.geometry, &decl.params, &sig.params, args, preconditions) else { return Probe::Skip; };
        let assign = fmt_assign(decl.params.iter().map(|p| p.name.name.as_str()), args);
        let ret = match interp.block_expected(&decl.body, sig.returns.as_ref()) {
            Ok(Flow::End(Some(v)) | Flow::Return(v)) => match &sig.returns {
                Some(rt) => match interp.coerce_value(decl.name.span, v, rt) {
                    Ok(c) => c,
                    Err(e) if is_fp_overflow(&e) => return Probe::Skip,
                    Err(e) => return Probe::Fail(Fail::msg(format!("runtime error `{}` on valid input ({assign})", fmt_halt(&e)))),
                },
                None => v,
            },
            Ok(_) => return Probe::Fail(Fail::msg(format!("function produced no return value on ({assign})"))),
            Err(e) if is_fp_overflow(&e) => return Probe::Skip,
            Err(e) => return Probe::Fail(Fail::msg(format!("runtime error `{}` on valid input ({assign})", fmt_halt(&e)))),
        };
        let extra_scale = decl.body.tail.as_deref().map_or(0.0, |t| additive_scale(&mut interp, t));
        interp.locals.push(Local { name: Cow::Borrowed("result"), value: ret.clone(), ty: sig.returns.clone() });
        match eval_cmp(&mut interp, &ensures.lhs, ensures.op, &ensures.rhs, extra_scale) {
            Ok(Cmp::Hold | Cmp::Inconclusive) => Probe::Pass,
            Ok(Cmp::Violated(a, e, r)) => Probe::Fail(Fail { actual: a.or_else(|| value_to_f64(&ret)), expected: e, residual: r, reason: format!("counterexample ({assign}) yields result = {}", fmt_val(&ret)) }),
            Err(e) if is_fp_overflow(&e) => Probe::Skip,
            Err(e) => Probe::Fail(Fail { actual: value_to_f64(&ret), expected: None, residual: None, reason: format!("postcondition runtime error `{}` on ({assign}) yielding result = {}", fmt_halt(&e), fmt_val(&ret)) }),
        }
    })
}

/// Property-tests a `spec` `property:` assertion over its `forall` domains, returning a shrunk counterexample on failure.
pub(crate) fn test_property_assertion(
    context: Context, spec: &SpecDecl, domains: &[SpecDomainIR], assertion: &Expr, target_span: Span,
) -> Option<Counterexample> {
    if expr_contains_derivative(assertion) || domains.iter().any(|d| !d.lower_si.is_finite() || !d.upper_si.is_finite() || d.lower_si > d.upper_si) { return None; }
    let expr_text = assertion.span.slice(context.source).trim();
    let grid: Vec<Vec<Value<f64>>> = domains.iter().map(|d| {
        let span = d.upper_si - d.lower_si;
        let mut pts = vec![d.lower_si + 0.5 * span, d.lower_si + 0.25 * span, d.lower_si + 0.75 * span, d.lower_si + 0.05 * span, d.lower_si + 0.95 * span, d.lower_si, d.upper_si];
        if d.lower_si > 0.0 && d.lower_si < d.upper_si { let r = d.upper_si / d.lower_si; if r.is_finite() { pts.extend([d.lower_si * r.sqrt(), d.lower_si * r.powf(0.25)]); } }
        let mut seed = fnv1a_hash(&[&spec.name.name, &d.name, expr_text]);
        for _ in 0..3 { pts.push(d.lower_si + next_unit_f64(&mut seed) * span); }
        dedup_f64(pts).into_iter().filter(|v| (d.lower_si..=d.upper_si).contains(v)).map(|v| Value::Tensor(Tensor::scalar(v))).collect()
    }).collect();
    let bounds: Vec<(f64, f64)> = domains.iter().map(|d| (d.lower_si, d.upper_si)).collect();
    let eval = |vals: &[Value<f64>]| -> Probe {
        let mut interp = Interpreter::new(context, Numeric { source: context.source }, Geometry::Line).with_step_limit(PROP_STEP_LIMIT);
        for (d, val) in domains.iter().zip(vals.iter().cloned()) { interp.locals.push(Local { name: Cow::Borrowed(d.name.as_str()), value: val, ty: Some(ValueType::Scalar(d.dimension)) }); }
        let assign = fmt_assign(domains.iter().map(|d| d.name.as_str()), vals);
        match interp.eval(assertion) {
            Ok(Value::Bool(true)) => Probe::Pass,
            Ok(Value::Bool(false)) => Probe::Fail(Fail::msg(format!("property `{expr_text}` falsified on ({assign})"))),
            Ok(_) => Probe::Fail(Fail::msg(format!("property `{expr_text}` did not evaluate to a boolean on ({assign})"))),
            Err(e) if is_fp_overflow(&e) => Probe::Skip,
            Err(e) => Probe::Fail(Fail::msg(format!("property `{expr_text}` failed with runtime error `{}` on ({assign})", fmt_halt(&e)))),
        }
    };
    for vals in sample_tuples(&grid, MAX_VALID_PROBES * 2) {
        if let Probe::Fail(fail) = eval(&vals) {
            let (shrunk, sf) = shrink_tuple(vals, fail, Some(&bounds), &eval);
            return Some(Counterexample { inputs: collect_inputs(domains.iter().map(|d| d.name.as_str()), &shrunk), clause: expr_text.to_owned(), actual: None, expected: None, residual: None, reason: sf.reason, span: target_span });
        }
    }
    None
}

/// Property-tests a `derive` step comparison under `preconditions` and `prior_bindings`, returning a shrunk counterexample on failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn test_derive_step(
    context: Context, derive_name: &str, params: &[FnParam], param_tys: &[Option<ValueType>],
    preconditions: &[Constraint], prior_bindings: &[(String, Expr)], lhs: &Expr, op: CmpOp, rhs: &Expr, step_span: Span,
) -> Option<Counterexample> {
    if expr_contains_derivative(lhs) || expr_contains_derivative(rhs) { return None; }
    let mut skipped_names = std::collections::BTreeSet::new();
    let mut exec_bindings = Vec::new();
    for (name, expr) in prior_bindings {
        let mut syms = Vec::new();
        crate::scope::collect_symbols(expr, &mut syms);
        if expr_contains_derivative(expr) || syms.iter().any(|(n, _)| skipped_names.contains(*n)) {
            skipped_names.insert(name.as_str());
        } else {
            skipped_names.remove(name.as_str());
            exec_bindings.push((name, expr));
        }
    }
    let mut goal_syms = Vec::new();
    crate::scope::collect_symbols(lhs, &mut goal_syms);
    crate::scope::collect_symbols(rhs, &mut goal_syms);
    if goal_syms.iter().any(|(n, _)| skipped_names.contains(*n)) { return None; }

    let empty = BTreeMap::new();
    let mut extra_consts: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let goal_c = Constraint { lhs: lhs.clone(), op, rhs: rhs.clone(), kind: crate::ast::ConstraintKind::DeriveStep, span: step_span };
    let empty_scope = crate::scope::Scope::default();
    for p in params {
        if let Some((val, _)) = extract_param_bound(context.source, &empty_scope, &p.name.name, &goal_c) {
            let s = val.abs().max(1.0);
            extra_consts.insert(p.name.name.clone(), vec![val, val - 1e-4 * s, val + 1e-4 * s]);
        }
    }
    let tuples = build_param_tuples(context, "", derive_name, params, param_tys, preconditions, &empty, &extra_consts, MAX_RAW_TUPLES)?;
    let clause = format!("{} {} {}", lhs.span.slice(context.source).trim(), op.symbol(), rhs.span.slice(context.source).trim());
    run_param_probes(params, &tuples, &clause, step_span, |args| {
        let Some(mut interp) = prepare_interp(context, Geometry::Line, params, param_tys, args, preconditions) else { return Probe::Skip; };
        let assign = fmt_assign(params.iter().map(|p| p.name.name.as_str()), args);
        for &(name, expr) in &exec_bindings {
            match interp.eval(expr) {
                Ok(val) => interp.locals.push(Local { name: Cow::Borrowed(name.as_str()), value: val, ty: context.expr_types.get(expr.span).cloned() }),
                Err(e) if is_fp_overflow(&e) => return Probe::Skip,
                Err(e) => return Probe::Fail(Fail::msg(format!("binding `{name}` failed with runtime error `{}` on ({assign})", fmt_halt(&e)))),
            }
        }
        match eval_cmp(&mut interp, lhs, op, rhs, 0.0) {
            Ok(Cmp::Hold | Cmp::Inconclusive) => Probe::Pass,
            Ok(Cmp::Violated(actual, expected, residual)) => Probe::Fail(Fail {
                actual, expected, residual,
                reason: match (actual, expected) {
                    (Some(a), Some(e)) => format!("derive `{derive_name}` step falsified on ({assign}) (lhs = {a:.6}, rhs = {e:.6})"),
                    _ => format!("derive `{derive_name}` step falsified on ({assign})"),
                },
            }),
            Err(e) if is_fp_overflow(&e) => Probe::Skip,
            Err(e) => Probe::Fail(Fail::msg(format!("derive `{derive_name}` step runtime error `{}` on ({assign})", fmt_halt(&e)))),
        }
    })
}

/// Returns the body/tail span of the first candidate function called inside `expr`.
pub(crate) fn called_cand_fn_span(expr: &Expr, cand_prog: &Program) -> Option<Span> {
    let mut called = Vec::new();
    expr.walk(&mut |e| if let ExprKind::Call { function, .. } = &e.kind { called.push(function.name.as_str()); }, &mut |_| {});
    called.into_iter().find_map(|name| cand_prog.items.iter().find_map(|item| match item {
        Item::Function(f) if f.name.name == name => Some(f.body.tail.as_ref().map_or(f.body.span, |t| t.span)),
        _ => None,
    }))
}

fn prepare_interp<'a>(context: Context<'a>, geom: Geometry, params: &'a [FnParam], param_tys: &[Option<ValueType>], args: &[Value<f64>], preconditions: &'a [Constraint]) -> Option<Interpreter<'a, Numeric<'a>>> {
    let mut interp = Interpreter::new(context, Numeric { source: context.source }, geom).with_step_limit(PROP_STEP_LIMIT);
    for ((p, ty), val) in params.iter().zip(param_tys).zip(args.iter().cloned()) { interp.locals.push(Local { name: Cow::Borrowed(p.name.name.as_str()), value: val, ty: ty.clone() }); }
    preconditions.iter().all(|pre| {
        let (Ok(lv), Ok(rv)) = (interp.eval(&pre.lhs), interp.eval(&pre.rhs)) else { return false };
        match (value_to_f64(&lv), value_to_f64(&rv)) {
            (Some(l), Some(r)) => holds(pre.op, Number::new(l), Number::new(r)),
            _ => matches!(pre.op, CmpOp::Eq | CmpOp::Ne) && ((pre.op == CmpOp::Eq) == (lv == rv)),
        }
    }).then_some(interp)
}

fn run_param_probes(params: &[FnParam], tuples: &[Vec<Value<f64>>], clause: &str, span: Span, eval: impl Fn(&[Value<f64>]) -> Probe) -> Option<Counterexample> {
    let finish = |args: Vec<Value<f64>>, fail: Fail| {
        let (shrunk, sf) = shrink_tuple(args, fail, None, &eval);
        Counterexample { inputs: collect_inputs(params.iter().map(|p| p.name.name.as_str()), &shrunk), clause: clause.to_owned(), actual: sf.actual, expected: sf.expected, residual: sf.residual, reason: sf.reason, span }
    };
    let (mut tested, mut did_scale) = (0usize, false);
    for args in tuples {
        if tested >= MAX_VALID_PROBES { break; }
        match eval(args) { Probe::Skip => continue, Probe::Fail(f) => return Some(finish(args.clone(), f)), Probe::Pass => tested += 1 }
        if !did_scale && args.iter().any(|v| matches!(v, Value::Tensor(t) if t.items.len() == 1 && t.items[0] != 0.0)) {
            did_scale = true;
            for factor in [2.0_f64, 0.5, 5.0] {
                if tested >= MAX_VALID_PROBES { break; }
                let scaled: Option<Vec<_>> = args.iter().map(|v| match v { Value::Tensor(t) if t.items.len() == 1 => (t.items[0] * factor).is_finite().then(|| Value::Tensor(Tensor::scalar(t.items[0] * factor))), other => Some(other.clone()) }).collect();
                if let Some(s) = scaled.filter(|s| s != args) { match eval(&s) { Probe::Skip => {} Probe::Fail(f) => return Some(finish(s, f)), Probe::Pass => tested += 1 } }
            }
        }
    }
    None
}

fn shrink_tuple(mut best: Vec<Value<f64>>, mut fail: Fail, bounds: Option<&[(f64, f64)]>, eval: &impl Fn(&[Value<f64>]) -> Probe) -> (Vec<Value<f64>>, Fail) {
    let mut attempts = 0usize;
    let try_set = |best: &mut [Value<f64>], fail: &mut Fail, att: &mut usize, idx: usize, val: Value<f64>| {
        if *att >= MAX_SHRINK_ATTEMPTS { return false; }
        *att += 1;
        let prev = std::mem::replace(&mut best[idx], val);
        if let Probe::Fail(next) = eval(best) { *fail = next; true } else { best[idx] = prev; false }
    };
    for idx in 0..best.len() {
        if attempts >= MAX_SHRINK_ATTEMPTS { break; }
        match best[idx].clone() {
            Value::Tensor(t) if t.items.len() == 1 => {
                let (mut cur, dom) = (t.items[0], bounds.and_then(|b| b.get(idx).copied()));
                let in_dom = |c: f64| dom.is_none_or(|(lo, hi)| (lo..=hi).contains(&c));
                let cands = match dom {
                    Some((lo, hi)) => [0.5 * (lo + hi), lo, hi, lo.ceil(), hi.floor(), 0.0, 1.0, -1.0, 2.0, cur.round()],
                    None => [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 10.0, 0.1, cur.round()],
                };
                for c in cands { if in_dom(c) && is_simpler_f64(c, cur) && try_set(&mut best, &mut fail, &mut attempts, idx, Value::Tensor(Tensor::scalar(c))) { cur = c; if cur == 0.0 { break; } } }
                if cur != 0.0 && cur != 1.0 && cur != -1.0 {
                    let target = match dom { Some((lo, hi)) if (lo..=hi).contains(&0.0) => 0.0, Some((lo, hi)) if (lo..=hi).contains(&1.0) => 1.0, Some((lo, _)) => lo, None if cur > 1.0 => 1.0, None => 0.0 };
                    let (mut lo_bs, mut hi_bs) = (target, cur);
                    for _ in 0..3 {
                        if attempts >= MAX_SHRINK_ATTEMPTS || (hi_bs - lo_bs).abs() < 1e-6 { break; }
                        let mid = 0.5 * (lo_bs + hi_bs);
                        if !mid.is_finite() || mid.to_bits() == hi_bs.to_bits() { break; }
                        if try_set(&mut best, &mut fail, &mut attempts, idx, Value::Tensor(Tensor::scalar(mid))) { cur = mid; hi_bs = mid; } else { lo_bs = mid; }
                    }
                    let rnd = cur.round();
                    if in_dom(rnd) && is_simpler_f64(rnd, cur) { try_set(&mut best, &mut fail, &mut attempts, idx, Value::Tensor(Tensor::scalar(rnd))); }
                }
            }
            Value::Int(mut cur) => for c in [0, 1, -1, 2, -2, cur / 2] {
                if c != cur && (c.unsigned_abs() < cur.unsigned_abs() || (c.unsigned_abs() == cur.unsigned_abs() && c > cur)) && try_set(&mut best, &mut fail, &mut attempts, idx, Value::Int(c)) { cur = c; }
            },
            Value::Rat(mut cur) => for c in [Rat::ZERO, Rat::ONE, Rat::from_int(-1), Rat::from_int(2), Rat::from_int(-2)] {
                if is_simpler_f64(c.to_f64(), cur.to_f64()) && try_set(&mut best, &mut fail, &mut attempts, idx, Value::Rat(c)) { cur = c; }
            },
            Value::Bool(true) => { try_set(&mut best, &mut fail, &mut attempts, idx, Value::Bool(false)); }
            _ => {}
        }
    }
    (best, fail)
}

fn eval_cmp<'a>(interp: &mut Interpreter<'a, Numeric<'a>>, lhs: &'a Expr, op: CmpOp, rhs: &'a Expr, extra_scale: f64) -> Result<Cmp, Halt> {
    let (lv, rv) = (interp.eval(lhs)?, interp.eval(rhs)?);
    if let (Some(l), Some(r)) = (value_to_f64(&lv), value_to_f64(&rv)) {
        let add_mag = additive_scale(interp, lhs).max(additive_scale(interp, rhs)).max(extra_scale);
        let scale = l.abs().max(r.abs()).max(add_mag);
        let tol = 1e-12 * scale;
        let approx_eq = (l - r).abs() <= tol;
        let ok = match op {
            CmpOp::Eq => approx_eq,
            CmpOp::Ne => !approx_eq,
            CmpOp::Lt => !approx_eq && l < r,
            CmpOp::Le => approx_eq || l < r,
            CmpOp::Gt => !approx_eq && l > r,
            CmpOp::Ge => approx_eq || l > r,
        };
        if ok { return Ok(Cmp::Hold); }
        return Ok(Cmp::Violated(Some(l), Some(r), (l.is_finite() && r.is_finite()).then(|| (l - r).abs()).filter(|d| d.is_finite())));
    }
    Ok(match op { CmpOp::Eq | CmpOp::Ne => if (op == CmpOp::Eq) == (lv == rv) { Cmp::Hold } else { Cmp::Violated(None, None, None) }, _ => Cmp::Inconclusive })
}

fn additive_scale<'a>(interp: &mut Interpreter<'a, Numeric<'a>>, expr: &'a Expr) -> f64 {
    match &expr.kind {
        ExprKind::Binary { op: BinaryOp::Add | BinaryOp::Sub, lhs, rhs } => {
            let l = interp.eval(lhs).ok().and_then(|v| value_to_f64(&v)).map_or(0.0, f64::abs);
            let r = interp.eval(rhs).ok().and_then(|v| value_to_f64(&v)).map_or(0.0, f64::abs);
            l.max(r).max(additive_scale(interp, lhs)).max(additive_scale(interp, rhs))
        }
        ExprKind::Neg(e) => additive_scale(interp, e),
        _ => 0.0,
    }
}

fn is_fp_overflow(h: &Halt) -> bool {
    matches!(h, Halt::Invalid(ds) if !ds.is_empty() && ds.iter().all(|d| matches!(&d.error, ArcheError::RuntimeFailed { reason, .. } if reason.starts_with("floating-point overflow"))))
}

fn is_simpler_f64(cand: f64, cur: f64) -> bool {
    let rank = |x: f64| -> (u8, f64) {
        let (x, p) = (if x == 0.0 { 0.0 } else { x }, if x < 0.0 { 0.25 } else { 0.0 });
        if x == 0.0 { (0, 0.0) } else if x == 1.0 { (1, 1.0) } else if x == -1.0 { (2, 1.0) }
        else if x.fract() == 0.0 && x.abs() <= 1e6 { (3, x.abs() + p) } else if (x * 2.0).fract() == 0.0 && x.abs() <= 1e3 { (4, x.abs() + p) } else { (5, x.abs() + p) }
    };
    if !cand.is_finite() || cand == cur { return false; }
    let ((rc, vc), (rb, vb)) = (rank(cand), rank(cur));
    rc < rb || (rc == rb && vc < vb)
}

fn collect_inputs<'a>(names: impl Iterator<Item = &'a str>, vals: &[Value<f64>]) -> BTreeMap<String, f64> { names.zip(vals).filter_map(|(n, v)| value_to_f64(v).filter(|x| x.is_finite()).map(|x| (n.to_owned(), x))).collect() }
fn value_to_f64(v: &Value<f64>) -> Option<f64> { match v { Value::Tensor(t) if t.items.len() == 1 => Some(t.items[0]), Value::Int(n) => Some(*n as f64), Value::Rat(r) => Some(r.to_f64()), Value::Bool(b) => Some(f64::from(u8::from(*b))), _ => None } }
fn fmt_halt(h: &Halt) -> String { match h { Halt::Invalid(ds) => ds.iter().map(|d| d.error.to_string()).collect::<Vec<_>>().join("; "), Halt::Blocked => "blocked by prior error".to_owned(), Halt::Irreducible => "irreducible expression".to_owned() } }
fn fmt_assign<'a>(names: impl Iterator<Item = &'a str>, vals: &[Value<f64>]) -> String { let s = names.zip(vals).map(|(n, v)| format!("{n} = {}", fmt_val(v))).collect::<Vec<_>>().join(", "); if s.is_empty() { "no inputs".to_owned() } else { s } }
fn fmt_val(v: &Value<f64>) -> String { match v { Value::Tensor(t) if t.items.len() == 1 => format!("{:.6}", t.items[0]), Value::Int(n) => n.to_string(), Value::Rat(r) => r.to_string(), Value::Bool(b) => b.to_string(), _ => "<val>".to_owned() } }
