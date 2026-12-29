//! Deterministic multi-scale concrete probing for `fn` `ensures:` postconditions and `spec` `property:` assertions.
//! Inputs: `Context`, `&FnDecl` or `SpecDomainIR`s, constraints/assertions; outputs: violation messages or `E0017` diagnostics.

use crate::algebra::{Tensor, Value};
use crate::ast::{CmpOp, Constraint, Expr, ExprKind, FnDecl, Item, Program, SpecDecl, SpecDomainIR};
use crate::ast_norm::spec_err;
use crate::checker::CheckOutcome;
use crate::eval::{Evaluation, Halt, Number};
use crate::geometry::Geometry;
use crate::interp::{Interpreter, Local};
use crate::numeric::Numeric;
use crate::regime::holds;
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::types::ValueType;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

const MAX_RAW_TUPLES: usize = 256;
const MAX_VALID_PROBES: usize = 32;

/// Probes `decl` on a deterministic multi-scale grid; returns a violation reason on falsification or runtime error.
pub(crate) fn probe_fn_ensures(
    context: Context,
    decl: &FnDecl,
    ensures: &Constraint,
    preconditions: &[Constraint],
    spec_name: Option<&str>,
    domain_hints: &BTreeMap<String, Vec<f64>>,
) -> Option<String> {
    let sig = context.functions.get(decl.name.name.as_str())?;
    let mut param_grid: Vec<Vec<Value<f64>>> = Vec::new();
    for (p, ty) in decl.params.iter().zip(&sig.params) {
        let vals = match ty {
            Some(ValueType::Scalar(_)) => scalar_probes(
                context, spec_name.unwrap_or(""), &decl.name.name, &p.name.name, preconditions, domain_hints,
            )
            .into_iter()
            .map(|v| Value::Tensor(Tensor::scalar(v)))
            .collect(),
            Some(ValueType::Int) => int_probes(spec_name.unwrap_or(""), &decl.name.name, &p.name.name)
                .into_iter()
                .map(Value::Int)
                .collect(),
            Some(ValueType::Bool) => vec![Value::Bool(true), Value::Bool(false)],
            _ => return None,
        };
        param_grid.push(vals);
    }

    let mut tested_valid = 0usize;
    for args in sample_tuples(&param_grid, MAX_RAW_TUPLES) {
        if tested_valid >= MAX_VALID_PROBES { break; }
        let mut interp = Interpreter::new(context, Numeric { source: context.source }, sig.geometry);
        for ((p, ty), val) in decl.params.iter().zip(&sig.params).zip(args.iter().cloned()) {
            interp.locals.push(Local { name: Cow::Borrowed(p.name.name.as_str()), value: val, ty: ty.clone() });
        }
        if !preconditions.iter().all(|pre| matches!(eval_constraint_numeric(&mut interp, pre), Ok(Some(true)))) {
            continue;
        }
        tested_valid += 1;
        let assign = format_assignment(decl.params.iter().map(|p| p.name.name.as_str()), &args);
        let raw_ret = match interp.block_expected(&decl.body, sig.returns.as_ref()) {
            Ok(crate::interp_block::Flow::End(Some(v)) | crate::interp_block::Flow::Return(v)) => v,
            Ok(_) => return Some(format!("function produced no return value on ({assign})")),
            Err(err) => return Some(format!("runtime error `{}` on valid input ({assign})", fmt_halt(&err))),
        };
        let ret_val = match &sig.returns {
            Some(rt) => match interp.coerce_value(decl.name.span, raw_ret, rt) {
                Ok(v) => v,
                Err(err) => return Some(format!("runtime error `{}` on valid input ({assign})", fmt_halt(&err))),
            },
            None => raw_ret,
        };
        interp.locals.push(Local { name: Cow::Borrowed("result"), value: ret_val.clone(), ty: sig.returns.clone() });
        match eval_constraint_numeric(&mut interp, ensures) {
            Ok(Some(false)) => return Some(format!("counterexample ({assign}) yields result = {}", fmt_val(&ret_val))),
            Err(err) => return Some(format!("postcondition runtime error `{err}` on ({assign}) yielding result = {}", fmt_val(&ret_val))),
            Ok(Some(true) | None) => {}
        }
    }
    None
}

/// Probes a `spec` `property:` assertion across its `forall` domains; returns `false` if falsified or errored.
pub(crate) fn probe_property_assertion(
    context: Context,
    spec: &SpecDecl,
    domains: &[SpecDomainIR],
    assertion: &Expr,
    cand_prog: &Program,
    fallback_span: Span,
    outcome: &mut CheckOutcome,
) -> bool {
    let grid: Vec<Vec<Value<f64>>> = domains
        .iter()
        .map(|d| {
            let span = d.upper_si - d.lower_si;
            let mut seed = fnv1a_hash(&[&spec.name.name, &d.name, assertion.span.slice(context.source)]);
            let mut pts = vec![
                d.lower_si + 0.5 * span, d.lower_si + 0.25 * span, d.lower_si + 0.75 * span,
                d.lower_si + 0.05 * span, d.lower_si + 0.95 * span,
            ];
            for _ in 0..3 { pts.push(d.lower_si + next_unit_f64(&mut seed) * span); }
            pts.into_iter().map(|v| Value::Tensor(Tensor::scalar(v))).collect()
        })
        .collect();
    let target_span = called_cand_fn_span(assertion, cand_prog).unwrap_or(fallback_span);
    let expr_text = assertion.span.slice(context.source).trim();
    for vals in sample_tuples(&grid, 32) {
        let mut interp = Interpreter::new(context, Numeric { source: context.source }, Geometry::Line);
        for (d, val) in domains.iter().zip(vals.iter().cloned()) {
            interp.locals.push(Local {
                name: Cow::Owned(d.name.clone()), value: val, ty: Some(ValueType::Scalar(d.dimension)),
            });
        }
        let assign = format_assignment(domains.iter().map(|d| d.name.as_str()), &vals);
        let failure = match interp.eval(assertion) {
            Ok(Value::Bool(true)) => None,
            Ok(Value::Bool(false)) => Some(format!("property `{expr_text}` falsified by concrete probe ({assign})")),
            Ok(_) => Some(format!("property `{expr_text}` did not evaluate to a boolean on ({assign})")),
            Err(err) => Some(format!("property `{expr_text}` failed with runtime error `{}` on ({assign})", fmt_halt(&err))),
        };
        if let Some(msg) = failure {
            outcome.diagnostics.push(spec_err(&spec.name.name, "property", msg, target_span).with_related(assertion.span));
            return false;
        }
    }
    true
}

pub(crate) fn called_cand_fn_span(expr: &Expr, cand_prog: &Program) -> Option<Span> {
    let mut called = Vec::new();
    expr.walk(&mut |e| if let ExprKind::Call { function, .. } = &e.kind { called.push(function.name.as_str()); }, &mut |_| {});
    for name in called {
        for item in &cand_prog.items {
            if let Item::Function(f) = item {
                if f.name.name == name {
                    return Some(f.body.tail.as_ref().map_or(f.body.span, |t| t.span));
                }
            }
        }
    }
    None
}

fn scalar_probes(
    context: Context, spec_name: &str, fn_name: &str, param_name: &str,
    preconditions: &[Constraint], domain_hints: &BTreeMap<String, Vec<f64>>,
) -> Vec<f64> {
    let mut raw = Vec::new();
    if let Some(hints) = domain_hints.get(param_name) { raw.extend(hints.iter().copied()); }
    let empty_scope = Scope::default();
    for pre in preconditions {
        if let Some(b) = extract_param_bound(context.source, &empty_scope, param_name, pre) {
            let step = b.abs().max(1.0);
            raw.extend([b + 1e-4 * step, b + 0.37 * step, b + 1.73 * step, b - 1e-4 * step, b - 0.37 * step, b - 1.73 * step, b]);
        }
    }
    let mut seed = fnv1a_hash(&[spec_name, fn_name, param_name]);
    for scale in [1e-3, 1.0, 1e2] {
        let u = 0.1 + 8.9 * next_unit_f64(&mut seed);
        raw.extend([u * scale, -u * scale]);
    }
    raw.extend([1e-6, 1e-3, 0.13, 0.5, 1.0, 2.0, 3.0, 7.5, 100.0, 1e4, -0.5, -1.0, -3.0, -100.0, 0.0]);
    let mut seen = BTreeSet::new();
    raw.into_iter().filter(|v| v.is_finite() && seen.insert(v.to_bits())).collect()
}

fn extract_param_bound(source: &str, scope: &Scope, param_name: &str, pre: &Constraint) -> Option<f64> {
    let mut ev = Evaluation { source, scope, unknowns: Vec::new() };
    let expr = match (&pre.lhs.kind, &pre.rhs.kind) {
        (ExprKind::Symbol(s), _) if s == param_name => &pre.rhs,
        (_, ExprKind::Symbol(s)) if s == param_name => &pre.lhs,
        _ => return None,
    };
    ev.eval(expr).ok().flatten().map(|n| n.value).filter(|v| v.is_finite())
}

fn int_probes(spec_name: &str, fn_name: &str, param_name: &str) -> Vec<i64> {
    let mut seed = fnv1a_hash(&[spec_name, fn_name, param_name]);
    let r1 = (next_u64(&mut seed) % 97) as i64 + 4;
    let r2 = -((next_u64(&mut seed) % 89) as i64 + 2);
    vec![1, 2, 3, -1, 0, r1, r2, 17, -13, 100]
}

fn fnv1a_hash(parts: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in part.as_bytes() { h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3); }
        h = (h ^ 0xff).wrapping_mul(0x0100_0000_01b3);
    }
    if h == 0 { 0x9e37_79b9_7f4a_7c15 } else { h }
}

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn next_unit_f64(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn fmt_halt(halt: &Halt) -> String {
    match halt {
        Halt::Invalid(diags) => diags.iter().map(|d| d.error.to_string()).collect::<Vec<_>>().join("; "),
        Halt::Blocked => "blocked by prior error".to_owned(),
        Halt::Irreducible => "irreducible expression".to_owned(),
    }
}

fn eval_constraint_numeric<'a>(
    interp: &mut Interpreter<'a, Numeric<'a>>,
    c: &'a Constraint,
) -> Result<Option<bool>, String> {
    let lv = interp.eval(&c.lhs).map_err(|e| fmt_halt(&e))?;
    let rv = interp.eval(&c.rhs).map_err(|e| fmt_halt(&e))?;
    if let (Some(l), Some(r)) = (value_to_f64(&lv), value_to_f64(&rv)) {
        return Ok(Some(holds(c.op, Number::new(l), Number::new(r))));
    }
    match c.op {
        CmpOp::Eq => Ok(Some(lv == rv)),
        CmpOp::Ne => Ok(Some(lv != rv)),
        _ => Ok(None),
    }
}

fn value_to_f64(v: &Value<f64>) -> Option<f64> {
    match v {
        Value::Tensor(t) if t.items.len() == 1 => Some(t.items[0]),
        Value::Int(n) => Some(*n as f64),
        Value::Rat(r) => Some(r.to_f64()),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

fn format_assignment<'a>(names: impl Iterator<Item = &'a str>, vals: &[Value<f64>]) -> String {
    names.zip(vals).map(|(n, v)| format!("{n} = {}", fmt_val(v))).collect::<Vec<_>>().join(", ")
}

fn fmt_val(v: &Value<f64>) -> String {
    match v {
        Value::Tensor(t) if t.items.len() == 1 => format!("{:.6}", t.items[0]),
        Value::Int(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => "<val>".to_owned(),
    }
}

pub(crate) fn sample_tuples(grid: &[Vec<Value<f64>>], cap: usize) -> Vec<Vec<Value<f64>>> {
    if grid.is_empty() { return vec![Vec::new()]; }
    let mut acc: Vec<Vec<Value<f64>>> = vec![Vec::new()];
    for col in grid {
        let mut next = Vec::new();
        for prefix in &acc {
            for item in col {
                let mut row = prefix.clone();
                row.push(item.clone());
                next.push(row);
                if next.len() >= cap { break; }
            }
            if next.len() >= cap { break; }
        }
        acc = next;
    }
    acc
}
