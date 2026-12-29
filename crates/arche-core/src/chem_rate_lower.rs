//! Exact rational rate expression evaluator, lossless exact lowering, and Wegscheider `OracleObligation` builder.
//! Inputs: `&str` source, `&Expr`, `&NetworkDecl`, `&Scope`, cycle `&[i64]`; outputs: `EvalRat`, `Option<OracleObligation>`.

use crate::ast::{BinaryOp, CmpOp, ConstraintKind, Expr, ExprKind, NetworkDecl, UnitExpr};
use crate::chem_wegscheider::RateInfo;
use crate::constants;
use crate::eval::Halt;
use crate::geometry::Geometry;
use crate::infer::static_rational_exp;
use crate::quantity::{apply_unit_rat, resolve_unit_scale, UnitScale};
use crate::rational::Rat;
use crate::regime::OracleObligation;
use crate::relation::{Instruction, Relation};
use crate::scope::{collect_symbols, Scope};
use crate::signature::Context;
use crate::span::Span;
use crate::symbolic::Reducer;
use crate::unit_table::RatScale;
use std::collections::BTreeMap;

const MAX_EXACT_F64_INT: u128 = 1u128 << 53;

/// Result of attempting exact `Rat` evaluation; `Overflow` strictly dominates `NonRational`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvalRat {
    Exact(Rat),
    Overflow,
    NonRational,
}

/// Evaluates an expression in exact checked `Rat` arithmetic with exact SI unit scaling.
pub(crate) fn eval_rat_expr<'a>(
    source: &str,
    expr: &Expr,
    params: &BTreeMap<&'a str, &'a Expr>,
    visiting: &mut Vec<&'a str>,
) -> EvalRat {
    match &expr.kind {
        ExprKind::Literal { unit, .. } => eval_literal_rat(source, expr, unit.as_ref()),
        ExprKind::Symbol(name) => {
            let Some((&key, &val_expr)) = params.get_key_value(name.as_str()) else { return EvalRat::NonRational };
            if visiting.contains(&key) { return EvalRat::NonRational; }
            visiting.push(key);
            let res = eval_rat_expr(source, val_expr, params, visiting);
            visiting.pop();
            res
        }
        ExprKind::Neg(inner) => match eval_rat_expr(source, inner, params, visiting) {
            EvalRat::Exact(r) => r.neg().map_or(EvalRat::Overflow, EvalRat::Exact),
            other => other,
        },
        ExprKind::Binary { op, lhs, rhs } => {
            let (l, r) = (eval_rat_expr(source, lhs, params, visiting), eval_rat_expr(source, rhs, params, visiting));
            match (l, r) {
                (EvalRat::Overflow, _) | (_, EvalRat::Overflow) => EvalRat::Overflow,
                (EvalRat::NonRational, _) | (_, EvalRat::NonRational) => EvalRat::NonRational,
                (EvalRat::Exact(a), EvalRat::Exact(b)) => match op {
                    BinaryOp::Add => a.checked_add(b).map_or(EvalRat::Overflow, EvalRat::Exact),
                    BinaryOp::Sub => a.checked_sub(b).map_or(EvalRat::Overflow, EvalRat::Exact),
                    BinaryOp::Mul => a.checked_mul(b).map_or(EvalRat::Overflow, EvalRat::Exact),
                    BinaryOp::Div if b.is_zero() => EvalRat::NonRational,
                    BinaryOp::Div => a.checked_div(b).map_or(EvalRat::Overflow, EvalRat::Exact),
                    BinaryOp::Mod => EvalRat::NonRational,
                },
            }
        }
        ExprKind::Pow { base, exponent } => {
            let Some(exp_i) = static_rational_exp(exponent).and_then(|r| r.as_int()) else {
                return EvalRat::NonRational;
            };
            match eval_rat_expr(source, base, params, visiting) {
                EvalRat::Exact(b) if b.is_zero() && exp_i < 0 => EvalRat::NonRational,
                EvalRat::Exact(b) => b.checked_pow(i64::from(exp_i)).map_or(EvalRat::Overflow, EvalRat::Exact),
                other => other,
            }
        }
        ExprKind::Call { args, .. } => {
            if args.iter().any(|a| eval_rat_expr(source, a, params, visiting) == EvalRat::Overflow) {
                EvalRat::Overflow
            } else {
                EvalRat::NonRational
            }
        }
        _ => EvalRat::NonRational,
    }
}

fn eval_literal_rat(source: &str, expr: &Expr, unit: Option<&UnitExpr>) -> EvalRat {
    let raw = match unit { Some(u) => source.get(expr.span.start.offset..u.span.start.offset), None => Some(expr.span.slice(source)) };
    let Some(base) = raw.and_then(|s| Rat::from_decimal_str(s.trim().trim_start_matches('(').trim_end_matches(')').trim())) else {
        return EvalRat::Overflow;
    };
    match unit {
        None => EvalRat::Exact(base),
        Some(u) => match apply_unit_rat(base, u) {
            RatScale::Exact(r) => EvalRat::Exact(r),
            RatScale::Irrational => EvalRat::NonRational,
            RatScale::Overflow => EvalRat::Overflow,
        },
    }
}

/// Lowers `expr` into SI postfix instructions without `f64` truncation; fails on lossy literals or user fns.
pub(crate) fn lower_exact_expr<'a>(context: Context<'a>, scope: &Scope, expr: &Expr, params: &BTreeMap<&'a str, &'a Expr>) -> Option<Vec<Instruction>> {
    let (mut code, mut visiting) = (Vec::new(), Vec::new());
    push_exact(context, scope, expr, params, &mut visiting, &mut code)?;
    Some(code)
}

fn push_exact<'a>(context: Context<'a>, scope: &Scope, expr: &Expr, params: &BTreeMap<&'a str, &'a Expr>, visiting: &mut Vec<&'a str>, code: &mut Vec<Instruction>) -> Option<()> {
    match &expr.kind {
        ExprKind::Literal { value, unit, .. } => match eval_literal_rat(context.source, expr, unit.as_ref()) {
            EvalRat::Exact(r) => push_exact_rat(r, code),
            EvalRat::NonRational => {
                let scale = match unit { Some(u) => resolve_unit_scale(context.source, u).ok()?, None => UnitScale::DIMENSIONLESS };
                let si = scale.to_si(*value);
                si.is_finite().then(|| code.push(Instruction::Number(si)))
            }
            EvalRat::Overflow => None,
        },
        ExprKind::Symbol(name) => {
            if let Some((&key, &val_expr)) = params.get_key_value(name.as_str()) {
                if visiting.contains(&key) { return None; }
                visiting.push(key);
                let ok = push_exact(context, scope, val_expr, params, visiting, code);
                visiting.pop();
                ok
            } else if let Some(c) = (!scope.symbols.contains_key(name)).then(|| constants::lookup(name)).flatten() {
                code.push(Instruction::Number(c.value));
                Some(())
            } else {
                code.push(Instruction::Quantity(name.clone()));
                Some(())
            }
        }
        ExprKind::Neg(inner) => { push_exact(context, scope, inner, params, visiting, code)?; code.push(Instruction::Neg); Some(()) }
        ExprKind::Binary { op, lhs, rhs } => {
            push_exact(context, scope, lhs, params, visiting, code)?;
            push_exact(context, scope, rhs, params, visiting, code)?;
            code.push(match op {
                BinaryOp::Add => Instruction::Add, BinaryOp::Sub => Instruction::Sub,
                BinaryOp::Mul => Instruction::Mul, BinaryOp::Div => Instruction::Div,
                BinaryOp::Mod => Instruction::Mod,
            });
            Some(())
        }
        ExprKind::Pow { base, exponent } => {
            push_exact(context, scope, base, params, visiting, code)?;
            if let Some(n) = static_rational_exp(exponent).and_then(|r| r.as_int()) {
                code.push(Instruction::Pow(n));
            } else {
                push_exact(context, scope, exponent, params, visiting, code)?;
                code.push(Instruction::Call("pow".to_owned()));
            }
            Some(())
        }
        ExprKind::Call { function, args } => {
            if context.functions.contains_key(function.name.as_str()) { return None; }
            for arg in args { push_exact(context, scope, arg, params, visiting, code)?; }
            code.push(Instruction::Call(function.name.clone()));
            Some(())
        }
        _ => None,
    }
}

fn push_exact_rat(rat: Rat, code: &mut Vec<Instruction>) -> Option<()> {
    let (num, den) = (rat.num(), rat.den());
    if num.unsigned_abs() <= MAX_EXACT_F64_INT && (den as u128) <= MAX_EXACT_F64_INT {
        code.push(Instruction::Number(num as f64));
        if den != 1 {
            code.push(Instruction::Number(den as f64));
            code.push(Instruction::Div);
        }
        return Some(());
    }
    let f = rat.to_f64();
    (f.is_finite() && Rat::from_decimal_str(&format!("{f}")) == Some(rat)).then(|| code.push(Instruction::Number(f)))
}

/// Lowers all network `eq:` assumptions losslessly for exact `DetailedBalance` obligations.
pub(crate) fn lower_exact_assumptions<'a>(
    context: Context<'a>,
    scope: &Scope,
    net: &NetworkDecl,
    params: &BTreeMap<&'a str, &'a Expr>,
) -> Option<(Vec<String>, Vec<Relation>)> {
    let (mut texts, mut rels) = (Vec::with_capacity(net.equations.len()), Vec::with_capacity(net.equations.len()));
    for eq in &net.equations {
        let lhs = lower_exact_expr(context, scope, &eq.lhs, params)?;
        let rhs = lower_exact_expr(context, scope, &eq.rhs, params)?;
        texts.push(eq.span.slice(context.source).to_owned());
        rels.push(Relation { lhs, op: CmpOp::Eq, rhs });
    }
    Some((texts, rels))
}

/// Lowers one Wegscheider cycle product `LHS(c) == RHS(c)` into an exact `OracleObligation`.
pub(crate) fn lower_cycle_obligation<'a>(
    context: Context<'a>,
    scope: &Scope,
    net: &NetworkDecl,
    params: &BTreeMap<&'a str, &'a Expr>,
    rates: &[Option<(&RateInfo<'_>, &RateInfo<'_>)>],
    cycle: &[i64],
    req_span: Span,
) -> Option<OracleObligation> {
    let (equations, assumptions) = lower_exact_assumptions(context, scope, net, params)?;
    let (mut lhs_code, mut rhs_code) = (Vec::new(), Vec::new());
    let (mut lhs_parts, mut rhs_parts, mut unknowns) = (Vec::new(), Vec::new(), Vec::new());
    for (idx, &c) in cycle.iter().enumerate() {
        if c == 0 { continue; }
        let (kf, kr) = (*rates.get(idx)?)?;
        let ((l_rate, r_rate), exp) = (if c > 0 { (kf, kr) } else { (kr, kf) }, c.unsigned_abs());
        push_product_power(&mut lhs_code, &lower_exact_expr(context, scope, l_rate.expr, params)?, exp);
        push_product_power(&mut rhs_code, &lower_exact_expr(context, scope, r_rate.expr, params)?, exp);
        lhs_parts.push(fmt_factor(l_rate.expr.span.slice(context.source), exp));
        rhs_parts.push(fmt_factor(r_rate.expr.span.slice(context.source), exp));
        for expr in [l_rate.expr, r_rate.expr] {
            let mut syms = Vec::new();
            collect_symbols(expr, &mut syms);
            for (name, _) in syms {
                if !scope.symbols.contains_key(name) && constants::lookup(name).is_some() { continue; }
                if !unknowns.iter().any(|u| u == name) { unknowns.push(name.to_owned()); }
            }
        }
    }
    let regime = format!("{} == {}", lhs_parts.join(" * "), rhs_parts.join(" * "));
    if unknowns.is_empty() { unknowns.push(regime.clone()); }
    let goal = Relation { lhs: lhs_code, op: CmpOp::Eq, rhs: rhs_code };
    Some(make_obligation(net, equations, assumptions, regime, unknowns, goal, req_span))
}

fn push_product_power(code: &mut Vec<Instruction>, base: &[Instruction], mut exp: u64) {
    let (had_prior, mut first_chunk) = (!code.is_empty(), true);
    while exp > 0 {
        let chunk = exp.min(127) as i8;
        code.extend_from_slice(base);
        if chunk > 1 { code.push(Instruction::Pow(chunk)); }
        if !first_chunk || had_prior { code.push(Instruction::Mul); }
        first_chunk = false;
        exp -= chunk as u64;
    }
}

fn fmt_factor(src: &str, exp: u64) -> String {
    if exp == 1 { format!("({src})") } else { format!("({src})^{exp}") }
}

pub(crate) fn make_obligation(
    net: &NetworkDecl, equations: Vec<String>, assumptions: Vec<Relation>,
    regime: String, unknowns: Vec<String>, goal: Relation, req_span: Span,
) -> OracleObligation {
    OracleObligation {
        system: net.name.name.clone(), field: "chemistry".to_owned(), regime, unknowns,
        bindings: BTreeMap::new(), equations, goal, assumptions,
        kind: ConstraintKind::DetailedBalance, span: net.name.span, regime_span: req_span,
        function: None, derive_step: None, body_definitions: Vec::new(), diff_vars: BTreeMap::new(),
    }
}

pub(crate) fn unknown_obligation(net: &NetworkDecl, req_span: Span, reason: &str) -> OracleObligation {
    OracleObligation {
        system: net.name.name.clone(), field: "chemistry".to_owned(),
        regime: format!("{reason} in network `{}`", net.name.name),
        unknowns: vec![net.name.name.clone()], bindings: BTreeMap::new(), equations: Vec::new(),
        goal: Relation { lhs: vec![Instruction::Number(0.0)], op: CmpOp::Eq, rhs: vec![Instruction::Number(1.0)] },
        assumptions: Vec::new(), kind: ConstraintKind::StoichiometryUnknown,
        span: net.name.span, regime_span: req_span, function: None, derive_step: None,
        body_definitions: Vec::new(), diff_vars: BTreeMap::new(),
    }
}

pub(crate) fn reduce_scalar(context: Context, scope: &Scope, expr: &Expr) -> Result<Expr, Halt> {
    let geometry = Geometry::of_exprs(&[expr], None, scope, context.functions);
    Reducer::new(context, scope).reduce(expr, geometry)?.items.into_iter().next().ok_or(Halt::Irreducible)
}

pub(crate) fn collect_unique_symbols(expr: &Expr, scope: &Scope, fallback: &str) -> Vec<String> {
    let mut syms = Vec::new();
    collect_symbols(expr, &mut syms);
    let mut out = Vec::new();
    for (name, _) in syms {
        if !scope.symbols.contains_key(name) && constants::lookup(name).is_some() { continue; }
        if !out.iter().any(|u| u == name) { out.push(name.to_owned()); }
    }
    if out.is_empty() { out.push(fallback.to_owned()); }
    out
}
