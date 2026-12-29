//! Exact Wegscheider detailed-balance checker: rate typing, positivity, SI homogeneity, and exact cycle products.
//! Inputs: `Context`, `&NetworkDecl`, `&Scope`, cycle basis, lowered equations; outputs: pushed `Diagnostic`s and `OracleObligation`s.

use crate::ast::{CmpOp, Expr, NetworkDecl, NetworkReqKind, ReactionDecl};
use crate::chem_rate_lower::{
    collect_unique_symbols, eval_rat_expr, lower_cycle_obligation, lower_exact_assumptions,
    lower_exact_expr, make_obligation, reduce_scalar, unknown_obligation, EvalRat,
};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Evaluation, Halt};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::rational::Rat;
use crate::regime::{OracleObligation, SystemEquations};
use crate::relation::{Instruction, Relation};
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::units::Dimension;
use std::collections::BTreeMap;

/// Typed and optionally exact-rational evaluated rate expression for one reaction direction.
pub(crate) struct RateInfo<'a> {
    pub expr: &'a Expr,
    pub span: Span,
    pub dim: Option<Dimension>,
    pub eval: EvalRat,
    pub ok: bool,
}

enum CycleEval {
    Exact(Rat, Rat),
    Overflow,
    Symbolic,
}

/// Type-checks all reaction rate expressions and enforces `require: detailed_balance;` if present.
#[allow(clippy::too_many_arguments)]
pub fn check_network_rates(
    context: Context,
    net: &NetworkDecl,
    scope: &Scope,
    unique_rxns: &[&ReactionDecl],
    internal_rxns: &[&ReactionDecl],
    cycle_basis: Option<&[Vec<i64>]>,
    _lowered_eqs: Option<&SystemEquations>,
    diagnostics: &mut Vec<Diagnostic>,
    obligations: &mut Vec<OracleObligation>,
) {
    let param_exprs: BTreeMap<&str, &Expr> = net
        .params
        .iter()
        .filter_map(|p| Some((p.name.name.as_str(), p.value.as_ref()?)))
        .collect();

    let mut typed_rates: BTreeMap<&str, (Option<RateInfo<'_>>, Option<RateInfo<'_>>)> = BTreeMap::new();
    for rxn in unique_rxns {
        let Some(rates) = &rxn.rates else { continue };
        let kf = rates.kf.as_ref().map(|(e, s)| type_and_eval(context, scope, &param_exprs, e, *s, diagnostics));
        let kr = rates.kr.as_ref().map(|(e, s)| type_and_eval(context, scope, &param_exprs, e, *s, diagnostics));
        typed_rates.insert(rxn.name.name.as_str(), (kf, kr));
    }

    let Some(req_span) = net
        .requires
        .iter()
        .find(|r| r.kind == NetworkReqKind::DetailedBalance)
        .map(|r| r.span)
    else {
        return;
    };

    let mut internal_rates = Vec::with_capacity(internal_rxns.len());
    for rxn in internal_rxns {
        if !rxn.reversible {
            let reason = format!("internal reaction `{}` must be reversible (`<->`) for detailed balance", rxn.name.name);
            diagnostics.push(db_diag(net, Vec::new(), reason, 1.0, rxn.span, Some(req_span)));
            internal_rates.push(None);
            continue;
        }
        let (kf, kr) = match typed_rates.get(rxn.name.name.as_str()) {
            Some((Some(kf), Some(kr))) => (kf, kr),
            _ => {
                let reason = format!("internal reaction `{}` must specify both `kf` and `kr` for detailed balance", rxn.name.name);
                diagnostics.push(db_diag(net, Vec::new(), reason, 1.0, rxn.span, Some(req_span)));
                internal_rates.push(None);
                continue;
            }
        };
        let kf_pos = check_positivity(context, net, scope, &param_exprs, kf, req_span, diagnostics, obligations);
        let kr_pos = check_positivity(context, net, scope, &param_exprs, kr, req_span, diagnostics, obligations);
        internal_rates.push((kf.ok && kr.ok && kf_pos && kr_pos).then_some((kf, kr)));
    }

    let Some(basis) = cycle_basis else {
        obligations.push(unknown_obligation(net, req_span, "exact rational nullspace overflow"));
        return;
    };

    for cycle in basis {
        check_cycle(context, scope, net, &param_exprs, internal_rxns, &internal_rates, cycle, req_span, diagnostics, obligations);
    }
}

fn type_and_eval<'a>(
    context: Context,
    scope: &Scope,
    param_exprs: &BTreeMap<&str, &Expr>,
    expr: &'a Expr,
    span: Span,
    diagnostics: &mut Vec<Diagnostic>,
) -> RateInfo<'a> {
    let before = diagnostics.len();
    let geometry = Geometry::of_exprs(&[expr], None, scope, context.functions);
    let mut infer = Inference::new(context, scope, geometry, diagnostics);
    let ty = infer.infer(expr);
    let dim = infer.scalar("rate constant", &ty, expr.span).flatten();
    let ok = diagnostics.len() == before;
    let eval = if ok {
        let mut visiting = Vec::new();
        eval_rat_expr(context.source, expr, param_exprs, &mut visiting)
    } else {
        EvalRat::NonRational
    };
    RateInfo { expr, span, dim, eval, ok }
}

#[allow(clippy::too_many_arguments)]
fn check_positivity<'a>(
    context: Context<'a>,
    net: &NetworkDecl,
    scope: &Scope,
    param_exprs: &BTreeMap<&'a str, &'a Expr>,
    rate: &RateInfo<'_>,
    req_span: Span,
    diagnostics: &mut Vec<Diagnostic>,
    obligations: &mut Vec<OracleObligation>,
) -> bool {
    if !rate.ok {
        return false;
    }
    let src = rate.expr.span.slice(context.source);
    match rate.eval {
        EvalRat::Exact(val) => {
            if val.is_positive() {
                return true;
            }
            let reason = format!("rate constant `{src}` must be strictly positive (got {val})");
            diagnostics.push(db_diag(net, Vec::new(), reason, 1.0, rate.span, Some(req_span)));
            return false;
        }
        EvalRat::Overflow => {
            obligations.push(unknown_obligation(net, rate.span, "exact rational overflow in rate positivity"));
            return true;
        }
        EvalRat::NonRational => {}
    }

    let reduced = reduce_scalar(context, scope, rate.expr);
    let mut eval = Evaluation { source: context.source, scope, unknowns: Vec::new() };
    let eval_result = match &reduced {
        Ok(expr) => eval.eval(expr),
        Err(halt) => Err(halt.clone()),
    };
    match eval_result {
        Err(Halt::Blocked) => false,
        Err(Halt::Invalid(errs)) => {
            diagnostics.extend(errs);
            false
        }
        Ok(_) | Err(Halt::Irreducible) => {
            let lowered = lower_exact_assumptions(context, scope, net, param_exprs)
                .and_then(|(eqs, assms)| Some((eqs, assms, lower_exact_expr(context, scope, rate.expr, param_exprs)?)));
            if let Some((eqs, assms, code)) = lowered {
                let text = format!("{src} > 0");
                let unknowns = if eval.unknowns.is_empty() { collect_unique_symbols(rate.expr, scope, &text) } else { eval.unknowns };
                let goal = Relation { lhs: code, op: CmpOp::Gt, rhs: vec![Instruction::Number(0.0)] };
                obligations.push(make_obligation(net, eqs, assms, text, unknowns, goal, req_span));
            } else {
                obligations.push(unknown_obligation(net, rate.span, "rate positivity could not be lowered losslessly"));
            }
            true
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_cycle<'a>(
    context: Context<'a>,
    scope: &Scope,
    net: &NetworkDecl,
    param_exprs: &BTreeMap<&'a str, &'a Expr>,
    internal_rxns: &[&ReactionDecl],
    rates: &[Option<(&RateInfo<'_>, &RateInfo<'_>)>],
    cycle: &[i64],
    req_span: Span,
    diagnostics: &mut Vec<Diagnostic>,
    obligations: &mut Vec<OracleObligation>,
) {
    let (mut first_span, mut lhs_dim, mut rhs_dim, mut all_dims) = (None, [Rat::ZERO; 7], [Rat::ZERO; 7], true);
    for (idx, &c) in cycle.iter().enumerate() {
        if c == 0 {
            continue;
        }
        if first_span.is_none() {
            first_span = internal_rxns.get(idx).map(|r| r.span);
        }
        let Some((kf, kr)) = rates.get(idx).and_then(|r| *r) else { return };
        let (Some(df), Some(dr)) = (kf.dim, kr.dim) else {
            all_dims = false;
            continue;
        };
        let (l, r, exp) = if c > 0 { (df, dr, Rat::from_int(i128::from(c))) } else { (dr, df, Rat::from_int(i128::from(c.saturating_neg()))) };
        let (le, re) = (l.rational_exponents(), r.rational_exponents());
        for i in 0..7 {
            let lr = Rat::new(i128::from(le[i].num()), i128::from(le[i].den())).unwrap_or(Rat::ZERO);
            let rr = Rat::new(i128::from(re[i].num()), i128::from(re[i].den())).unwrap_or(Rat::ZERO);
            if let Some(v) = lr.checked_mul(exp).and_then(|p| lhs_dim[i].checked_add(p)) { lhs_dim[i] = v; }
            if let Some(v) = rr.checked_mul(exp).and_then(|p| rhs_dim[i].checked_add(p)) { rhs_dim[i] = v; }
        }
    }
    if all_dims && lhs_dim != rhs_dim {
        let to_dim = |a: [Rat; 7]| Dimension::from_rational(a.map(|v| {
            crate::dim_exp::DimExp::new(
                v.num().clamp(i128::from(i8::MIN), i128::from(i8::MAX)) as i32,
                v.den().clamp(1, i128::from(u8::MAX)) as i32,
            ).unwrap_or(crate::dim_exp::DimExp::ZERO)
        }));
        let (ld, rd) = (to_dim(lhs_dim), to_dim(rhs_dim));
        let error = ArcheError::UnitMismatch { operation: "detailed_balance".to_owned(), expected: ld, found: rd, distance: ld.l1_distance(rd).max(1) };
        let diag = Diagnostic::new(error, req_span);
        diagnostics.push(first_span.map_or(diag.clone(), |rel| diag.with_related(rel)));
        return;
    }
    match eval_cycle_exact(rates, cycle) {
        CycleEval::Exact(lhs_rat, rhs_rat) => {
            if lhs_rat != rhs_rat {
                let raw = (lhs_rat.to_f64() / rhs_rat.to_f64()).abs().ln().abs();
                let margin = if raw.is_finite() { raw } else { 1.0 };
                let reason = format!("Wegscheider cycle product mismatch: forward product {lhs_rat} != reverse product {rhs_rat}");
                diagnostics.push(db_diag(net, cycle.to_vec(), reason, margin, req_span, first_span));
            }
        }
        CycleEval::Overflow => {
            obligations.push(unknown_obligation(net, req_span, "exact rational overflow in Wegscheider cycle product"));
        }
        CycleEval::Symbolic => {
            if let Some(ob) = lower_cycle_obligation(context, scope, net, param_exprs, rates, cycle, req_span) {
                obligations.push(ob);
            } else {
                obligations.push(unknown_obligation(net, req_span, "Wegscheider cycle could not be lowered losslessly"));
            }
        }
    }
}

fn eval_cycle_exact(rates: &[Option<(&RateInfo<'_>, &RateInfo<'_>)>], cycle: &[i64]) -> CycleEval {
    let (mut lhs, mut rhs, mut has_symbolic) = (Rat::ONE, Rat::ONE, false);
    for (idx, &c) in cycle.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let Some((kf, kr)) = rates.get(idx).and_then(|r| *r) else { return CycleEval::Symbolic };
        match (kf.eval, kr.eval) {
            (EvalRat::Overflow, _) | (_, EvalRat::Overflow) => return CycleEval::Overflow,
            (EvalRat::NonRational, _) | (_, EvalRat::NonRational) => {
                has_symbolic = true;
            }
            (EvalRat::Exact(qf), EvalRat::Exact(qr)) if !has_symbolic => {
                let Some((l_mul, r_mul)) = (if c > 0 {
                    qf.checked_pow(c).zip(qr.checked_pow(c))
                } else {
                    c.checked_neg().and_then(|e| qr.checked_pow(e).zip(qf.checked_pow(e)))
                }) else {
                    return CycleEval::Overflow;
                };
                let (Some(nl), Some(nr)) = (lhs.checked_mul(l_mul), rhs.checked_mul(r_mul)) else {
                    return CycleEval::Overflow;
                };
                lhs = nl;
                rhs = nr;
            }
            _ => {}
        }
    }
    if has_symbolic { CycleEval::Symbolic } else { CycleEval::Exact(lhs, rhs) }
}

fn db_diag(net: &NetworkDecl, cycle: Vec<i64>, reason: String, margin: f64, span: Span, rel: Option<Span>) -> Diagnostic {
    let err = ArcheError::DetailedBalanceViolated { network: net.name.name.clone(), cycle, reason, margin };
    let diag = Diagnostic::new(err, span);
    rel.map_or(diag.clone(), |r| diag.with_related(r))
}
