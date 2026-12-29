//! Static checking, concrete counterexample probing, and `OracleObligation` lowering for `ensures:` clauses.
//! Inputs: `Context`, `&FnDecl`, `&[Constraint]` (ensures + preconditions), domain hints; outputs: diagnostics and `OracleObligation`s.

use crate::ast::{CmpOp, Constraint, ConstraintKind, Expr, ExprKind, FnDecl};
use crate::ast_norm::{norm_expr, spec_err};
use crate::checker::CheckOutcome;
use crate::diagnostic::Diagnostic;
use crate::equiv::{check_equiv, is_expr_defined, EquivVerdict, SignContext};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::lowering::reduce_constraint;
use crate::prop_test::test_fn_ensures;
use crate::regime::{violation_error, OracleObligation, ValidityEnvelope, Verdict};
use crate::relation::{Instruction, Relation};
use crate::scope::{collect_symbols, Scope, Symbol};
use crate::signature::Context;
use crate::span::Span;
use crate::symbolic::Reducer;
use crate::type_table::TypeTable;
use std::collections::BTreeMap;

/// Typechecks and verifies `ensures:` postconditions on `decl` via symbolic reduction, sound
/// concrete counterexample probing, and `OracleObligation` lowering for SymPy discharge.
#[allow(clippy::too_many_arguments)]
pub fn check_fn_ensures(
    context: Context,
    decl: &FnDecl,
    ensures: &[Constraint],
    preconditions: &[Constraint],
    spec_name: Option<&str>,
    domain_hints: &BTreeMap<String, Vec<f64>>,
    emit_obligations: bool,
    expr_types: &mut TypeTable,
    outcome: &mut CheckOutcome,
) {
    if ensures.is_empty() {
        return;
    }
    let Some(sig) = context.functions.get(decl.name.name.as_str()) else { return };
    let mut scope = Scope { complete: true, ..Scope::default() };
    for (p, ty) in decl.params.iter().zip(&sig.params) {
        scope.symbols.insert(p.name.name.clone(), Symbol::variable(ty.clone(), p.name.span));
    }
    scope.symbols.insert("result".to_owned(), Symbol::variable(sig.returns.clone(), decl.returns.span));

    // Typecheck every `ensures:` constraint with `result` in scope.
    let mut ok = vec![true; ensures.len()];
    for (i, c) in ensures.iter().enumerate() {
        let before = outcome.diagnostics.len();
        let geometry = Geometry::of_exprs(&[&c.lhs, &c.rhs], None, &scope, context.functions);
        Inference::new(context, &scope, geometry, &mut outcome.diagnostics)
            .with_types(expr_types)
            .comparison(c.op, &c.lhs, &c.rhs);
        if outcome.diagnostics.len() > before {
            ok[i] = false;
        }
    }

    let body_expr = reduce_fn_body(context, decl, &scope, expr_types, true);
    let body_rel = reduce_fn_body(context, decl, &scope, expr_types, false);
    let body_span = decl.body.tail.as_ref().map_or(decl.body.span, |t| t.span);

    let (mut assump_texts, mut assump_rels) = (Vec::new(), Vec::new());
    let mut body_defined = false;
    if let Some(ref be) = body_rel {
        if let Ok(rel) = Relation::define(context.source, "result", be) {
            assump_texts.push(format!("result = {}", be.span.slice(context.source)));
            assump_rels.push(rel);
            body_defined = true;
        }
    }
    for pre in preconditions {
        if let Some(rel) = lower_constraint_rel(context, &scope, pre) {
            assump_texts.push(pre.span.slice(context.source).to_owned());
            assump_rels.push(rel);
        }
    }
    let field_label = decl.field.as_ref().map_or_else(|| "fn".to_owned(), |f| f.name.clone());
    let locals = decl.params.iter().map(|p| p.name.name.clone()).chain(std::iter::once("result".to_owned()));
    let signs = SignContext::from_constraints(context.source, preconditions).with_locals(locals);

    for i in 0..ensures.len() {
        if !ok[i] { continue; }
        let c = &ensures[i];
        if let Some(ref be) = body_expr {
            let mut red = Reducer::new(context, &scope).preserve_constants();
            let (rl, rr) = reduce_constraint(&mut red, c).unwrap_or_else(|_| (c.lhs.clone(), c.rhs.clone()));
            let (lhs_sub, rhs_sub) = (subst_result(&rl, be), subst_result(&rr, be));
            let sub_c = Constraint { lhs: lhs_sub.clone(), op: c.op, rhs: rhs_sub.clone(), kind: c.kind, span: c.span };
            let env = ValidityEnvelope { constraints: vec![sub_c] };
            let verdict = env.evaluate(context, &scope).next().map(|(_, v)| v);
            match verdict {
                Some(Verdict::Satisfied | Verdict::Blocked) => continue,
                Some(Verdict::Violated { reason, lhs_si, rhs_si, margin }) => {
                    report_ensures_violation(context.source, spec_name, &decl.name.name, c, reason, lhs_si, rhs_si, margin, body_span, outcome);
                    continue;
                }
                Some(Verdict::Undefined(errs)) => {
                    let reason = errs.iter().map(|d| d.error.to_string()).collect::<Vec<_>>().join("; ");
                    report_ensures_violation(context.source, spec_name, &decl.name.name, c, reason, 0.0, 0.0, 1.0, body_span, outcome);
                    continue;
                }
                Some(Verdict::IllFormed(errs)) => {
                    outcome.diagnostics.extend(errs.into_iter().map(|e| Diagnostic::new(e.error, body_span).with_related(c.span)));
                    continue;
                }
                _ => {}
            }
            let defined_ok = is_expr_defined(context.source, be, &[], &signs)
                && is_expr_defined(context.source, &lhs_sub, &[], &signs)
                && is_expr_defined(context.source, &rhs_sub, &[], &signs);
            let syntactically_identical = defined_ok
                && c.op == CmpOp::Eq
                && norm_expr(context.source, &lhs_sub) == norm_expr(context.source, &rhs_sub);
            let equiv_proved = defined_ok
                && (syntactically_identical
                    || check_equiv(context.source, &lhs_sub, c.op, &rhs_sub, &[], &signs)
                        == EquivVerdict::Proved);
            if syntactically_identical || (decl.derive.is_some() && equiv_proved) {
                continue;
            }
            if !equiv_proved {
                if let Some(ce) = test_fn_ensures(context, decl, c, preconditions, spec_name, domain_hints, body_span) {
                    let margin = ce.residual.unwrap_or(1.0);
                    let reason = ce.reason.clone();
                    outcome.counterexamples.push(ce);
                    report_ensures_violation(context.source, spec_name, &decl.name.name, c, reason, 0.0, 0.0, margin, body_span, outcome);
                    continue;
                }
            }
        } else if let Some(ce) = test_fn_ensures(context, decl, c, preconditions, spec_name, domain_hints, body_span) {
            let margin = ce.residual.unwrap_or(1.0);
            let reason = ce.reason.clone();
            outcome.counterexamples.push(ce);
            report_ensures_violation(context.source, spec_name, &decl.name.name, c, reason, 0.0, 0.0, margin, body_span, outcome);
            continue;
        }
        if emit_obligations {
            let regime_span = if spec_name.is_some() { body_span } else { c.span };
            let (mut unknowns, mut syms) = (Vec::new(), Vec::new());
            collect_symbols(&c.lhs, &mut syms);
            collect_symbols(&c.rhs, &mut syms);
            for (name, _) in syms {
                if !unknowns.iter().any(|u| u == name) { unknowns.push(name.to_owned()); }
            }
            let lowered_goal = body_defined.then(|| lower_constraint_rel(context, &scope, c)).flatten();
            let (goal, equations, assumptions) = match lowered_goal {
                Some(goal) => (goal, assump_texts.clone(), assump_rels.clone()),
                None => {
                    let mut eqs = vec!["<function body or postcondition could not be symbolically reduced>".to_owned()];
                    eqs.extend(assump_texts.iter().cloned());
                    (unreduced_goal("unreduced_ensures"), eqs, assump_rels.clone())
                }
            };
            outcome.obligations.push(OracleObligation {
                system: decl.name.name.clone(),
                field: field_label.clone(),
                regime: c.span.slice(context.source).to_owned(),
                unknowns,
                bindings: BTreeMap::new(),
                equations,
                goal,
                assumptions,
                kind: ConstraintKind::Ensures,
                span: body_span,
                regime_span,
                function: Some(decl.name.name.clone()),
                derive_step: None,
                body_definitions: if body_defined { vec!["result".to_owned()] } else { Vec::new() },
                diff_vars: BTreeMap::new(),
            });
        }
    }
}

/// Constructs an opaque `Relation` that SymPy always marks `undecided` so unreduced clauses never silently verify.
pub(crate) fn unreduced_goal(tag: &str) -> Relation {
    Relation {
        lhs: vec![Instruction::Quantity("result".to_owned()), Instruction::Call(tag.to_owned())],
        op: CmpOp::Eq,
        rhs: vec![Instruction::Number(0.0)],
    }
}

#[allow(clippy::too_many_arguments)]
fn report_ensures_violation(
    source: &str,
    spec_name: Option<&str>,
    fn_name: &str,
    c: &Constraint,
    reason: String,
    lhs_si: f64,
    rhs_si: f64,
    margin: f64,
    body_span: Span,
    outcome: &mut CheckOutcome,
) {
    let diag = if let Some(spec) = spec_name {
        let msg = format!("postcondition `{}` violated: {reason}", c.span.slice(source).trim());
        spec_err(spec, fn_name, msg, body_span).with_related(c.span)
    } else {
        Diagnostic::new(violation_error(source, c, reason, lhs_si, rhs_si, margin), body_span)
            .with_related(c.span)
    };
    outcome.diagnostics.push(diag);
}

fn reduce_fn_body<'a>(
    context: Context<'a>,
    decl: &'a FnDecl,
    scope: &'a Scope,
    expr_types: &'a TypeTable,
    keep_consts: bool,
) -> Option<Expr> {
    let mut reducer = Reducer::new(context, scope).with_types(expr_types);
    if keep_consts { reducer = reducer.preserve_constants(); }
    let geom = Geometry::of_function(decl, context.functions);
    let tensor = reducer.reduce_block(&decl.body, geom).ok()?;
    (tensor.items.len() == 1).then(|| tensor.items.into_iter().next()).flatten()
}

fn subst_result(expr: &Expr, rep: &Expr) -> Expr {
    let span = expr.span;
    let kind = match &expr.kind {
        ExprKind::Symbol(s) if s == "result" => return rep.clone(),
        ExprKind::Neg(e) => ExprKind::Neg(Box::new(subst_result(e, rep))),
        ExprKind::Not(e) => ExprKind::Not(Box::new(subst_result(e, rep))),
        ExprKind::Binary { op, lhs, rhs } => ExprKind::Binary { op: *op, lhs: Box::new(subst_result(lhs, rep)), rhs: Box::new(subst_result(rhs, rep)) },
        ExprKind::Pow { base, exponent } => ExprKind::Pow { base: Box::new(subst_result(base, rep)), exponent: Box::new(subst_result(exponent, rep)) },
        ExprKind::Call { function, args } => ExprKind::Call { function: function.clone(), args: args.iter().map(|a| subst_result(a, rep)).collect() },
        ExprKind::Compare { op, lhs, rhs } => ExprKind::Compare { op: *op, lhs: Box::new(subst_result(lhs, rep)), rhs: Box::new(subst_result(rhs, rep)) },
        ExprKind::Logic { op, lhs, rhs } => ExprKind::Logic { op: *op, lhs: Box::new(subst_result(lhs, rep)), rhs: Box::new(subst_result(rhs, rep)) },
        other => other.clone(),
    };
    Expr { kind, span }
}

pub(crate) fn lower_constraint_rel(context: Context, scope: &Scope, c: &Constraint) -> Option<Relation> {
    let mut reducer = Reducer::new(context, scope);
    let (lhs, rhs) = reduce_constraint(&mut reducer, c).ok()?;
    Relation::lower(context.source, &lhs, c.op, &rhs).ok()
}
