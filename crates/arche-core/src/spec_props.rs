//! Typechecking, probing, and `OracleObligation` lowering for `spec` `property:` and `forall` declarations.
//! Inputs: `Context`, `&SpecDecl`, `&SpecProperty`, `&Program` (candidate); outputs: `Option<SpecPropertyIR>`, diagnostics, obligations.

use crate::ast::{
    CmpOp, Constraint, ConstraintKind, Expr, ExprKind, Program, SpecDecl, SpecDomainIR,
    SpecProperty, SpecPropertyIR,
};
use crate::ast_norm::spec_err;
use crate::checker::CheckOutcome;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::Evaluation;
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::lowering::reduce_constraint;
use crate::regime::{OracleObligation, ValidityEnvelope, Verdict};
use crate::relation::{Instruction, Relation};
use crate::scope::{Scope, Symbol};
use crate::signature::Context;
use crate::span::Span;
use crate::spec_ensures::unreduced_goal;
use crate::prop_test::{called_cand_fn_span, test_property_assertion};
use crate::symbolic::Reducer;
use crate::type_table::TypeTable;
use crate::types::Typing;
use crate::units::Dimension;
use std::collections::BTreeMap;

/// Typechecks one `SpecProperty`, probes any assertion, and lowers quantified assertions to `OracleObligation`s.
pub(crate) fn check_one_property(
    context: Context,
    spec: &SpecDecl,
    prop: &SpecProperty,
    cand_prog: &Program,
    fallback_span: Span,
    expr_types: &mut TypeTable,
    outcome: &mut CheckOutcome,
) -> Option<SpecPropertyIR> {
    let mut scope = Scope { complete: true, ..Scope::default() };
    let mut domains = Vec::new();
    for b in &prop.bindings {
        let geom = Geometry::of_exprs(&[&b.lower, &b.upper], None, &scope, context.functions);
        let ty = Inference::new(context, &scope, geom, &mut outcome.diagnostics)
            .with_types(expr_types)
            .matching("..", &b.lower, &b.upper);
        let vt = ty.settled();
        let dim = match &ty {
            Typing::Tensor(_, Some(d)) => *d,
            _ => Dimension::DIMENSIONLESS,
        };
        let mut ev = Evaluation { source: context.source, scope: &scope, unknowns: Vec::new() };
        let lo = ev.eval(&b.lower).ok().flatten().map(|n| n.value);
        let hi = ev.eval(&b.upper).ok().flatten().map(|n| n.value);
        if let (Some(l), Some(h)) = (lo, hi) {
            if l > h {
                let err = ArcheError::InvalidExpression {
                    expression: b.span.slice(context.source).to_owned(),
                    reason: format!("lower bound ({l}) exceeds upper bound ({h}) in `forall` domain"),
                };
                outcome.diagnostics.push(Diagnostic::new(err, b.span));
            }
            domains.push(SpecDomainIR {
                name: b.name.name.clone(),
                lower_si: l,
                upper_si: h,
                dimension: dim,
                lower_text: b.lower.span.slice(context.source).trim().to_owned(),
                upper_text: b.upper.span.slice(context.source).trim().to_owned(),
                span: b.span,
            });
        }
        scope.symbols.insert(b.name.name.clone(), Symbol::variable(vt, b.name.span));
    }
    if let Some(expr) = &prop.assertion {
        let before = outcome.diagnostics.len();
        let geom = Geometry::of_exprs(&[expr], None, &scope, context.functions);
        let found = Inference::new(context, &scope, geom, &mut outcome.diagnostics)
            .with_types(expr_types)
            .infer(expr);
        if found.unify(&Typing::Bool).is_none() {
            let err = Typing::Bool.conflict("property", &found);
            outcome.diagnostics.push(Diagnostic::new(err, expr.span));
        } else if outcome.diagnostics.len() == before {
            let target_span = called_cand_fn_span(expr, cand_prog).unwrap_or(fallback_span);
            if let Some(ce) = test_property_assertion(context, spec, &domains, expr, target_span) {
                let msg = ce.reason.clone();
                outcome.counterexamples.push(ce);
                outcome.diagnostics.push(spec_err(&spec.name.name, "property", msg, target_span).with_related(expr.span));
            } else if !domains.is_empty() {
                lower_property_obligation(
                    context, spec, &scope, &domains, expr, cand_prog, fallback_span, expr_types, outcome,
                );
            }
        }
    }
    Some(SpecPropertyIR {
        spec: spec.name.name.clone(),
        domains,
        assertion: prop.assertion.as_ref().map(|e| e.span.slice(context.source).trim().to_owned()),
        span: prop.span,
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_property_obligation(
    context: Context,
    spec: &SpecDecl,
    scope: &Scope,
    domains: &[SpecDomainIR],
    assertion: &Expr,
    cand_prog: &Program,
    fallback_span: Span,
    expr_types: &TypeTable,
    outcome: &mut CheckOutcome,
) {
    let target_span = called_cand_fn_span(assertion, cand_prog).unwrap_or(fallback_span);
    let mut equations = Vec::new();
    let mut assumptions = Vec::new();
    let mut unknowns = Vec::new();
    for d in domains {
        unknowns.push(d.name.clone());
        equations.push(format!("{} >= {}", d.name, d.lower_text));
        equations.push(format!("{} <= {}", d.name, d.upper_text));
        assumptions.push(Relation {
            lhs: vec![Instruction::Quantity(d.name.clone())],
            op: CmpOp::Ge,
            rhs: vec![Instruction::Number(d.lower_si)],
        });
        assumptions.push(Relation {
            lhs: vec![Instruction::Quantity(d.name.clone())],
            op: CmpOp::Le,
            rhs: vec![Instruction::Number(d.upper_si)],
        });
    }
    let goal = if let ExprKind::Compare { op, lhs, rhs } = &assertion.kind {
        let c = Constraint {
            lhs: lhs.as_ref().clone(),
            op: *op,
            rhs: rhs.as_ref().clone(),
            kind: ConstraintKind::Invariant,
            span: assertion.span,
        };
        let mut red = Reducer::new(context, scope).with_types(expr_types);
        if let Ok((rl, rr)) = reduce_constraint(&mut red, &c) {
            let sub = Constraint { lhs: rl.clone(), op: *op, rhs: rr.clone(), kind: c.kind, span: c.span };
            let env = ValidityEnvelope { constraints: vec![sub] };
            let verdict = env.evaluate(context, scope).next().map(|(_, v)| v);
            match verdict {
                Some(Verdict::Satisfied | Verdict::Blocked) => return,
                Some(Verdict::Violated { reason, .. }) => {
                    let msg = format!("property `{}` violated: {reason}", assertion.span.slice(context.source).trim());
                    outcome.diagnostics.push(spec_err(&spec.name.name, "property", msg, target_span).with_related(assertion.span));
                    return;
                }
                Some(Verdict::Undefined(errs)) => {
                    let reason = errs.iter().map(|d| d.error.to_string()).collect::<Vec<_>>().join("; ");
                    let msg = format!("property `{}` undefined: {reason}", assertion.span.slice(context.source).trim());
                    outcome.diagnostics.push(spec_err(&spec.name.name, "property", msg, target_span).with_related(assertion.span));
                    return;
                }
                _ => Relation::lower(context.source, &rl, *op, &rr).ok(),
            }
        } else {
            None
        }
    } else {
        None
    };
    let goal = goal.unwrap_or_else(|| unreduced_goal("unreduced_property"));
    outcome.obligations.push(OracleObligation {
        system: spec.name.name.clone(),
        field: "property".to_owned(),
        regime: assertion.span.slice(context.source).trim().to_owned(),
        unknowns,
        bindings: BTreeMap::new(),
        equations,
        goal,
        assumptions,
        kind: ConstraintKind::Invariant,
        span: target_span,
        regime_span: target_span,
        function: None,
        derive_step: None,
        body_definitions: Vec::new(),
        diff_vars: BTreeMap::new(),
    });
}
