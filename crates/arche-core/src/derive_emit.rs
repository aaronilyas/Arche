//! Obligation emission, differentiation-variable inference, and diagnostic helpers for `derive_check`.
//! Inputs: `Context`, `&FnDecl`, `&Signature`, `&Scope`, `Relation`s, step metadata; outputs: `OracleObligation` index, `DeriveStepReport`.

use crate::ast::{CmpOp, Constraint, ConstraintKind, Counterexample, DeriveStep, DeriveStepReport, Expr, FnDecl, Justification, StepStatus};
use crate::checker::CheckOutcome;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::regime::OracleObligation;
use crate::relation::{Instruction, Relation};
use crate::scope::{collect_symbols, Scope};
use crate::signature::{Context, Signature};
use crate::span::Span;
use crate::spec_ensures::{lower_constraint_rel, unreduced_goal};
use crate::types::ValueType;
use crate::units::Dimension;
use std::collections::BTreeMap;

/// Emits one `DeriveStep` `OracleObligation` carrying `body_definitions` and inferred `diff_vars`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_derive_obligation(
    context: Context,
    decl: &FnDecl,
    sig: &Signature,
    field_label: &str,
    scope: &Scope,
    assump_texts: &[String],
    assump_rels: &[Relation],
    bound_names: &[String],
    idx: usize,
    span: Span,
    lhs: &Expr,
    op: CmpOp,
    rhs: &Expr,
    label_override: Option<&str>,
    outcome: &mut CheckOutcome,
) -> usize {
    let c = Constraint { lhs: lhs.clone(), op, rhs: rhs.clone(), kind: ConstraintKind::DeriveStep, span };
    let goal = lower_constraint_rel(context, scope, &c)
        .or_else(|| Relation::lower(context.source, lhs, op, rhs).ok())
        .unwrap_or_else(|| unreduced_goal("unreduced_derive_step"));
    let (mut unknowns, mut syms) = (Vec::new(), Vec::new());
    collect_symbols(lhs, &mut syms);
    collect_symbols(rhs, &mut syms);
    for (n, _) in syms {
        if !unknowns.iter().any(|u| u == n) { unknowns.push(n.to_owned()); }
    }
    let has_deriv = rel_has_deriv(&goal) || assump_rels.iter().any(rel_has_deriv);
    let diff_vars = if has_deriv { infer_diff_vars(decl, sig) } else { BTreeMap::new() };
    let regime = label_override.map_or_else(
        || format!("{} {} {}", lhs.span.slice(context.source).trim(), op.symbol(), rhs.span.slice(context.source).trim()),
        ToOwned::to_owned,
    );
    let ob_idx = outcome.obligations.len();
    outcome.obligations.push(OracleObligation {
        system: decl.name.name.clone(),
        field: field_label.to_owned(),
        regime,
        unknowns,
        bindings: BTreeMap::new(),
        equations: assump_texts.to_vec(),
        goal,
        assumptions: assump_rels.to_vec(),
        kind: ConstraintKind::DeriveStep,
        span,
        regime_span: span,
        function: Some(decl.name.name.clone()),
        derive_step: Some(idx),
        body_definitions: bound_names.to_vec(),
        diff_vars,
    });
    ob_idx
}

/// Infers unique time (`s`) and space (`m`) differentiation variable names when not literally named `t`/`x`.
pub(crate) fn infer_diff_vars(decl: &FnDecl, sig: &Signature) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let find_unique = |target: Dimension, default_name: &str| -> Option<String> {
        if decl.params.iter().any(|p| p.name.name == default_name) {
            return Some(default_name.to_owned());
        }
        let mut matches = decl.params.iter().zip(&sig.params).filter_map(|(p, ty)| match ty {
            Some(ValueType::Scalar(d)) if *d == target => Some(p.name.name.clone()),
            _ => None,
        });
        let first = matches.next()?;
        matches.next().is_none().then_some(first)
    };
    if let Some(tv) = find_unique(Dimension::TIME, "t") {
        out.insert("ddt".to_owned(), tv);
    }
    if let Some(xv) = find_unique(Dimension::LENGTH, "x") {
        out.insert("grad".to_owned(), xv.clone());
        out.insert("laplacian".to_owned(), xv);
    }
    out
}

pub(crate) fn push_derive_err(derive_name: &str, idx: usize, step: &DeriveStep, reason: &str, outcome: &mut CheckOutcome) {
    let err = ArcheError::DeriveStepFailed {
        derive: derive_name.to_owned(),
        step: idx,
        justification: step.justification.as_str().to_owned(),
        reason: reason.to_owned(),
    };
    outcome.diagnostics.push(Diagnostic::new(err, step.span));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_step_report(
    source: &str,
    derive_name: &str,
    idx: usize,
    label: &str,
    step: &DeriveStep,
    tier: &str,
    status: StepStatus,
    reason: Option<String>,
    counterexample: Option<Counterexample>,
    obligation_index: Option<usize>,
    depends_on: Vec<usize>,
) -> DeriveStepReport {
    DeriveStepReport {
        derive_name: derive_name.to_owned(),
        step_index: idx,
        label: label.to_owned(),
        text: step.span.slice(source).trim().to_owned(),
        justification: step.justification.as_str().to_owned(),
        tier: tier.to_owned(),
        status,
        reason,
        counterexample,
        obligation_index,
        depends_on,
        span: step.span,
    }
}

fn rel_has_deriv(rel: &Relation) -> bool {
    let has = |code: &[Instruction]| {
        code.iter().any(|i| matches!(i, Instruction::Call(n) if matches!(n.as_str(), "ddt" | "grad" | "div" | "curl" | "laplacian")))
    };
    has(&rel.lhs) || has(&rel.rhs)
}

/// Returns true iff `just` is a built-in justification or names a declared item in scope.
pub(crate) fn is_valid_justification(context: Context, known_specs: &std::collections::BTreeSet<&str>, just: &Justification) -> bool {
    match just {
        Justification::Named(id) => {
            let n = id.name.as_str();
            context.models.fields.contains_key(n) || context.models.systems.contains_key(n)
                || context.models.networks.contains_key(n) || context.models.traits.contains(n)
                || context.models.specs.contains(n) || known_specs.contains(n)
                || context.functions.contains_key(n)
        }
        _ => true,
    }
}

/// Returns the first earlier refuted step index referenced by `exprs`, if any.
pub(crate) fn find_refuted_dep(refuted: &BTreeMap<String, usize>, exprs: &[&Expr]) -> Option<usize> {
    let mut syms = Vec::new();
    for e in exprs { collect_symbols(e, &mut syms); }
    syms.iter().find_map(|(n, _)| refuted.get(*n).copied())
}

/// Collects all prior undecided step indices that `exprs` (or an optional chained predecessor) depend on.
pub(crate) fn collect_undecided_deps(
    undecided: &BTreeMap<String, usize>, assump_steps: &[usize], exprs: &[&Expr], extra_step: Option<usize>,
) -> Vec<usize> {
    let (mut deps, mut syms) = (std::collections::BTreeSet::new(), Vec::new());
    for e in exprs { collect_symbols(e, &mut syms); }
    for (n, _) in syms { if let Some(&k) = undecided.get(n) { deps.insert(k); } }
    if let Some(k) = extra_step { if assump_steps.contains(&k) { deps.insert(k); } }
    deps.into_iter().collect()
}
