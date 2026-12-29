//! Three-tier step-by-step verification for `derive` declarations and embedded `derive { ... }` blocks.
//! Inputs: `Context`, `&FnDecl`, preconditions, known specs, `&mut TypeTable`, `&mut CheckOutcome`; outputs: `DeriveStepReport`s, diagnostics, counterexamples, obligations.

use crate::ast::{
    CmpOp, Constraint, ConstraintKind, DeriveBody, DeriveStep, DeriveStepKind, DeriveStepReport,
    Expr, ExprKind, FnDecl, Ident, Justification, StepStatus, TypeExpr,
};
use crate::checker::CheckOutcome;
use crate::constants;
use crate::derive_emit::{
    collect_undecided_deps, emit_derive_obligation, find_refuted_dep, is_valid_justification,
    make_step_report, push_derive_err,
};
use crate::derive_guards::{extract_domain_guards, walk_block_derives, walk_expr_derives};
use crate::diagnostic::Diagnostic;
use crate::equiv::{check_equiv, EquivVerdict, SignContext};
use crate::error::ArcheError;
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::parse_derive::expr_contains_derivative;
use crate::prop_test::test_derive_step;
use crate::relation::Relation;
use crate::scope::{collect_symbols, Scope, Symbol};
use crate::signature::{Context, Signature};
use crate::spec_ensures::lower_constraint_rel;
use crate::type_table::TypeTable;
use crate::types::{Typing, ValueType};
use std::collections::{BTreeMap, BTreeSet};

type ScopedDerive<'a> = (&'a DeriveBody, Scope, Vec<(String, Expr)>);

/// Verifies top-level `decl.derive` and any embedded `ExprKind::Derive` blocks inside `decl.body`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_fn_derives(
    context: Context, decl: &FnDecl, preconditions: &[Constraint], known_specs: &BTreeSet<&str>,
    emit_obligations: bool, expr_types: &mut TypeTable, outcome: &mut CheckOutcome,
) {
    let Some(sig) = context.functions.get(decl.name.name.as_str()) else { return };
    if let Some(body) = &decl.derive {
        DeriveState::new(context, decl, sig, preconditions, known_specs, emit_obligations, None, &[])
            .verify(body, expr_types, outcome);
        return;
    }
    let mut base_scope = Scope { complete: true, ..Scope::default() };
    for (p, ty) in decl.params.iter().zip(&sig.params) {
        base_scope.symbols.insert(p.name.name.clone(), Symbol::variable(ty.clone(), p.name.span));
    }
    let mut found: Vec<ScopedDerive<'_>> = Vec::new();
    walk_block_derives(context, &decl.body, &base_scope, &[], expr_types, &mut |db, sc, bnds| {
        found.push((db, sc.clone(), bnds.to_vec()));
    });
    for (body, sc, bnds) in found {
        DeriveState::new(context, decl, sig, preconditions, known_specs, emit_obligations, Some(sc), &bnds)
            .verify(body, expr_types, outcome);
    }
}

/// Whether `body` contains any embedded `derive { ... }` expression.
pub(crate) fn has_embedded_derive(body: &crate::ast::Block) -> bool {
    let mut found = false;
    body.walk(&mut |e| if matches!(e.kind, ExprKind::Derive(_)) { found = true; }, &mut |_| {});
    found
}

struct DeriveState<'a> {
    context: Context<'a>, decl: &'a FnDecl, sig: &'a Signature<'a>,
    preconditions: &'a [Constraint], known_specs: &'a BTreeSet<&'a str>,
    emit_obligations: bool, field_label: String, param_names: BTreeSet<String>,
    scope: Scope, signs: SignContext, prior_bindings: Vec<(String, Expr)>, bound_names: Vec<String>,
    prev_expr: Option<(Expr, Typing)>, prev_step: Option<usize>, prev_refuted: Option<usize>,
    refuted_bindings: BTreeMap<String, usize>, undecided_bindings: BTreeMap<String, usize>,
    undecided_assump_steps: Vec<usize>, assump_texts: Vec<String>, assump_rels: Vec<Relation>,
}

impl<'a> DeriveState<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        context: Context<'a>, decl: &'a FnDecl, sig: &'a Signature<'a>, preconditions: &'a [Constraint],
        known_specs: &'a BTreeSet<&'a str>, emit_obligations: bool,
        enclosing_scope: Option<Scope>, enclosing_bindings: &[(String, Expr)],
    ) -> Self {
        let param_names: BTreeSet<String> = decl.params.iter().map(|p| p.name.name.clone()).collect();
        let scope = enclosing_scope.unwrap_or_else(|| {
            let mut s = Scope { complete: true, ..Scope::default() };
            for (p, ty) in decl.params.iter().zip(&sig.params) {
                s.symbols.insert(p.name.name.clone(), Symbol::variable(ty.clone(), p.name.span));
            }
            s
        });
        let mut locals = param_names.clone();
        locals.extend(scope.symbols.keys().cloned());
        let signs = SignContext::from_constraints(context.source, preconditions).with_locals(locals);
        let field_label = decl.field.as_ref().map_or_else(|| "derive".to_owned(), |f| f.name.clone());
        let (mut assump_texts, mut assump_rels, mut bound_names) = (Vec::new(), Vec::new(), Vec::new());
        for pre in preconditions {
            if let Some(rel) = lower_constraint_rel(context, &scope, pre) {
                assump_texts.push(pre.span.slice(context.source).trim().to_owned());
                assump_rels.push(rel);
            }
        }
        for (k, e) in enclosing_bindings {
            if let Ok(rel) = Relation::define(context.source, k, e) {
                assump_texts.push(format!("{k} = {}", e.span.slice(context.source).trim()));
                assump_rels.push(rel);
                if !bound_names.contains(k) { bound_names.push(k.clone()); }
            }
        }
        Self {
            context, decl, sig, preconditions, known_specs, emit_obligations, field_label, param_names,
            scope, signs, prior_bindings: enclosing_bindings.to_vec(), bound_names,
            prev_expr: None, prev_step: None, prev_refuted: None,
            refuted_bindings: BTreeMap::new(), undecided_bindings: BTreeMap::new(),
            undecided_assump_steps: Vec::new(), assump_texts, assump_rels,
        }
    }

    fn verify(&mut self, body: &DeriveBody, expr_types: &mut TypeTable, outcome: &mut CheckOutcome) {
        if body.steps.is_empty() {
            let err = ArcheError::DeriveStepFailed {
                derive: self.decl.name.name.clone(), step: 0, justification: "derive".to_owned(),
                reason: "a `derive` block must contain at least one `step` before `conclude`".to_owned(),
            };
            outcome.diagnostics.push(Diagnostic::new(err, body.span));
            return;
        }
        for (idx, step) in body.steps.iter().enumerate() {
            match &step.kind {
                DeriveStepKind::Bind { expr, .. } | DeriveStepKind::Chain { expr } => self.verify_nested(expr, expr_types, outcome),
                DeriveStepKind::Assert { lhs, rhs, .. } => { self.verify_nested(lhs, expr_types, outcome); self.verify_nested(rhs, expr_types, outcome); }
            }
            let report = match &step.kind {
                DeriveStepKind::Bind { name, ty, expr } => self.check_bind(idx, step, name, ty.as_ref(), expr, expr_types, outcome),
                DeriveStepKind::Chain { expr } => self.check_chain(idx, step, expr, expr_types, outcome),
                DeriveStepKind::Assert { lhs, op, rhs } => self.check_assert(idx, step, lhs, *op, rhs, expr_types, outcome),
            };
            if let Some(rep) = report { outcome.derive_steps.push(rep); }
        }
        self.verify_nested(&body.conclude, expr_types, outcome);
    }

    fn verify_nested(&self, expr: &Expr, expr_types: &mut TypeTable, outcome: &mut CheckOutcome) {
        let mut nested: Vec<ScopedDerive<'_>> = Vec::new();
        walk_expr_derives(self.context, expr, &self.scope, &self.prior_bindings, expr_types, &mut |db, sc, bnds| nested.push((db, sc.clone(), bnds.to_vec())));
        for (db, sc, bnds) in nested {
            DeriveState::new(self.context, self.decl, self.sig, self.preconditions, self.known_specs, self.emit_obligations, Some(sc), &bnds).verify(db, expr_types, outcome);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_bind(&mut self, idx: usize, step: &DeriveStep, name: &Ident, ty: Option<&TypeExpr>, expr: &Expr, expr_types: &mut TypeTable, outcome: &mut CheckOutcome) -> Option<DeriveStepReport> {
        if !is_valid_justification(self.context, self.known_specs, &step.justification) { return Some(self.fail_bind(idx, step, &name.name, format!("unknown justification `{}` is not a built-in rule or declared item in scope", step.justification.as_str()), vec![], outcome)); }
        if self.param_names.contains(&name.name) { return Some(self.fail_bind(idx, step, &name.name, format!("cannot shadow parameter `{}` with a derive step binding; use `step {} == ...`", name.name, name.name), vec![], outcome)); }
        if constants::lookup(&name.name).is_some() { return Some(self.fail_bind(idx, step, &name.name, format!("cannot shadow built-in constant `{}` in a derive step binding", name.name), vec![], outcome)); }
        let before = outcome.diagnostics.len();
        let declared = ty.and_then(|t| ValueType::resolve(self.context.source, t, self.context.types, &mut outcome.diagnostics));
        let exp_ty = declared.as_ref().map(Typing::from);
        let geom = Geometry::of_exprs(&[expr], None, &self.scope, self.context.functions);
        let found = Inference::new(self.context, &self.scope, geom, &mut outcome.diagnostics).with_types(expr_types).infer_expected(expr, exp_ty.as_ref());
        if let Some(exp) = &exp_ty { if exp.unify(&found).is_none() { outcome.diagnostics.push(Diagnostic::new(exp.conflict("derive step", &found), expr.span)); } }
        let resolved = declared.or_else(|| found.settled());
        if outcome.diagnostics.len() > before {
            self.scope.symbols.insert(name.name.clone(), Symbol::variable(resolved, name.span));
            self.refuted_bindings.insert(name.name.clone(), idx); self.prev_refuted = Some(idx);
            return Some(self.mk_rep(idx, &name.name, step, "tier0", StepStatus::Refuted, Some("type or dimension error".into()), None, None, vec![]));
        }
        if let Some(k) = find_refuted_dep(&self.refuted_bindings, &[expr]) {
            self.scope.symbols.insert(name.name.clone(), Symbol::variable(resolved, name.span));
            return Some(self.fail_bind(idx, step, &name.name, format!("depends on earlier refuted step #{k}"), vec![k], outcome));
        }
        if let Some(prev_def) = self.prior_bindings.iter().rev().find(|(n, _)| n == &name.name).map(|(_, e)| e.clone()) {
            if matches!(step.justification, Justification::Definition) { return Some(self.fail_bind(idx, step, &name.name, format!("cannot use `by: definition` to redefine `{}`; use `by: algebra`", name.name), vec![], outcome)); }
            let rep = self.verify_relation(idx, &name.name, step, &prev_def, CmpOp::Eq, expr, None, outcome);
            if rep.as_ref().is_none_or(|r| r.status != StepStatus::Refuted) { self.prior_bindings.push((name.name.clone(), expr.clone())); self.prev_expr = Some((expr.clone(), found)); self.prev_step = Some(idx); self.prev_refuted = None; }
            else { self.refuted_bindings.insert(name.name.clone(), idx); self.prev_refuted = Some(idx); }
            return rep;
        }
        if matches!(step.justification, Justification::Algebra | Justification::Simplify | Justification::Substitution | Justification::Identity) {
            let mut syms = Vec::new(); collect_symbols(expr, &mut syms);
            if !syms.iter().any(|(n, _)| self.prior_bindings.iter().any(|(b, _)| b == n)) {
                self.scope.symbols.insert(name.name.clone(), Symbol::variable(resolved, name.span));
                return Some(self.fail_bind(idx, step, &name.name, format!("fresh binding `{}` does not reference any prior binding; use `by: definition`", name.name), vec![], outcome));
            }
        }
        let (mut any_undecided, mut first_ob, mut proved_by_alg) = (false, None, false);
        for g in extract_domain_guards(self.context.source, expr) {
            let has_deriv = expr_contains_derivative(&g.lhs) || expr_contains_derivative(&g.rhs);
            if !has_deriv && check_equiv(self.context.source, &g.lhs, g.op, &g.rhs, &self.prior_bindings, &self.signs) == EquivVerdict::Proved { proved_by_alg = true; continue; }
            if !has_deriv {
                if let Some(ce) = test_derive_step(self.context, &self.decl.name.name, &self.decl.params, &self.sig.params, self.preconditions, &self.prior_bindings, &g.lhs, g.op, &g.rhs, step.span) {
                    let reason = format!("domain guard `{}` failed: {}", g.text, ce.reason);
                    push_derive_err(&self.decl.name.name, idx, step, &reason, outcome);
                    outcome.counterexamples.push(ce.clone());
                    self.scope.symbols.insert(name.name.clone(), Symbol::variable(resolved, name.span));
                    self.refuted_bindings.insert(name.name.clone(), idx); self.prev_refuted = Some(idx);
                    return Some(self.mk_rep(idx, &name.name, step, "tier1_prop", StepStatus::Refuted, Some(reason), Some(ce), None, vec![]));
                }
            }
            any_undecided = true;
            if self.emit_obligations { first_ob.get_or_insert(self.emit_ob(idx, step.span, &g.lhs, g.op, &g.rhs, Some(&g.text), outcome)); }
        }
        self.scope.symbols.insert(name.name.clone(), Symbol::variable(resolved, name.span));
        self.signs.locals.insert(name.name.clone());
        self.prior_bindings.push((name.name.clone(), expr.clone()));
        if !self.bound_names.contains(&name.name) { self.bound_names.push(name.name.clone()); }
        self.prev_expr = Some((expr.clone(), found)); self.prev_step = Some(idx); self.prev_refuted = None;
        if let Ok(rel) = Relation::define(self.context.source, &name.name, expr) {
            self.assump_texts.push(format!("{} = {}", name.name, expr.span.slice(self.context.source).trim()));
            self.assump_rels.push(rel);
        }
        if any_undecided {
            let deps = self.undecided_assump_steps.clone();
            self.undecided_bindings.insert(name.name.clone(), idx); self.undecided_assump_steps.push(idx);
            return self.emit_obligations.then(|| self.mk_rep(idx, &name.name, step, "tier2_sympy", StepStatus::Undecided, None, None, first_ob, deps));
        }
        let deps = collect_undecided_deps(&self.undecided_bindings, &self.undecided_assump_steps, &[expr], None);
        let tier = if proved_by_alg || !matches!(step.justification, Justification::Definition | Justification::Units) { "tier1_algebra" } else { "tier0" };
        Some(self.mk_rep(idx, &name.name, step, tier, StepStatus::Proved, None, None, None, deps))
    }

    fn fail_bind(&mut self, idx: usize, step: &DeriveStep, name: &str, reason: String, deps: Vec<usize>, outcome: &mut CheckOutcome) -> DeriveStepReport {
        push_derive_err(&self.decl.name.name, idx, step, &reason, outcome);
        self.refuted_bindings.insert(name.to_owned(), idx); self.prev_refuted = Some(idx);
        self.mk_rep(idx, name, step, "tier0", StepStatus::Refuted, Some(reason), None, None, deps)
    }

    fn check_chain(&mut self, idx: usize, step: &DeriveStep, expr: &Expr, expr_types: &mut TypeTable, outcome: &mut CheckOutcome) -> Option<DeriveStepReport> {
        if !is_valid_justification(self.context, self.known_specs, &step.justification) { return Some(self.fail_step(idx, "chain", step, format!("unknown justification `{}` is not a built-in rule or declared item in scope", step.justification.as_str()), vec![], outcome)); }
        if let Some(k) = self.prev_refuted.or_else(|| find_refuted_dep(&self.refuted_bindings, &[expr])) { return Some(self.fail_step(idx, "chain", step, format!("depends on earlier refuted step #{k}"), vec![k], outcome)); }
        let Some((prev, prev_ty)) = self.prev_expr.clone() else { return Some(self.fail_step(idx, "chain", step, "chained `step = ...` requires a preceding step".into(), vec![], outcome)); };
        let before = outcome.diagnostics.len();
        let geom = Geometry::of_exprs(&[expr], None, &self.scope, self.context.functions);
        let found = Inference::new(self.context, &self.scope, geom, &mut outcome.diagnostics).with_types(expr_types).infer(expr);
        if outcome.diagnostics.len() == before && prev_ty.unify(&found).is_none() { outcome.diagnostics.push(Diagnostic::new(prev_ty.conflict("derive chain", &found), expr.span)); }
        if outcome.diagnostics.len() > before { self.prev_refuted = Some(idx); return Some(self.mk_rep(idx, "chain", step, "tier0", StepStatus::Refuted, Some("type or dimension mismatch".into()), None, None, vec![])); }
        let rep = self.verify_relation(idx, "chain", step, &prev, CmpOp::Eq, expr, self.prev_step, outcome);
        if rep.as_ref().is_none_or(|r| r.status != StepStatus::Refuted) { self.prev_expr = Some((expr.clone(), found)); self.prev_step = Some(idx); self.prev_refuted = None; } else { self.prev_refuted = Some(idx); }
        rep
    }

    #[allow(clippy::too_many_arguments)]
    fn check_assert(&mut self, idx: usize, step: &DeriveStep, lhs: &Expr, op: CmpOp, rhs: &Expr, expr_types: &mut TypeTable, outcome: &mut CheckOutcome) -> Option<DeriveStepReport> {
        if !is_valid_justification(self.context, self.known_specs, &step.justification) { return Some(self.fail_step(idx, "assert", step, format!("unknown justification `{}` is not a built-in rule or declared item in scope", step.justification.as_str()), vec![], outcome)); }
        if let Some(k) = find_refuted_dep(&self.refuted_bindings, &[lhs, rhs]) { return Some(self.fail_step(idx, "assert", step, format!("depends on earlier refuted step #{k}"), vec![k], outcome)); }
        let before = outcome.diagnostics.len();
        let geom = Geometry::of_exprs(&[lhs, rhs], None, &self.scope, self.context.functions);
        let ty = Inference::new(self.context, &self.scope, geom, &mut outcome.diagnostics).with_types(expr_types).comparison(op, lhs, rhs);
        if outcome.diagnostics.len() > before { self.prev_refuted = Some(idx); return Some(self.mk_rep(idx, "assert", step, "tier0", StepStatus::Refuted, Some("type or dimension mismatch".into()), None, None, vec![])); }
        let rep = self.verify_relation(idx, "assert", step, lhs, op, rhs, None, outcome);
        if op == CmpOp::Eq && rep.as_ref().is_none_or(|r| r.status != StepStatus::Refuted) { self.prev_expr = Some((rhs.clone(), ty)); self.prev_step = Some(idx); self.prev_refuted = None; }
        else if rep.as_ref().is_some_and(|r| r.status == StepStatus::Refuted) { self.prev_refuted = Some(idx); }
        rep
    }

    fn fail_step(&mut self, idx: usize, label: &str, step: &DeriveStep, reason: String, deps: Vec<usize>, outcome: &mut CheckOutcome) -> DeriveStepReport {
        push_derive_err(&self.decl.name.name, idx, step, &reason, outcome);
        self.prev_refuted = Some(idx);
        self.mk_rep(idx, label, step, "tier0", StepStatus::Refuted, Some(reason), None, None, deps)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_relation(&mut self, idx: usize, label: &str, step: &DeriveStep, lhs: &Expr, op: CmpOp, rhs: &Expr, chain_from: Option<usize>, outcome: &mut CheckOutcome) -> Option<DeriveStepReport> {
        let has_deriv = expr_contains_derivative(lhs) || expr_contains_derivative(rhs);
        if !has_deriv {
            if check_equiv(self.context.source, lhs, op, rhs, &self.prior_bindings, &self.signs) == EquivVerdict::Proved {
                let deps = collect_undecided_deps(&self.undecided_bindings, &self.undecided_assump_steps, &[lhs, rhs], chain_from);
                self.push_assumption(lhs, op, rhs);
                return Some(self.mk_rep(idx, label, step, "tier1_algebra", StepStatus::Proved, None, None, None, deps));
            }
            if let Some(ce) = test_derive_step(self.context, &self.decl.name.name, &self.decl.params, &self.sig.params, self.preconditions, &self.prior_bindings, lhs, op, rhs, step.span) {
                push_derive_err(&self.decl.name.name, idx, step, &ce.reason, outcome);
                outcome.counterexamples.push(ce.clone());
                return Some(self.mk_rep(idx, label, step, "tier1_prop", StepStatus::Refuted, Some(ce.reason.clone()), Some(ce), None, vec![]));
            }
        }
        let deps = self.undecided_assump_steps.clone();
        let ob_idx = self.emit_obligations.then(|| self.emit_ob(idx, step.span, lhs, op, rhs, None, outcome));
        self.push_assumption(lhs, op, rhs);
        self.undecided_assump_steps.push(idx);
        self.emit_obligations.then(|| self.mk_rep(idx, label, step, "tier2_sympy", StepStatus::Undecided, None, None, ob_idx, deps))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_ob(&self, idx: usize, span: crate::span::Span, lhs: &Expr, op: CmpOp, rhs: &Expr, label: Option<&str>, outcome: &mut CheckOutcome) -> usize {
        emit_derive_obligation(self.context, self.decl, self.sig, &self.field_label, &self.scope, &self.assump_texts, &self.assump_rels, &self.bound_names, idx, span, lhs, op, rhs, label, outcome)
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_rep(&self, idx: usize, label: &str, step: &DeriveStep, tier: &str, status: StepStatus, reason: Option<String>, ce: Option<crate::ast::Counterexample>, ob: Option<usize>, deps: Vec<usize>) -> DeriveStepReport {
        make_step_report(self.context.source, &self.decl.name.name, idx, label, step, tier, status, reason, ce, ob, deps)
    }

    fn push_assumption(&mut self, lhs: &Expr, op: CmpOp, rhs: &Expr) {
        let c = Constraint { lhs: lhs.clone(), op, rhs: rhs.clone(), kind: ConstraintKind::DeriveStep, span: lhs.span.to(rhs.span) };
        if let Some(rel) = lower_constraint_rel(self.context, &self.scope, &c).or_else(|| Relation::lower(self.context.source, lhs, op, rhs).ok()) {
            self.assump_texts.push(format!("{} {} {}", lhs.span.slice(self.context.source).trim(), op.symbol(), rhs.span.slice(self.context.source).trim()));
            self.assump_rels.push(rel);
        }
    }
}
