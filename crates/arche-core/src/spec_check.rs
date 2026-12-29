//! Immutable spec conformance checker and `verify_against_spec` entry point for `arche-core`.
//! Inputs: `spec_src: &str`, `candidate_src: &str`, `&[PathBuf]`; output: `VerificationReport`.

use crate::ast::{Constraint, ConstraintKind, FnDecl, Item, Program, SpecDecl, SpecFnDecl};
use crate::ast_norm::{item_span, norm_constraint, spec_err};
use crate::checker::{check_with_specs, CheckOutcome};
use crate::declarations::{Field, Traits};
use crate::derive_check::check_fn_derives;
use crate::derive_guards::{block_returns_derive, fn_derives_are_nontrivial};
use crate::diagnostic::Diagnostic;
use crate::fn_contracts::{all_symbols_in_scope, check_extra_fn_preconditions};
use crate::resolver::resolve_pair;
use crate::scope::{Scope, Symbol};
use crate::signature::Context;
use crate::span::{Position, Span};
use crate::spec_ensures::check_fn_ensures;
use crate::spec_iface::{check_spec_field, check_spec_system};
use crate::spec_iface_graph::{check_spec_diagram, check_spec_network};
use crate::spec_laws::check_spec_laws_and_properties;
use crate::spec_shadow::check_shadowing_and_duplicates;
use crate::type_table::TypeTable;
use crate::types::ValueType;
use crate::verify::{relocate_and_assemble, VerificationReport};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

/// Parses `spec_src` and `candidate_src` separately, enforces immutability and structural spec
/// conformance (`E0017`), checks `ensures:`/`invariant:`/`property:`, and returns a `VerificationReport`.
pub fn verify_against_spec(
    spec_src: &str,
    candidate_src: &str,
    search_paths: &[PathBuf],
) -> VerificationReport {
    let pair = resolve_pair(candidate_src, spec_src, search_paths);
    if !pair.spec_diagnostics.is_empty() {
        let outcome = CheckOutcome { diagnostics: pair.spec_diagnostics, ..CheckOutcome::default() };
        return relocate_and_assemble(outcome, &pair.map);
    }
    if !pair.candidate_diagnostics.is_empty() {
        let outcome = CheckOutcome { diagnostics: pair.candidate_diagnostics, ..CheckOutcome::default() };
        return relocate_and_assemble(outcome, &pair.map);
    }

    let fallback_span = candidate_fallback_span(candidate_src, &pair.candidate);
    let mut combined_items = Vec::new();
    for item in &pair.spec.items {
        if !matches!(item, Item::Spec(_) | Item::Implements(_)) {
            combined_items.push(item.clone());
        }
    }
    for item in &pair.candidate.items {
        if !matches!(item, Item::Spec(_)) {
            combined_items.push(item.clone());
        }
    }
    let combined = Program { items: combined_items };
    let outcome = check_with_specs(
        &pair.source,
        &combined,
        &pair.spec,
        &pair.candidate,
        pair.map.main_len(),
        fallback_span,
    );
    relocate_and_assemble(outcome, &pair.map)
}

/// Checks shadowing, duplicate spec items, `implements`, required interfaces, `ensures:`, and laws.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_spec_conformance(
    context: Context,
    spec_prog: &Program,
    cand_prog: &Program,
    fields: &BTreeMap<&str, Field>,
    traits: &Traits,
    fallback_span: Span,
    expr_types: &mut TypeTable,
    outcome: &mut CheckOutcome,
) {
    let specs: Vec<&SpecDecl> = spec_prog
        .items
        .iter()
        .filter_map(|i| match i { Item::Spec(s) => Some(s), _ => None })
        .collect();
    let spec_label = specs.first().map_or("spec", |s| s.name.name.as_str());
    check_shadowing_and_duplicates(spec_prog, cand_prog, spec_label, &mut outcome.diagnostics);

    if cand_prog.items.is_empty() && !specs.is_empty() {
        outcome.diagnostics.push(spec_err(
            spec_label,
            "candidate",
            "candidate source is empty or comments-only",
            fallback_span,
        ));
        return;
    }

    let spec_names: BTreeSet<&str> = specs.iter().map(|s| s.name.name.as_str()).collect();
    let impls: Vec<_> = cand_prog
        .items
        .iter()
        .filter_map(|i| match i { Item::Implements(imp) => Some(imp), _ => None })
        .collect();
    for imp in &impls {
        if !spec_names.contains(imp.spec.name.as_str()) {
            let msg = format!("candidate implements unknown spec `{}`", imp.spec.name);
            outcome.diagnostics.push(spec_err(spec_label, &imp.spec.name, msg, imp.span));
        }
    }

    for spec in &specs {
        if !impls.iter().any(|imp| imp.spec.name == spec.name.name) {
            let span = impls.first().map_or(fallback_span, |i| i.span);
            let msg = format!("candidate must declare `implements {};`", spec.name.name);
            outcome.diagnostics.push(spec_err(&spec.name.name, "implements", msg, span));
        }
        let domain_hints = check_spec_laws_and_properties(
            context, spec, cand_prog, fields, traits, fallback_span, expr_types, outcome,
        );
        for req_fn in &spec.functions {
            check_spec_fn(context, spec_prog, spec, &spec_names, req_fn, cand_prog, fallback_span, &domain_hints, expr_types, outcome);
        }
        for req_field in &spec.fields {
            check_spec_field(context, spec, req_field, cand_prog, fallback_span, &mut outcome.diagnostics);
        }
        for req_sys in &spec.systems {
            check_spec_system(context, spec, req_sys, cand_prog, fields, fallback_span, &mut outcome.diagnostics);
        }
        for req_diag in &spec.diagrams {
            check_spec_diagram(context.source, spec, req_diag, cand_prog, fallback_span, &mut outcome.diagnostics);
        }
        for req_net in &spec.networks {
            check_spec_network(context, spec, req_net, cand_prog, fallback_span, &mut outcome.diagnostics);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_spec_fn(
    context: Context,
    spec_prog: &Program,
    spec: &SpecDecl,
    spec_names: &BTreeSet<&str>,
    req: &SpecFnDecl,
    cand_prog: &Program,
    fallback: Span,
    domain_hints: &BTreeMap<String, Vec<f64>>,
    expr_types: &mut TypeTable,
    outcome: &mut CheckOutcome,
) {
    let cand = cand_prog.items.iter().find_map(|i| match i {
        Item::Function(f) if f.name.name == req.name.name => Some(f),
        _ => None,
    });
    let Some(cand) = cand else {
        let what = if req.is_derive { "derivation" } else { "function" };
        let msg = format!("missing required {what} `{}`", req.name.name);
        outcome.diagnostics.push(spec_err(&spec.name.name, &req.name.name, msg, fallback).with_related(req.span));
        return;
    };
    if req.is_derive {
        if cand.derive.is_none() && !block_returns_derive(&cand.body) {
            let msg = format!("spec `{}` requires `{}` to be a `derive` declaration or return a `derive` block", spec.name.name, req.name.name);
            outcome.diagnostics.push(spec_err(&spec.name.name, &req.name.name, msg, cand.name.span).with_related(req.span));
        } else if !fn_derives_are_nontrivial(context.source, cand) {
            let msg = format!("derivation `{}` must include at least one non-trivial deductive step (not only `by: definition` or no-op rewrites)", req.name.name);
            outcome.diagnostics.push(spec_err(&spec.name.name, &req.name.name, msg, cand.name.span).with_related(req.span));
        }
    }
    let (sname, fname) = (&spec.name.name, &req.name.name);
    let resolve = |ty| ValueType::resolve(context.source, ty, context.types, &mut Vec::new());

    if cand.params.len() != req.params.len() {
        let msg = format!("function `{fname}` expects {} parameter(s), found {}", req.params.len(), cand.params.len());
        outcome.diagnostics.push(spec_err(sname, fname, msg, cand.name.span).with_related(req.span));
    } else {
        for (rp, cp) in req.params.iter().zip(&cand.params) {
            if rp.name.name != cp.name.name {
                let msg = format!("parameter `{}` must be named `{}`", cp.name.name, rp.name.name);
                outcome.diagnostics.push(spec_err(sname, fname, msg, cp.name.span).with_related(rp.name.span));
            }
            if resolve(&rp.ty) != resolve(&cp.ty) {
                let msg = format!(
                    "parameter `{}` type `{}` does not match spec type `{}`",
                    cp.name.name, cp.ty.span.slice(context.source).trim(), rp.ty.span.slice(context.source).trim()
                );
                outcome.diagnostics.push(spec_err(sname, fname, msg, cp.ty.span).with_related(rp.ty.span));
            }
        }
    }
    if resolve(&req.returns) != resolve(&cand.returns) {
        let msg = format!(
            "return type `{}` does not match spec return type `{}`",
            cand.returns.span.slice(context.source).trim(), req.returns.span.slice(context.source).trim()
        );
        outcome.diagnostics.push(spec_err(sname, fname, msg, cand.returns.span).with_related(req.returns.span));
    }
    let req_field = req.field.as_ref().map(|f| f.name.as_str());
    let cand_field = cand.field.as_ref().map(|f| f.name.as_str());
    if req_field != cand_field {
        let msg = format!("`in Field` binding `{cand_field:?}` does not match spec binding `{req_field:?}`");
        let span = cand.field.as_ref().map_or(cand.name.span, |f| f.span);
        outcome.diagnostics.push(spec_err(sname, fname, msg, span).with_related(req.span));
    }

    check_fn_contract_clauses(context.source, sname, req, cand, &mut outcome.diagnostics);

    let spec_pres: Vec<_> = req.contracts.iter().filter(|c| c.kind != ConstraintKind::Ensures).cloned().collect();
    let spec_ensures: Vec<_> = req.contracts.iter().filter(|c| c.kind == ConstraintKind::Ensures).cloned().collect();
    check_extra_fn_preconditions(context, cand, &spec_pres, expr_types, outcome);
    let mut all_pres = spec_pres;
    if let Some(fid) = &req.field {
        let mut fn_scope = Scope { complete: true, ..Scope::default() };
        for p in &cand.params {
            fn_scope.symbols.insert(p.name.name.clone(), Symbol::variable(resolve(&p.ty), p.name.span));
        }
        for c in spec_field_constraints(spec_prog, spec, &fid.name) {
            if all_symbols_in_scope(c, &fn_scope) {
                all_pres.push(c.clone());
            }
        }
    }
    check_fn_derives(context, cand, &all_pres, spec_names, true, expr_types, outcome);
    check_fn_ensures(
        context, cand, &spec_ensures, &all_pres, Some(sname), domain_hints, true, expr_types, outcome,
    );
}

/// Resolves `in Field` constraints exclusively from the locked `spec` (never from candidate overrides).
fn spec_field_constraints<'a>(spec_prog: &'a Program, spec: &'a SpecDecl, target: &str) -> &'a [Constraint] {
    let field_name = spec
        .systems
        .iter()
        .find(|s| s.name.name == target)
        .and_then(|s| s.field.as_ref().map(|f| f.name.as_str()))
        .or_else(|| {
            spec_prog.items.iter().find_map(|i| match i {
                Item::System(s) if s.name.name == target => Some(s.field.name.as_str()),
                _ => None,
            })
        })
        .unwrap_or(target);
    if let Some(f) = spec.fields.iter().find(|f| f.name.name == field_name) {
        return &f.regimes;
    }
    spec_prog
        .items
        .iter()
        .find_map(|i| match i { Item::Field(f) if f.name.name == field_name => Some(f.regimes.as_slice()), _ => None })
        .unwrap_or(&[])
}

fn check_fn_contract_clauses(
    source: &str, spec_name: &str, req: &SpecFnDecl, cand: &FnDecl, diags: &mut Vec<Diagnostic>,
) {
    let spec_set: BTreeSet<String> = req.contracts.iter().map(|c| norm_constraint(source, c)).collect();
    for c in &cand.contracts {
        if !spec_set.contains(&norm_constraint(source, c)) {
            let msg = format!("contract clause `{}` alters or adds beyond spec `{spec_name}`", c.span.slice(source).trim());
            diags.push(spec_err(spec_name, &cand.name.name, msg, c.span));
        }
    }
    for kind in [ConstraintKind::Precondition, ConstraintKind::Assumption, ConstraintKind::Ensures] {
        let cand_of_kind: BTreeSet<String> = cand
            .contracts
            .iter()
            .filter(|c| c.kind == kind)
            .map(|c| norm_constraint(source, c))
            .collect();
        if cand_of_kind.is_empty() { continue; }
        for rc in req.contracts.iter().filter(|c| c.kind == kind) {
            if !cand_of_kind.contains(&norm_constraint(source, rc)) {
                let msg = format!("spec clause `{}` was omitted or weakened", rc.span.slice(source).trim());
                diags.push(spec_err(spec_name, &cand.name.name, msg, cand.name.span).with_related(rc.span));
            }
        }
    }
}

fn candidate_fallback_span(candidate_src: &str, cand_prog: &Program) -> Span {
    if let Some(first) = cand_prog.items.first() { return item_span(first); }
    let start = Position::START;
    let end = start.advance(candidate_src.get(..candidate_src.len().min(1)).unwrap_or_default());
    Span { start, end }
}
