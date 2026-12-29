//! Static verification and `OracleObligation` lowering for `fn` physical contracts (`requires:`, `assume:`, `in Field`).
//! Inputs: `Context`, `&Program`, `main_len`, `&mut TypeTable`, `&mut CheckOutcome`; outputs: diagnostics and `OracleObligation`s.

use crate::ast::{Constraint, FnDecl, Item, Program};
use crate::checker::CheckOutcome;
use crate::constants;
use crate::declarations::{redeclaration, unresolved};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::lowering::reduce_constraint;
use crate::regime::{violation_error, OracleObligation, ValidityEnvelope, Verdict};
use crate::relation::Relation;
use crate::scope::{collect_symbols, Scope, Symbol};
use crate::signature::Context;
use crate::symbolic::Reducer;
use crate::type_table::TypeTable;
use crate::types::ValueType;
use std::collections::{BTreeMap, BTreeSet};

/// Statically verifies `in Field`, `requires:`, and `assume:` contracts on every `fn` declaration.
/// Imported `fn`s (`offset > main_len`) still report static errors but do not emit undecided obligations.
pub fn check_fn_contracts(
    context: Context,
    program: &Program,
    main_len: usize,
    expr_types: &mut TypeTable,
    outcome: &mut CheckOutcome,
) {
    let mut seen = BTreeSet::new();
    for item in &program.items {
        let Item::Function(decl) = item else { continue };
        let is_first = seen.insert(decl.name.name.as_str());
        if decl.field.is_none() && decl.contracts.is_empty() {
            continue;
        }
        let emit_obligations = is_first && decl.name.span.start.offset <= main_len;
        check_one_fn(context, decl, emit_obligations, expr_types, outcome);
    }
}

fn check_one_fn(
    context: Context,
    decl: &FnDecl,
    emit_obligations: bool,
    expr_types: &mut TypeTable,
    outcome: &mut CheckOutcome,
) {
    let mut scope = Scope { complete: true, ..Scope::default() };
    for param in &decl.params {
        let ty = ValueType::resolve(context.source, &param.ty, context.types, &mut Vec::new());
        scope.symbols.insert(param.name.name.clone(), Symbol::variable(ty, param.name.span));
    }

    let mut bad_field_params: BTreeSet<&str> = BTreeSet::new();
    let resolved_field = if let Some(target) = &decl.field {
        match context.models.resolve_fn_field(&target.name) {
            Some((fname, fscope)) => {
                // Any parameter sharing a field quantity's name must match its physical dimension/type.
                for param in &decl.params {
                    if let (Some(p_ty), Some(f_sym)) = (
                        scope.symbols.get(&param.name.name).and_then(|s| s.ty.as_ref()),
                        fscope.scope.symbols.get(&param.name.name),
                    ) {
                        if let Some(expected) = &f_sym.ty {
                            if expected != p_ty {
                                let err = redeclaration(&param.name.name, expected, p_ty);
                                outcome
                                    .diagnostics
                                    .push(Diagnostic::new(err, param.name.span).with_related(f_sym.span));
                                bad_field_params.insert(param.name.name.as_str());
                            }
                        }
                    }
                }
                Some((fname.to_owned(), fscope))
            }
            None => {
                let err = unresolved(&target.name, "field");
                outcome.diagnostics.push(Diagnostic::new(err, target.span));
                None
            }
        }
    } else {
        None
    };

    // Typecheck the function's own `requires:` / `assume:` clauses with undeclared checks enabled.
    let mut fn_contract_ok = vec![true; decl.contracts.len()];
    for (idx, constraint) in decl.contracts.iter().enumerate() {
        let before = outcome.diagnostics.len();
        let sides = [&constraint.lhs, &constraint.rhs];
        let geometry = Geometry::of_exprs(&sides, None, &scope, context.functions);
        Inference::new(context, &scope, geometry, &mut outcome.diagnostics)
            .with_types(expr_types)
            .comparison(constraint.op, &constraint.lhs, &constraint.rhs);
        if outcome.diagnostics.len() > before {
            fn_contract_ok[idx] = false;
        }
    }

    let field_label = resolved_field
        .as_ref()
        .map_or_else(|| "fn".to_owned(), |(name, _)| name.clone());

    // Accumulate prior contracts (both equalities and inequalities) as assumptions so contradictory
    // multi-clause preconditions (`x == 1 && x == 2`, `x > 10 && x < 5`) are refuted by certification.
    let (mut prior_texts, mut prior_rels) = (Vec::new(), Vec::new());
    let own_env = ValidityEnvelope { constraints: decl.contracts.clone() };
    for (idx, (constraint, verdict)) in own_env.evaluate(context, &scope).enumerate() {
        if !fn_contract_ok[idx] {
            continue;
        }
        handle_verdict(
            context, decl, &field_label, &scope, constraint, verdict, &prior_texts, &prior_rels,
            emit_obligations, false, outcome,
        );
        if let Some(rel) = lower_fn_constraint(context, &scope, constraint) {
            prior_texts.push(constraint.span.slice(context.source).to_owned());
            prior_rels.push(rel);
        }
    }

    // Statically evaluate applicable inherited `in Field` `regime:` / `assume:` constraints.
    if let Some((fname, fscope)) = &resolved_field {
        let own_texts: BTreeSet<&str> = decl
            .contracts
            .iter()
            .map(|c| c.span.slice(context.source).trim())
            .collect();
        for (constraint, verdict) in fscope.envelope.evaluate(context, &scope) {
            if !all_symbols_in_scope(constraint, &scope)
                || constraint_mentions_any(constraint, &bad_field_params)
                || own_texts.contains(constraint.span.slice(context.source).trim())
            {
                continue;
            }
            handle_verdict(
                context, decl, fname, &scope, constraint, verdict, &prior_texts, &prior_rels,
                emit_obligations, true, outcome,
            );
            if let Some(rel) = lower_fn_constraint(context, &scope, constraint) {
                prior_texts.push(constraint.span.slice(context.source).to_owned());
                prior_rels.push(rel);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_verdict(
    context: Context,
    decl: &FnDecl,
    field_name: &str,
    scope: &Scope,
    constraint: &Constraint,
    verdict: Verdict,
    assump_texts: &[String],
    assump_rels: &[Relation],
    emit_obligations: bool,
    from_field: bool,
    outcome: &mut CheckOutcome,
) {
    let primary_span = if from_field { decl.name.span } else { constraint.span };
    match verdict {
        Verdict::Satisfied | Verdict::Blocked => {}
        Verdict::Violated { reason, lhs_si, rhs_si, margin } => {
            let err = violation_error(context.source, constraint, reason, lhs_si, rhs_si, margin);
            let mut diag = Diagnostic::new(err, primary_span);
            if from_field {
                diag = diag.with_related(constraint.span);
            }
            outcome.diagnostics.push(diag);
        }
        Verdict::Undefined(errs) => {
            for d in errs {
                outcome.diagnostics.push(Diagnostic::new(d.error, primary_span).with_related(d.span));
            }
        }
        Verdict::IllFormed(errs) => {
            if from_field {
                outcome.diagnostics.extend(errs.into_iter().map(|e| e.with_related(decl.name.span)));
            }
        }
        Verdict::Undecided { unknowns } if emit_obligations => {
            if let Some(goal) = lower_fn_constraint(context, scope, constraint) {
                outcome.obligations.push(OracleObligation {
                    system: decl.name.name.clone(),
                    field: field_name.to_owned(),
                    regime: constraint.span.slice(context.source).to_owned(),
                    unknowns,
                    bindings: BTreeMap::new(),
                    equations: assump_texts.to_vec(),
                    goal,
                    assumptions: assump_rels.to_vec(),
                    kind: constraint.kind,
                    span: decl.name.span,
                    regime_span: constraint.span,
                    function: Some(decl.name.name.clone()),
                });
            } else {
                let err = ArcheError::InvalidExpression {
                    expression: constraint.span.slice(context.source).to_owned(),
                    reason: "function contract could not be lowered for verification".to_owned(),
                };
                outcome.diagnostics.push(Diagnostic::new(err, primary_span).with_related(constraint.span));
            }
        }
        Verdict::Undecided { .. } => {}
    }
}

fn lower_fn_constraint(context: Context, scope: &Scope, constraint: &Constraint) -> Option<Relation> {
    let mut reducer = Reducer::new(context, scope);
    let (lhs, rhs) = reduce_constraint(&mut reducer, constraint).ok()?;
    Relation::lower(context.source, &lhs, constraint.op, &rhs).ok()
}

fn constraint_mentions_any(constraint: &Constraint, names: &BTreeSet<&str>) -> bool {
    if names.is_empty() {
        return false;
    }
    let mut symbols = Vec::new();
    collect_symbols(&constraint.lhs, &mut symbols);
    collect_symbols(&constraint.rhs, &mut symbols);
    symbols.iter().any(|(name, _)| names.contains(*name))
}

/// Returns true iff every free symbol in `constraint` is declared in `scope` or is a built-in constant.
pub(crate) fn all_symbols_in_scope(constraint: &Constraint, scope: &Scope) -> bool {
    let mut symbols = Vec::new();
    collect_symbols(&constraint.lhs, &mut symbols);
    collect_symbols(&constraint.rhs, &mut symbols);
    symbols
        .iter()
        .all(|(name, _)| scope.symbols.contains_key(*name) || constants::lookup(name).is_some())
}
