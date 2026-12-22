//! Static semantic checker: names, dimensions, regimes, and diagram wiring of a parsed program.
//! Inputs: `&str` source, `&Program`; outputs: `CheckOutcome` (sorted `Diagnostic`s, `OracleObligation`s, `ConservationObligation`s, `SystemEquations`).

use crate::ast::{CmpOp, Constraint, ConstraintKind, Ident, Item, Program, SystemDecl};
use crate::declarations::{report_duplicates, resolve_fields, resolve_traits, unresolved, Field};
use crate::diagnostic::Diagnostic;
use crate::diagram::{check_diagram, ConservationObligation};
use crate::error::ArcheError;
use crate::infer::Inference;
use crate::params::bind_params;
use crate::regime::{OracleObligation, SystemEquations, Verdict};
use crate::relation::Relation;
use crate::scope::{collect_symbols, Binding, Scope};
use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The result of checking a program: names, dimensions, regimes, and diagrams hold statically only if all
/// lists are empty. Whether equations hold numerically is never checked.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckOutcome {
    /// Errors in source order, without duplicates.
    pub diagnostics: Vec<Diagnostic>,
    /// Constraints left undecided, by system and then by constraint in source order.
    pub obligations: Vec<OracleObligation>,
    /// Balances claimed by diagram nodes, by diagram, node, and conserved quantity in source order.
    pub conservation: Vec<ConservationObligation>,
    /// Lowered equations of each system with `eq:` clauses, for numerical/symbolic consistency checking.
    #[serde(default)]
    pub system_equations: Vec<SystemEquations>,
}

/// Checks `program`, which must have been parsed from `source`.
pub fn check(source: &str, program: &Program) -> CheckOutcome {
    let mut outcome = CheckOutcome::default();
    let diagnostics = &mut outcome.diagnostics;
    let names = |select: fn(&Item) -> Option<&Ident>| program.items.iter().filter_map(select);
    report_duplicates("trait", names(trait_name), diagnostics);
    report_duplicates("field", names(field_name), diagnostics);
    report_duplicates("system", names(system_name), diagnostics);
    report_duplicates("diagram", names(diagram_name), diagnostics);

    let traits = resolve_traits(source, program, diagnostics);
    let fields = resolve_fields(source, program, &traits, diagnostics);
    let mut diagrams = BTreeSet::new();
    for item in &program.items {
        match item {
            Item::System(system) => {
                let field = fields.get(system.field.name.as_str());
                check_system(source, system, field, &mut outcome);
            }
            Item::Diagram(diagram) => {
                let balances = check_diagram(source, diagram, &traits, &mut outcome.diagnostics);
                // Balances refer to a diagram by name, so only its first definition contributes any.
                if diagrams.insert(&diagram.name.name) {
                    outcome.conservation.extend(balances);
                }
            }
            Item::Trait(_) | Item::Field(_) => {}
        }
    }

    // The key determines the whole diagnostic, so equal ones end up adjacent.
    let offsets = |span: Span| (span.start.offset, span.end.offset);
    outcome.diagnostics.sort_by_cached_key(|d| {
        let related = d.related.map(offsets);
        (
            offsets(d.span),
            d.error.code(),
            d.error.to_string(),
            related,
        )
    });
    outcome.diagnostics.dedup();
    outcome
}

fn check_system(
    source: &str,
    system: &SystemDecl,
    field: Option<&Field>,
    outcome: &mut CheckOutcome,
) {
    let diagnostics = &mut outcome.diagnostics;
    if field.is_none() {
        let error = unresolved(&system.field.name, "field");
        diagnostics.push(Diagnostic::new(error, system.field.span));
    }
    // An unknown field leaves the default, incomplete scope.
    let mut scope = field.map(|f| f.scope.clone()).unwrap_or_default();
    bind_params(source, &system.params, &mut scope, diagnostics);

    for equation in &system.equations {
        Inference {
            source,
            scope: &scope,
            report_undeclared: scope.complete,
            diagnostics,
        }
        .matching("=", &equation.lhs, &equation.rhs);
    }
    if let Some(field) = field {
        check_regimes(source, system, field, &scope, outcome);
        if !system.equations.is_empty() {
            if let Ok((equations, relations, equation_spans)) =
                lower_system_equations(source, system, &scope)
            {
                outcome.system_equations.push(SystemEquations {
                    system: system.name.name.clone(),
                    field: system.field.name.clone(),
                    bindings: scope.known(),
                    equations,
                    relations,
                    equation_spans,
                    span: system.name.span,
                });
            }
        }
    }
}

fn check_regimes(
    source: &str,
    system: &SystemDecl,
    field: &Field,
    scope: &Scope,
    outcome: &mut CheckOutcome,
) {
    let diagnostics = &mut outcome.diagnostics;
    let mut reported = BTreeSet::new();
    for (constraint, verdict) in field.envelope.evaluate(source, scope) {
        let mut symbols = Vec::new();
        collect_symbols(&constraint.lhs, &mut symbols);
        collect_symbols(&constraint.rhs, &mut symbols);
        let mut resolved = true;
        if scope.complete {
            for (name, _) in &symbols {
                if scope.symbols.contains_key(*name) {
                    continue;
                }
                resolved = false;
                if reported.insert(*name) {
                    let error = unresolved(name, "quantity");
                    let diagnostic = Diagnostic::new(error, system.name.span);
                    diagnostics.push(diagnostic.with_related(constraint.span));
                }
            }
        }

        let responsible = responsible_span(system, &symbols);
        match verdict {
            Verdict::Satisfied | Verdict::Blocked => {}
            Verdict::Violated {
                reason,
                lhs_si,
                rhs_si,
                margin,
            } => {
                let text = constraint.span.slice(source).to_owned();
                let error = match constraint.kind {
                    ConstraintKind::Regime => ArcheError::RegimeViolated {
                        regime: text,
                        reason,
                        lhs_si,
                        rhs_si,
                        margin,
                    },
                    ConstraintKind::Assumption => ArcheError::IdealizationViolated {
                        assumption: text,
                        reason,
                        lhs_si,
                        rhs_si,
                        margin,
                    },
                };
                diagnostics.push(Diagnostic::new(error, responsible).with_related(constraint.span));
            }
            Verdict::Undefined(errors) => diagnostics.extend(errors.into_iter().map(|d| {
                // The regime is only undefined for this system's values, so point there.
                Diagnostic::new(d.error, responsible).with_related(d.span)
            })),
            Verdict::IllFormed(errors) => {
                let caused_here = errors
                    .into_iter()
                    .filter(|error| !field.regime_errors.contains(error))
                    .map(|error| error.with_related(responsible));
                diagnostics.extend(caused_here);
            }
            Verdict::Undecided { unknowns } if resolved => {
                match obligation(source, system, scope, constraint, unknowns) {
                    Ok(obligation) => outcome.obligations.push(obligation),
                    // Errors in units, which inference has reported too; repeated ones are dropped.
                    Err(errors) => diagnostics.extend(errors),
                }
            }
            Verdict::Undecided { .. } => {}
        }
    }
}

/// The first parameter mentioned in a constraint, preferring those with a value, or else the system's name.
fn responsible_span(system: &SystemDecl, symbols: &[(&str, Span)]) -> Span {
    let mentioned = |needs_value: bool| {
        symbols.iter().find_map(|(name, _)| {
            let param = system.params.iter().find(|p| p.name.name == *name)?;
            (param.value.is_some() || !needs_value).then_some(param.span)
        })
    };
    mentioned(true)
        .or_else(|| mentioned(false))
        .unwrap_or(system.name.span)
}

fn lower_system_equations(
    source: &str,
    system: &SystemDecl,
    scope: &Scope,
) -> Result<(Vec<String>, Vec<Relation>, Vec<Span>), Vec<Diagnostic>> {
    let mut texts = Vec::new();
    let mut relations = Vec::new();
    let mut spans = Vec::new();
    // A valued parameter that is not statically known relates symbolic quantities, like an equation.
    for param in &system.params {
        let Some(value) = param.value.as_ref() else {
            continue;
        };
        let is_symbolic = scope
            .symbols
            .get(&param.name.name)
            .is_some_and(|s| s.binding == Binding::Symbolic);
        if is_symbolic {
            texts.push(format!("{} = {}", param.name.name, value.span.slice(source)));
            relations.push(Relation::define(source, &param.name.name, value)?);
            spans.push(param.span);
        }
    }
    for equation in &system.equations {
        texts.push(equation.span.slice(source).to_owned());
        relations.push(Relation::lower(source, &equation.lhs, CmpOp::Eq, &equation.rhs)?);
        spans.push(equation.span);
    }
    Ok((texts, relations, spans))
}

fn obligation(
    source: &str,
    system: &SystemDecl,
    scope: &Scope,
    constraint: &Constraint,
    unknowns: Vec<String>,
) -> Result<OracleObligation, Vec<Diagnostic>> {
    let (equations, assumptions, _) = lower_system_equations(source, system, scope)?;
    let Constraint { lhs, op, rhs, .. } = constraint;
    Ok(OracleObligation {
        system: system.name.name.clone(),
        field: system.field.name.clone(),
        regime: constraint.span.slice(source).to_owned(),
        unknowns,
        bindings: scope.known(),
        equations,
        goal: Relation::lower(source, lhs, *op, rhs)?,
        assumptions,
        kind: constraint.kind,
        span: system.name.span,
        regime_span: constraint.span,
    })
}

fn trait_name(item: &Item) -> Option<&Ident> {
    match item {
        Item::Trait(decl) => Some(&decl.name),
        _ => None,
    }
}

fn field_name(item: &Item) -> Option<&Ident> {
    match item {
        Item::Field(decl) => Some(&decl.name),
        _ => None,
    }
}

fn system_name(item: &Item) -> Option<&Ident> {
    match item {
        Item::System(decl) => Some(&decl.name),
        _ => None,
    }
}

fn diagram_name(item: &Item) -> Option<&Ident> {
    match item {
        Item::Diagram(decl) => Some(&decl.name),
        _ => None,
    }
}
