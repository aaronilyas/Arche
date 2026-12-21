//! Static semantic checker: names, dimensions, and regimes of a parsed program.
//! Inputs: `&str` source, `&Program`; outputs: `CheckOutcome` (sorted `Diagnostic`s and `OracleObligation`s).

use crate::ast::{Constraint, Ident, Item, Program, SystemDecl};
use crate::declarations::{report_duplicates, resolve_fields, Field};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::infer::Inference;
use crate::params::bind_params;
use crate::regime::{OracleObligation, Verdict};
use crate::scope::{collect_symbols, Binding, Scope};
use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The result of checking a program: names, dimensions, and regimes hold statically only if both lists
/// are empty. Whether equations hold numerically is never checked.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckOutcome {
    /// Errors in source order, without duplicates.
    pub diagnostics: Vec<Diagnostic>,
    /// Constraints left undecided, by system and then by constraint in source order.
    pub obligations: Vec<OracleObligation>,
}

/// Checks `program`, which must have been parsed from `source`.
pub fn check(source: &str, program: &Program) -> CheckOutcome {
    let mut outcome = CheckOutcome::default();
    let diagnostics = &mut outcome.diagnostics;
    let names = |select: fn(&Item) -> Option<&Ident>| program.items.iter().filter_map(select);
    report_duplicates("trait", names(trait_name), diagnostics);
    report_duplicates("field", names(field_name), diagnostics);
    report_duplicates("system", names(system_name), diagnostics);

    let fields = resolve_fields(source, program, diagnostics);
    for item in &program.items {
        if let Item::System(system) = item {
            let field = fields.get(system.field.name.as_str());
            check_system(source, system, field, &mut outcome);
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
            Verdict::Violated { reason } => {
                let error = ArcheError::RegimeViolated {
                    regime: constraint.span.slice(source).to_owned(),
                    reason,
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
                let obligation = obligation(source, system, scope, constraint, unknowns);
                outcome.obligations.push(obligation);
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

fn obligation(
    source: &str,
    system: &SystemDecl,
    scope: &Scope,
    constraint: &Constraint,
    unknowns: Vec<String>,
) -> OracleObligation {
    // A valued parameter that is not statically known relates symbolic quantities, like an equation.
    let definitions = system.params.iter().filter_map(|param| {
        let (name, value) = (&param.name.name, param.value.as_ref()?);
        let symbolic = scope.symbols.get(name)?.binding == Binding::Symbolic;
        symbolic.then(|| format!("{name} = {}", value.span.slice(source)))
    });
    let equations = system.equations.iter();
    let equations = equations.map(|e| e.span.slice(source).to_owned());
    OracleObligation {
        system: system.name.name.clone(),
        field: system.field.name.clone(),
        regime: constraint.span.slice(source).to_owned(),
        unknowns,
        bindings: scope.known(),
        equations: definitions.chain(equations).collect(),
        span: system.name.span,
        regime_span: constraint.span,
    }
}

fn unresolved(name: &str, expected: &str) -> ArcheError {
    ArcheError::UnresolvedName {
        name: name.to_owned(),
        expected: expected.to_owned(),
    }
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
