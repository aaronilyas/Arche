//! Static semantic checker: names, dimensions, regimes, and diagram wiring of a parsed program.
//! Inputs: `&str` source, `&Program`; outputs: `CheckOutcome` (`Diagnostic`s, `OracleObligation`s, `ConservationObligation`s, `DiagramWire`s, `SystemEquations`).

use crate::ast::{
    Counterexample, DeriveStepReport, Ident, Item, Program, ReactionNetworkIR, SpecPropertyIR,
    SystemDecl,
};
use crate::chem_network::check_networks;
use crate::chem_valence::check_molecules;
use crate::constants;
use crate::declarations::{report_duplicates, resolve_fields, resolve_traits, unresolved, Field};
use crate::diagnostic::Diagnostic;
use crate::diagram::{check_diagram, ConservationObligation, DiagramWire};
use crate::error::ArcheError;
use crate::eval::Halt;
use crate::fn_contracts::check_fn_contracts;
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::lowering::{obligation, standalone_obligation, system_equations};
use crate::models::ModelRegistry;
use crate::params::bind_params;
use crate::regime::{violation_error, OracleObligation, SystemEquations, Verdict};
use crate::scope::{collect_symbols, Scope};
use crate::signature::{check_functions, function_name, resolve_functions, Context};
use crate::span::Span;
use crate::spec_check::check_spec_conformance;
use crate::spec_laws::check_spec_laws_and_properties;
use crate::type_defs::resolve_types;
use crate::type_table::TypeTable;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// The result of checking a program: names, dimensions, regimes, and diagrams hold statically only if all
/// lists are empty. Whether equations hold numerically is never checked.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckOutcome {
    pub diagnostics: Vec<Diagnostic>,
    pub obligations: Vec<OracleObligation>,
    pub conservation: Vec<ConservationObligation>,
    #[serde(default)]
    pub diagram_wires: Vec<DiagramWire>,
    #[serde(default)]
    pub system_equations: Vec<SystemEquations>,
    #[serde(default)]
    pub reaction_networks: Vec<ReactionNetworkIR>,
    #[serde(default)]
    pub spec_properties: Vec<SpecPropertyIR>,
    #[serde(default)]
    pub derive_steps: Vec<DeriveStepReport>,
    #[serde(default)]
    pub counterexamples: Vec<Counterexample>,
}

/// Checks `program`, which must have been parsed from `source`. Imports are up to `resolver`.
pub fn check(source: &str, program: &Program) -> CheckOutcome {
    check_with_main_len(source, program, source.len())
}

/// Checks `program` where spans with `start.offset <= main_len` belong to the main file (others are imported).
pub(crate) fn check_with_main_len(source: &str, program: &Program, main_len: usize) -> CheckOutcome {
    check_inner(source, program, None, main_len)
}

/// Checks a combined `spec + candidate` program and runs locked spec conformance checks on the live tables.
pub(crate) fn check_with_specs(
    source: &str,
    combined: &Program,
    spec_prog: &Program,
    cand_prog: &Program,
    main_len: usize,
    fallback_span: Span,
) -> CheckOutcome {
    check_inner(source, combined, Some((spec_prog, cand_prog, fallback_span)), main_len)
}

fn check_inner(
    source: &str,
    program: &Program,
    spec_pair: Option<(&Program, &Program, Span)>,
    main_len: usize,
) -> CheckOutcome {
    let mut outcome = CheckOutcome::default();
    let (mut has_tr, mut has_fi, mut has_sy, mut has_di, mut has_fn, mut has_mo, mut has_ne, mut has_sp, mut has_ty) = (false, false, false, false, false, false, false, false, false);
    for item in &program.items {
        match item {
            Item::Trait(_) => has_tr = true, Item::Field(_) => has_fi = true,
            Item::System(_) => has_sy = true, Item::Diagram(_) => has_di = true,
            Item::Function(_) => has_fn = true, Item::Molecule(_) => has_mo = true,
            Item::Network(_) => has_ne = true, Item::Spec(_) => has_sp = true,
            Item::Struct(_) | Item::Enum(_) => has_ty = true,
            Item::Import(_) | Item::Implements(_) => {}
        }
    }
    let diagnostics = &mut outcome.diagnostics;
    let report_dups = |cat: &str, f: fn(&Item) -> Option<&Ident>, d: &mut Vec<Diagnostic>| {
        report_duplicates(cat, program.items.iter().filter_map(f), d);
    };
    if has_tr { report_dups("trait", |i| match i { Item::Trait(d) => Some(&d.name), _ => None }, diagnostics); }
    if has_fi { report_dups("field", |i| match i { Item::Field(d) => Some(&d.name), _ => None }, diagnostics); }
    if has_sy { report_dups("system", |i| match i { Item::System(d) => Some(&d.name), _ => None }, diagnostics); }
    if has_di { report_dups("diagram", |i| match i { Item::Diagram(d) => Some(&d.name), _ => None }, diagnostics); }
    if has_fn { report_dups("function", function_name, diagnostics); }
    if has_mo { report_dups("molecule", |i| match i { Item::Molecule(d) => Some(&d.name), _ => None }, diagnostics); }
    if has_ne { report_dups("network", |i| match i { Item::Network(d) => Some(&d.name), _ => None }, diagnostics); }
    if has_sp { report_dups("spec", |i| match i { Item::Spec(d) => Some(&d.name), _ => None }, diagnostics); }

    let types = if has_ty { resolve_types(source, program, diagnostics) } else { Default::default() };
    let traits = if has_tr { resolve_traits(source, program, &types, diagnostics) } else { Default::default() };
    let functions = if has_fn { resolve_functions(source, program, &types, diagnostics) } else { Default::default() };
    let molecules = if has_mo { check_molecules(source, program, diagnostics, &mut outcome.obligations) } else { Default::default() };
    let mut expr_types = TypeTable::default();
    let models = if functions.is_empty() {
        ModelRegistry::default()
    } else {
        ModelRegistry::build(source, program, &traits, &types, &functions, &molecules, &mut expr_types)
    };
    if !functions.is_empty() {
        check_functions(source, &functions, &types, &models, program, &mut expr_types, &mut outcome.diagnostics);
        let skip_ensures: BTreeSet<&str> = spec_pair
            .into_iter()
            .flat_map(|(sp, _, _)| sp.items.iter())
            .filter_map(|i| match i { Item::Spec(s) => Some(s.functions.iter().map(|f| f.name.name.as_str())), _ => None })
            .flatten()
            .collect();
        let snap = expr_types.clone();
        let fn_ctx = Context { source, functions: &functions, types: &types, expr_types: &snap, models: &models };
        check_fn_contracts(fn_ctx, program, main_len, &skip_ensures, &mut expr_types, &mut outcome);
    }
    let snapshot = if functions.is_empty() { TypeTable::default() } else { expr_types.clone() };
    let context = Context { source, functions: &functions, types: &types, expr_types: &snapshot, models: &models };
    let fields = if has_fi { resolve_fields(context, program, &traits, &mut outcome.diagnostics) } else { Default::default() };
    let mut diagrams = BTreeSet::new();
    for item in &program.items {
        match item {
            Item::System(system) => check_system(context, system, fields.get(system.field.name.as_str()), &mut outcome),
            Item::Diagram(diagram) => {
                let (balances, wires) = check_diagram(source, diagram, &traits, &mut outcome.diagnostics);
                if diagrams.insert(&diagram.name.name) {
                    outcome.conservation.extend(balances);
                    outcome.diagram_wires.extend(wires);
                }
            }
            Item::Spec(spec) => {
                check_spec_laws_and_properties(context, spec, program, &fields, &traits, spec.name.span, &mut expr_types, &mut outcome);
            }
            _ => {}
        }
    }
    if has_ne { check_networks(context, program, &molecules, &mut outcome); }
    if let Some((spec_prog, cand_prog, fallback)) = spec_pair {
        check_spec_conformance(context, spec_prog, cand_prog, &fields, &traits, fallback, &mut expr_types, &mut outcome);
    }

    if outcome.diagnostics.len() > 1 {
        let offsets = |span: Span| (span.start.offset, span.end.offset);
        outcome.diagnostics.sort_by_cached_key(|d| {
            (offsets(d.span), d.error.code(), d.error.to_string(), d.related.map(offsets))
        });
        outcome.diagnostics.dedup();
    }
    outcome
}

fn check_system(
    context: Context,
    system: &SystemDecl,
    field: Option<&Field>,
    outcome: &mut CheckOutcome,
) {
    let diagnostics = &mut outcome.diagnostics;
    let errors_before = diagnostics.len();
    if field.is_none() {
        let error = unresolved(&system.field.name, "field");
        diagnostics.push(Diagnostic::new(error, system.field.span));
    }
    // An unknown field leaves the default, incomplete scope.
    let mut scope = field.map(|f| f.scope.clone()).unwrap_or_default();
    let mut local_types = TypeTable::default();
    bind_params(context, &system.params, &mut scope, &mut local_types, diagnostics);

    for equation in &system.equations {
        let (lhs, rhs) = (&equation.lhs, &equation.rhs);
        let geometry = Geometry::of_exprs(&[lhs, rhs], None, &scope, context.functions);
        Inference::new(context, &scope, geometry, diagnostics)
            .with_types(&mut local_types)
            .matching("=", lhs, rhs);
    }
    if let Some(field) = field {
        let lowered = match system_equations(context, system, &field.envelope, &scope, &local_types) {
            Ok(lowered) => Some(lowered),
            Err(Halt::Invalid(errors)) => {
                // What is ill-typed cannot be lowered either, but the reason has been reported.
                if diagnostics.len() == errors_before && field.regime_errors.is_empty() {
                    diagnostics.extend(errors);
                }
                None
            }
            Err(Halt::Blocked) => None,
            Err(Halt::Irreducible) => {
                if diagnostics.len() == errors_before && field.regime_errors.is_empty() {
                    let error = ArcheError::InvalidExpression {
                        expression: system.name.name.clone(),
                        reason: "system could not be reduced to scalar equations".to_owned(),
                    };
                    diagnostics.push(Diagnostic::new(error, system.name.span));
                }
                None
            }
        };
        check_regimes(
            context,
            system,
            field,
            &scope,
            lowered.as_ref(),
            errors_before,
            outcome,
        );
        outcome.system_equations.extend(lowered);
    }
}

fn check_regimes(
    context: Context,
    system: &SystemDecl,
    field: &Field,
    scope: &Scope,
    lowered: Option<&SystemEquations>,
    errors_before: usize,
    outcome: &mut CheckOutcome,
) {
    let obs_before = outcome.obligations.len();
    let mut reported = BTreeSet::new();
    for (index, (constraint, verdict)) in field.envelope.evaluate(context, scope).enumerate() {
        if matches!(verdict, Verdict::Satisfied | Verdict::Blocked) {
            continue;
        }
        let mut symbols = Vec::new();
        collect_symbols(&constraint.lhs, &mut symbols);
        collect_symbols(&constraint.rhs, &mut symbols);
        let mut resolved = true;
        if scope.complete {
            for (name, _) in &symbols {
                if scope.symbols.contains_key(*name) || constants::lookup(name).is_some() {
                    continue;
                }
                resolved = false;
                if reported.insert(*name) {
                    let error = unresolved(name, "quantity");
                    let diagnostic = Diagnostic::new(error, system.name.span);
                    outcome.diagnostics.push(diagnostic.with_related(constraint.span));
                }
            }
        }

        let responsible = responsible_span(system, &symbols);
        match verdict {
            Verdict::Satisfied | Verdict::Blocked => {}
            Verdict::Violated { .. } | Verdict::Undefined(_) if field.decided_errors.contains(&index) => {}
            Verdict::Violated { reason, lhs_si, rhs_si, margin } => {
                let error = violation_error(context.source, constraint, reason, lhs_si, rhs_si, margin);
                outcome.diagnostics.push(Diagnostic::new(error, responsible).with_related(constraint.span));
            }
            Verdict::Undefined(errors) => outcome.diagnostics.extend(errors.into_iter().map(|d| Diagnostic::new(d.error, responsible).with_related(d.span))),
            Verdict::IllFormed(errors) => outcome.diagnostics.extend(errors.into_iter().filter(|e| !field.regime_errors.contains(e)).map(|e| e.with_related(responsible))),
            Verdict::Undecided { unknowns } if resolved && outcome.diagnostics.len() == errors_before => {
                if let Some((s, c)) = lowered.and_then(|s| Some((s, s.constraints.get(index)?))) {
                    outcome.obligations.push(obligation(s, c, unknowns));
                } else if let Ok(fallback) = standalone_obligation(context, system, constraint, scope, unknowns) {
                    outcome.obligations.push(fallback);
                } else if outcome.diagnostics.len() == errors_before && field.regime_errors.is_empty() {
                    let error = ArcheError::InvalidExpression {
                        expression: constraint.span.slice(context.source).to_owned(),
                        reason: "regime constraint could not be lowered for verification".to_owned(),
                    };
                    outcome.diagnostics.push(Diagnostic::new(error, responsible).with_related(constraint.span));
                }
            }
            Verdict::Undecided { .. } => {}
        }
    }
    if outcome.diagnostics.len() > errors_before {
        outcome.obligations.truncate(obs_before);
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
