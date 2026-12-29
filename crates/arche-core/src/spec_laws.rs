//! Verification of spec-level `invariant:`/`regime:`/`assume:` laws, `conservation:`, and `property:` orchestration.
//! Inputs: `Context`, `&SpecDecl`, `&Program` (candidate), `&BTreeMap<&str, Field>`, `&Traits`; outputs: domain hints, diagnostics, obligations.

use crate::ast::{ConservationLaw, Constraint, Equation, Item, NetworkReqKind, Program, SpecDecl};
use crate::ast_norm::{net_req_name, norm_expr, spec_err};
use crate::checker::CheckOutcome;
use crate::conservation::CONSERVES;
use crate::constants;
use crate::declarations::{Field, Traits};
use crate::lowering::system_equations;
use crate::params::bind_params;
use crate::regime::{OracleObligation, ValidityEnvelope, Verdict};
use crate::scope::{collect_symbols, Scope};
use crate::signature::Context;
use crate::span::Span;
use crate::spec_ensures::{lower_constraint_rel, unreduced_goal};
use crate::spec_props::check_one_property;
use crate::type_table::TypeTable;
use crate::types::ValueType;
use crate::units::Dimension;
use std::collections::{BTreeMap, BTreeSet};

/// Typechecks `spec.properties`, `spec.laws`, and `spec.conservations`, returning domain sample hints.
#[allow(clippy::too_many_arguments)]
pub fn check_spec_laws_and_properties(
    context: Context,
    spec: &SpecDecl,
    cand_prog: &Program,
    fields: &BTreeMap<&str, Field>,
    traits: &Traits,
    fallback_span: Span,
    expr_types: &mut TypeTable,
    outcome: &mut CheckOutcome,
) -> BTreeMap<String, Vec<f64>> {
    let mut domain_hints: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for prop in &spec.properties {
        if let Some(ir) = check_one_property(context, spec, prop, cand_prog, fallback_span, expr_types, outcome) {
            for d in &ir.domains {
                let mid = 0.5 * (d.lower_si + d.upper_si);
                let q1 = d.lower_si + 0.25 * (d.upper_si - d.lower_si);
                let q3 = d.lower_si + 0.75 * (d.upper_si - d.lower_si);
                domain_hints.insert(d.name.clone(), vec![mid, q1, q3]);
            }
            outcome.spec_properties.push(ir);
        }
    }
    check_spec_conservations(context.source, spec, cand_prog, traits, fallback_span, outcome);
    check_spec_laws(context, spec, cand_prog, fields, fallback_span, outcome);
    domain_hints
}

fn check_spec_conservations(
    source: &str,
    spec: &SpecDecl,
    cand_prog: &Program,
    traits: &Traits,
    fallback_span: Span,
    outcome: &mut CheckOutcome,
) {
    if spec.conservations.is_empty() {
        return;
    }
    let cand_diagrams: BTreeSet<&str> = cand_prog
        .items
        .iter()
        .filter_map(|i| match i { Item::Diagram(d) => Some(d.name.name.as_str()), _ => None })
        .collect();
    let conserved_dims: BTreeSet<Dimension> = outcome
        .conservation
        .iter()
        .filter(|c| cand_diagrams.contains(c.diagram.as_str()))
        .map(|c| c.dimension)
        .collect();
    let conserved_ports: BTreeSet<&str> = outcome
        .conservation
        .iter()
        .filter(|c| cand_diagrams.contains(c.diagram.as_str()))
        .flat_map(|c| c.inflows.iter().chain(&c.outflows))
        .filter_map(|p| p.split('.').nth(1))
        .collect();

    let mut enforced: BTreeSet<&str> = BTreeSet::new();
    if let Some(conserves_quants) = traits.get(CONSERVES) {
        for (ident, ty) in conserves_quants {
            if ty.as_ref().and_then(ValueType::dimension).is_some_and(|d| conserved_dims.contains(&d)) {
                enforced.insert(ident.name.as_str());
            }
        }
    }
    enforced.extend(conserved_ports);
    for item in &cand_prog.items {
        match item {
            Item::System(s) => collect_nontrivial_eq_symbols(source, &s.equations, &mut enforced),
            Item::Network(n) => {
                collect_nontrivial_eq_symbols(source, &n.equations, &mut enforced);
                enforced.extend(n.requires.iter().map(|r| net_req_name(r.kind)));
                if n.requires.iter().any(|r| matches!(r.kind, NetworkReqKind::ElementBalance | NetworkReqKind::ChargeBalance)) {
                    enforced.extend(n.species.iter().map(|sp| sp.name.name.as_str()));
                }
            }
            _ => {}
        }
    }
    for cons in &spec.conservations {
        if let ConservationLaw::Quantity(id) = cons {
            if !enforced.contains(id.name.as_str()) {
                let msg = format!(
                    "conserved quantity `{}` is not enforced by a `: Conserves` diagram or a system/network equation/balance",
                    id.name
                );
                outcome.diagnostics.push(spec_err(&spec.name.name, &id.name, msg, fallback_span).with_related(id.span));
            }
        }
    }
}

fn collect_nontrivial_eq_symbols<'a>(source: &str, eqs: &'a [Equation], out: &mut BTreeSet<&'a str>) {
    for eq in eqs {
        if norm_expr(source, &eq.lhs) == norm_expr(source, &eq.rhs) {
            continue;
        }
        let mut syms = Vec::new();
        collect_symbols(&eq.lhs, &mut syms);
        collect_symbols(&eq.rhs, &mut syms);
        for (name, _) in syms {
            out.insert(name);
        }
    }
}

fn check_spec_laws(
    context: Context,
    spec: &SpecDecl,
    cand_prog: &Program,
    fields: &BTreeMap<&str, Field>,
    fallback_span: Span,
    outcome: &mut CheckOutcome,
) {
    let mut all_laws: Vec<&Constraint> = spec.laws.iter().collect();
    for cons in &spec.conservations {
        if let ConservationLaw::Constraint(c) = cons {
            all_laws.push(c.as_ref());
        }
    }
    if all_laws.is_empty() {
        return;
    }
    let empty_scope = Scope::default();
    let owned: Vec<Constraint> = all_laws.iter().map(|c| (*c).clone()).collect();
    let env = ValidityEnvelope { constraints: owned };
    for (c, verdict) in env.evaluate(context, &empty_scope) {
        if let Verdict::Violated { reason, .. } = verdict {
            let msg = format!("spec law `{}` violated: {reason}", c.span.slice(context.source).trim());
            outcome.diagnostics.push(spec_err(&spec.name.name, "law", msg, fallback_span).with_related(c.span));
        }
    }
    for item in &cand_prog.items {
        let Item::System(sys) = item else { continue };
        let Some(field) = fields.get(sys.field.name.as_str()) else { continue };
        let mut scope = field.scope.clone();
        let mut local_types = TypeTable::default();
        let mut ignored = Vec::new();
        bind_params(context, &sys.params, &mut scope, &mut local_types, &mut ignored);
        let lowered = outcome
            .system_equations
            .iter()
            .find(|se| se.system == sys.name.name)
            .cloned()
            .or_else(|| system_equations(context, sys, &field.envelope, &scope, &local_types).ok());
        for (c, verdict) in env.evaluate(context, &scope) {
            let mut syms = Vec::new();
            collect_symbols(&c.lhs, &mut syms);
            collect_symbols(&c.rhs, &mut syms);
            if !syms.iter().all(|(n, _)| scope.symbols.contains_key(*n) || constants::lookup(n).is_some()) {
                continue;
            }
            match verdict {
                Verdict::Violated { reason, .. } => {
                    let msg = format!("spec law `{}` violated in system `{}`: {reason}", c.span.slice(context.source).trim(), sys.name.name);
                    outcome.diagnostics.push(spec_err(&spec.name.name, &sys.name.name, msg, sys.name.span).with_related(c.span));
                }
                Verdict::Undefined(errs) => {
                    let reason = errs.iter().map(|d| d.error.to_string()).collect::<Vec<_>>().join("; ");
                    let msg = format!("spec law `{}` undefined in system `{}`: {reason}", c.span.slice(context.source).trim(), sys.name.name);
                    outcome.diagnostics.push(spec_err(&spec.name.name, &sys.name.name, msg, sys.name.span).with_related(c.span));
                }
                Verdict::Undecided { unknowns } => {
                    let (mut equations, mut assumptions, bindings) = match &lowered {
                        Some(se) => {
                            let mut eqs = se.equations.clone();
                            let mut rels = se.relations.clone();
                            for sc in &se.constraints {
                                eqs.push(sc.text.clone());
                                rels.push(sc.relation.clone());
                            }
                            (eqs, rels, se.bindings.clone())
                        }
                        None => (Vec::new(), Vec::new(), scope.known()),
                    };
                    let goal = lower_constraint_rel(context, &scope, c).unwrap_or_else(|| {
                        equations.push("<spec law could not be lowered>".to_owned());
                        unreduced_goal("unreduced_law")
                    });
                    assumptions.retain(|r| r != &goal);
                    outcome.obligations.push(OracleObligation {
                        system: sys.name.name.clone(),
                        field: sys.field.name.clone(),
                        regime: c.span.slice(context.source).to_owned(),
                        unknowns,
                        bindings,
                        equations,
                        goal,
                        assumptions,
                        kind: c.kind,
                        span: sys.name.span,
                        regime_span: c.span,
                        function: None,
                        derive_step: None,
                        body_definitions: Vec::new(),
                        diff_vars: std::collections::BTreeMap::new(),
                    });
                }
                _ => {}
            }
        }
    }
}
