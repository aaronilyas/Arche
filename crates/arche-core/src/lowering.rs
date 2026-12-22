//! Lowering of a checked system to machine form for oracles and simulators.
//! Inputs: `&str` source, `&SystemDecl`, `&ValidityEnvelope`, `&Scope`; outputs: `Result<SystemEquations, Vec<Diagnostic>>`, `OracleObligation`.

use crate::ast::{CmpOp, Constraint, Expr, Param, SystemDecl};
use crate::diagnostic::Diagnostic;
use crate::regime::{
    OracleObligation, ParamDefinition, SystemConstraint, SystemEquations, ValidityEnvelope,
};
use crate::relation::Relation;
use crate::scope::{collect_symbols, Binding, Scope};
use crate::span::Span;

/// Source texts, machine forms, and spans of equations, in the same order.
type Equations = (Vec<String>, Vec<Relation>, Vec<Span>);

/// Lowers the equations, parameter definitions, and all constraints of `system`.
pub fn system_equations(
    source: &str,
    system: &SystemDecl,
    envelope: &ValidityEnvelope,
    scope: &Scope,
) -> Result<SystemEquations, Vec<Diagnostic>> {
    let (equations, relations, equation_spans) = lower_equations(source, system, scope)?;
    let lower_constraint = |constraint: &Constraint| {
        let Constraint { lhs, op, rhs, .. } = constraint;
        Ok(SystemConstraint {
            text: constraint.span.slice(source).to_owned(),
            kind: constraint.kind,
            relation: Relation::lower(source, lhs, *op, rhs)?,
            span: constraint.span,
        })
    };
    let constraints = envelope.constraints.iter().map(lower_constraint);
    Ok(SystemEquations {
        system: system.name.name.clone(),
        field: system.field.name.clone(),
        bindings: scope.known(),
        symbolic: scope.symbolic(),
        equations,
        relations,
        equation_spans,
        constraints: constraints.collect::<Result<_, Vec<Diagnostic>>>()?,
        definitions: lower_definitions(source, system)?,
        span: system.name.span,
    })
}

/// The undecided `constraint` of `system` together with everything an oracle may assume.
pub fn obligation(
    system: &SystemEquations,
    constraint: &SystemConstraint,
    unknowns: Vec<String>,
) -> OracleObligation {
    OracleObligation {
        system: system.system.clone(),
        field: system.field.clone(),
        regime: constraint.text.clone(),
        unknowns,
        bindings: system.bindings.clone(),
        equations: system.equations.clone(),
        goal: constraint.relation.clone(),
        assumptions: system.relations.clone(),
        kind: constraint.kind,
        span: system.span,
        regime_span: constraint.span,
    }
}

fn lower_definitions(
    source: &str,
    system: &SystemDecl,
) -> Result<Vec<ParamDefinition>, Vec<Diagnostic>> {
    let mut definitions = Vec::new();
    for param in &system.params {
        let Some(value) = param.value.as_ref() else {
            continue;
        };
        let mut symbols = Vec::new();
        collect_symbols(value, &mut symbols);
        if !symbols.is_empty() {
            definitions.push(ParamDefinition {
                name: param.name.name.clone(),
                text: definition_text(source, param, value),
                relation: Relation::define(source, &param.name.name, value)?,
            });
        }
    }
    Ok(definitions)
}

fn definition_text(source: &str, param: &Param, value: &Expr) -> String {
    format!("{} = {}", param.name.name, value.span.slice(source))
}

fn lower_equations(
    source: &str,
    system: &SystemDecl,
    scope: &Scope,
) -> Result<Equations, Vec<Diagnostic>> {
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
            texts.push(definition_text(source, param, value));
            relations.push(Relation::define(source, &param.name.name, value)?);
            spans.push(param.span);
        }
    }
    for equation in &system.equations {
        texts.push(equation.span.slice(source).to_owned());
        relations.push(Relation::lower(
            source,
            &equation.lhs,
            CmpOp::Eq,
            &equation.rhs,
        )?);
        spans.push(equation.span);
    }
    Ok((texts, relations, spans))
}
