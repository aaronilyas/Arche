//! Lowering of a checked system to machine form for oracles and simulators.
//! Inputs: `Context`, `&SystemDecl`, `&ValidityEnvelope`, `&Scope`; outputs: `Outcome<SystemEquations>`, `OracleObligation`.

use crate::algebra::Outcome;
use crate::ast::{CmpOp, Constraint, Expr, SystemDecl};
use crate::diagnostic::Diagnostic;
use crate::eval::Halt;
use crate::geometry::Geometry;
use crate::regime::{
    OracleObligation, ParamDefinition, SystemConstraint, SystemEquations, ValidityEnvelope,
};
use crate::relation::Relation;
use crate::scope::{collect_symbols, Binding, Scope};
use crate::signature::Context;
use crate::span::Span;
use crate::symbolic::Reducer;
use crate::types::{Shape, ValueType};

/// Source texts, machine forms, and spans of equations, in the same order.
#[derive(Default)]
struct Equations {
    texts: Vec<String>,
    relations: Vec<Relation>,
    spans: Vec<Span>,
}

impl Equations {
    fn push(&mut self, text: String, relation: Relation, span: Span) {
        self.texts.push(text);
        self.relations.push(relation);
        self.spans.push(span);
    }
}

/// Lowers the equations, parameter definitions, and all constraints of `system`, by component where they
/// are about vectors or matrices.
pub fn system_equations<'a>(
    context: Context<'a>,
    system: &'a SystemDecl,
    envelope: &'a ValidityEnvelope,
    scope: &'a Scope,
) -> Outcome<SystemEquations> {
    let source = context.source;
    let mut reducer = Reducer::new(context, scope);
    let (mut equations, definitions) = lower_params(system, &mut reducer)?;
    for equation in &system.equations {
        let sides = [&equation.lhs, &equation.rhs];
        let geometry = Geometry::of_exprs(&sides, None, scope, context.functions);
        let lhs = reducer.reduce(&equation.lhs, geometry)?;
        let rhs = reducer.reduce(&equation.rhs, geometry)?;
        let text = equation.span.slice(source);
        // A reported mismatch can leave a side without counterparts.
        let texts = component_texts(text, lhs.len());
        for ((lhs, rhs), text) in lhs.iter().zip(&rhs).zip(texts) {
            let relation = lower(source, lhs, CmpOp::Eq, rhs)?;
            equations.push(text, relation, equation.span);
        }
    }

    let mut constraints = Vec::with_capacity(envelope.constraints.len());
    for constraint in &envelope.constraints {
        let (lhs, rhs) = reduce_constraint(&mut reducer, constraint)?;
        constraints.push(SystemConstraint {
            text: constraint.span.slice(source).to_owned(),
            kind: constraint.kind,
            relation: lower(source, &lhs, constraint.op, &rhs)?,
            span: constraint.span,
        });
    }
    let mut symbolic = scope.symbolic();
    for (name, dimension) in reducer.opaque {
        symbolic.entry(name).or_insert(dimension);
    }
    Ok(SystemEquations {
        system: system.name.name.clone(),
        field: system.field.name.clone(),
        bindings: scope.known(),
        symbolic,
        equations: equations.texts,
        relations: equations.relations,
        equation_spans: equations.spans,
        constraints,
        definitions,
        span: system.name.span,
    })
}

/// Reduces both sides of a comparison, which are scalars or conditions.
pub fn reduce_constraint<'a>(
    reducer: &mut Reducer<'a>,
    constraint: &'a Constraint,
) -> Outcome<(Expr, Expr)> {
    let sides = [&constraint.lhs, &constraint.rhs];
    let functions = reducer.context.functions;
    let geometry = Geometry::of_exprs(&sides, None, reducer.scope, functions);
    let mut side = |expr| {
        let mut components = reducer.reduce(expr, geometry)?.into_iter();
        // Only comparisons already reported as mismatched have sides without a single component.
        components.next().ok_or(Halt::Blocked)
    };
    Ok((side(&constraint.lhs)?, side(&constraint.rhs)?))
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

/// Lowers valued parameters: those that are not statically known relate symbolic quantities, like
/// equations, and those that mention quantities are definitions.
fn lower_params<'a>(
    system: &'a SystemDecl,
    reducer: &mut Reducer<'a>,
) -> Outcome<(Equations, Vec<ParamDefinition>)> {
    let Context { source, functions } = reducer.context;
    let mut equations = Equations::default();
    let mut definitions = Vec::new();
    for param in &system.params {
        let Some(value) = param.value.as_ref() else {
            continue;
        };
        let name = param.name.name.as_str();
        let ty = reducer.scope.symbols.get(name).and_then(|s| s.ty);
        let geometry = Geometry::of_exprs(&[value], ty, reducer.scope, functions);
        let shape = ty.map_or(Shape::Scalar, ValueType::shape);
        let text = format!("{name} = {}", value.span.slice(source));
        let texts = component_texts(&text, shape.size());
        let components = reducer.reduce(value, geometry)?;
        let names = shape.component_names(name);
        for ((name, value), text) in names.into_iter().zip(&components).zip(texts) {
            let relation = Relation::define(source, &name, value).map_err(Halt::Invalid)?;
            let symbol = reducer.scope.symbols.get(&name);
            if symbol.is_some_and(|symbol| symbol.binding == Binding::Symbolic) {
                equations.push(text.clone(), relation.clone(), param.span);
            }
            let mut symbols = Vec::new();
            collect_symbols(value, &mut symbols);
            if !symbols.is_empty() {
                definitions.push(ParamDefinition {
                    name,
                    text,
                    relation,
                });
            }
        }
    }
    Ok((equations, definitions))
}

/// `text` itself if it is about a scalar, or else once per component: `F = m * a // .x`.
fn component_texts(text: &str, count: usize) -> Vec<String> {
    if count == 1 {
        return vec![text.to_owned()];
    }
    let suffixes = Shape::Vector(count).component_names("");
    let texts = suffixes.iter().map(|suffix| format!("{text} // {suffix}"));
    texts.collect()
}

fn lower(source: &str, lhs: &Expr, op: CmpOp, rhs: &Expr) -> Outcome<Relation> {
    let invalid: fn(Vec<Diagnostic>) -> Halt = Halt::Invalid;
    Relation::lower(source, lhs, op, rhs).map_err(invalid)
}
