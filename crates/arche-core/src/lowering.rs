//! Lowering of a checked system to machine form for oracles and simulators.
//! Inputs: `Context`, `&SystemDecl`, `&ValidityEnvelope`, `&Scope`; outputs: `Outcome<SystemEquations>`, `OracleObligation`.

use crate::algebra::Outcome;
use crate::ast::{CmpOp, Constraint, Equation, Expr, Ident, Param, SystemDecl};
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
use crate::type_table::TypeTable;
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
    local_types: &'a TypeTable,
) -> Outcome<SystemEquations> {
    lower_equations_block(
        context,
        &system.name,
        &system.field.name,
        &system.params,
        &system.equations,
        &envelope.constraints,
        scope,
        local_types,
    )
}

/// Lowers the `params:` definitions and `eq:` clauses of a chemistry `network`.
pub fn network_equations<'a>(
    context: Context<'a>,
    name: &'a Ident,
    params: &'a [Param],
    equations: &'a [Equation],
    scope: &'a Scope,
    local_types: &'a TypeTable,
) -> Outcome<SystemEquations> {
    lower_equations_block(context, name, "chemistry", params, equations, &[], scope, local_types)
}

#[allow(clippy::too_many_arguments)]
fn lower_equations_block<'a>(
    context: Context<'a>,
    name: &'a Ident,
    field: &str,
    params: &'a [Param],
    eq_list: &'a [Equation],
    raw_constraints: &'a [Constraint],
    scope: &'a Scope,
    local_types: &'a TypeTable,
) -> Outcome<SystemEquations> {
    let source = context.source;
    let mut reducer = Reducer::new(context, scope).with_types(local_types);
    let (mut equations, definitions) = lower_params(params, &mut reducer)?;
    for equation in eq_list {
        let sides = [&equation.lhs, &equation.rhs];
        let geometry = Geometry::of_exprs(&sides, None, scope, context.functions);
        let text = equation.span.slice(source);
        if reducer.can_bypass(&equation.lhs, geometry) && reducer.can_bypass(&equation.rhs, geometry) {
            let relation = lower(source, &equation.lhs, CmpOp::Eq, &equation.rhs)?;
            equations.push(text.to_owned(), relation, equation.span);
            continue;
        }
        let lhs = reducer.reduce(&equation.lhs, geometry)?;
        let rhs = reducer.reduce(&equation.rhs, geometry)?;
        // A reported mismatch can leave a side without counterparts.
        let texts = component_texts(text, lhs.shape);
        for ((lhs, rhs), text) in lhs.items.iter().zip(&rhs.items).zip(texts) {
            let relation = lower(source, lhs, CmpOp::Eq, rhs)?;
            equations.push(text, relation, equation.span);
        }
    }

    let mut constraints = Vec::with_capacity(raw_constraints.len());
    for constraint in raw_constraints {
        let sides = [&constraint.lhs, &constraint.rhs];
        let geometry = Geometry::of_exprs(&sides, None, scope, context.functions);
        let relation = if reducer.can_bypass(&constraint.lhs, geometry)
            && reducer.can_bypass(&constraint.rhs, geometry)
        {
            lower(source, &constraint.lhs, constraint.op, &constraint.rhs)?
        } else {
            let (lhs, rhs) = reduce_constraint(&mut reducer, constraint)?;
            lower(source, &lhs, constraint.op, &rhs)?
        };
        constraints.push(SystemConstraint {
            text: constraint.span.slice(source).to_owned(),
            kind: constraint.kind,
            relation,
            span: constraint.span,
        });
    }
    let mut symbolic = scope.symbolic();
    for (name, dimension) in reducer.opaque {
        symbolic.entry(name).or_insert(dimension);
    }
    Ok(SystemEquations {
        system: name.name.clone(),
        field: field.to_owned(),
        bindings: scope.known(),
        symbolic,
        equations: equations.texts,
        relations: equations.relations,
        equation_spans: equations.spans,
        constraints,
        definitions,
        span: name.span,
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
        let mut components = reducer.reduce(expr, geometry)?.items.into_iter();
        components.next().ok_or(Halt::Irreducible)
    };
    Ok((side(&constraint.lhs)?, side(&constraint.rhs)?))
}

/// Lowers one undecided constraint on its own when the full system could not be lowered, so that an
/// obligation is never silently dropped into `Status::Verified`.
pub fn standalone_obligation<'a>(
    context: Context<'a>,
    system: &'a SystemDecl,
    constraint: &'a Constraint,
    scope: &'a Scope,
    unknowns: Vec<String>,
) -> Outcome<OracleObligation> {
    let mut reducer = Reducer::new(context, scope);
    let (lhs, rhs) = reduce_constraint(&mut reducer, constraint)?;
    let goal = lower(context.source, &lhs, constraint.op, &rhs)?;
    Ok(OracleObligation {
        system: system.name.name.clone(),
        field: system.field.name.clone(),
        regime: constraint.span.slice(context.source).to_owned(),
        unknowns,
        bindings: scope.known(),
        equations: Vec::new(),
        goal,
        assumptions: Vec::new(),
        kind: constraint.kind,
        span: system.name.span,
        regime_span: constraint.span,
        function: None,
        derive_step: None,
        body_definitions: Vec::new(),
        diff_vars: std::collections::BTreeMap::new(),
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
        function: None,
        derive_step: None,
        body_definitions: Vec::new(),
        diff_vars: std::collections::BTreeMap::new(),
    }
}

/// Lowers valued parameters: those that are not statically known relate symbolic quantities, like
/// equations, and those that mention quantities are definitions.
fn lower_params<'a>(
    params: &'a [Param],
    reducer: &mut Reducer<'a>,
) -> Outcome<(Equations, Vec<ParamDefinition>)> {
    let Context { source, functions, .. } = reducer.context;
    let mut equations = Equations::default();
    let mut definitions = Vec::new();
    for param in params {
        let Some(value) = param.value.as_ref() else {
            continue;
        };
        let name = param.name.name.as_str();
        let ty = reducer.scope.symbols.get(name).and_then(|s| s.ty.as_ref());
        let geometry = Geometry::of_exprs(&[value], ty, reducer.scope, functions);
        let is_complex = matches!(ty, Some(ValueType::Complex(_)));
        let shape = ty.map_or(Shape::Scalar, ValueType::shape);
        let text = format!("{name} = {}", value.span.slice(source));
        if !is_complex && shape == Shape::Scalar && reducer.can_bypass(value, geometry) {
            let relation = Relation::define(source, name, value).map_err(Halt::Invalid)?;
            if reducer.scope.symbols.get(name).is_some_and(|s| s.binding == Binding::Symbolic) {
                equations.push(text.clone(), relation.clone(), param.span);
            }
            let mut symbols = Vec::new();
            collect_symbols(value, &mut symbols);
            if !symbols.is_empty() {
                definitions.push(ParamDefinition { name: name.to_owned(), text, relation });
            }
            continue;
        }
        let texts = if is_complex {
            vec![format!("{text} // .re"), format!("{text} // .im")]
        } else {
            component_texts(&text, shape)
        };
        let components = reducer.reduce(value, geometry)?.items;
        let names = if is_complex {
            vec![format!("{name}.re"), format!("{name}.im")]
        } else {
            shape.component_names(name)
        };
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

/// `text` itself if it is about a scalar, or else once per component matching `Scope` names:
/// `F = m * a // .x`, `M = A * B // [0][1]`.
fn component_texts(text: &str, shape: Shape) -> Vec<String> {
    if shape == Shape::Scalar {
        return vec![text.to_owned()];
    }
    shape
        .component_names("")
        .into_iter()
        .map(|suffix| format!("{text} // {suffix}"))
        .collect()
}

fn lower(source: &str, lhs: &Expr, op: CmpOp, rhs: &Expr) -> Outcome<Relation> {
    let invalid: fn(Vec<Diagnostic>) -> Halt = Halt::Invalid;
    Relation::lower(source, lhs, op, rhs).map_err(invalid)
}
