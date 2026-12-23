//! Binding of a system's parameters, in order, into the scope of its field.
//! Inputs: `Context`, `&[Param]`, `&mut Scope` of the field; outputs: the extended `Scope` and pushed `Diagnostic`s.

use crate::ast::{Expr, Param};
use crate::declarations::{redeclaration, report_duplicates};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Evaluation, Halt};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::scope::{collect_symbols, Binding, Scope};
use crate::signature::Context;
use crate::span::Span;
use crate::symbolic::Reducer;
use crate::types::{Typing, ValueType};
use std::collections::BTreeMap;

/// Checks and evaluates `params` in order; each may refer to field quantities and earlier parameters.
pub fn bind_params(
    context: Context,
    params: &[Param],
    scope: &mut Scope,
    diagnostics: &mut Vec<Diagnostic>,
) {
    report_duplicates("quantity", params.iter().map(|p| &p.name), diagnostics);
    // Names of valued parameters that are not evaluated yet.
    let mut pending: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, param) in params.iter().enumerate().rev() {
        pending.insert(&param.name.name, index);
    }
    let first = pending.clone();
    pending.retain(|_, index| params.get(*index).is_some_and(|p| p.value.is_some()));

    for (index, param) in params.iter().enumerate() {
        let name = param.name.name.as_str();
        let checked = check_param(context, param, scope, &pending, diagnostics);
        if first.get(name) == Some(&index) {
            pending.remove(name);
            scope.declare(name, checked.ty, &checked.bindings, checked.span);
        }
    }
}

/// What becomes of a parameter in the scope.
struct Checked {
    ty: Option<ValueType>,
    /// One per component.
    bindings: Vec<Binding>,
    span: Span,
}

fn check_param(
    context: Context,
    param: &Param,
    scope: &Scope,
    pending: &BTreeMap<&str, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Checked {
    let errors_before = diagnostics.len();
    let field_symbol = scope.symbols.get(&param.name.name);
    let field_type = field_symbol.and_then(|symbol| symbol.ty);
    let annotation = param.ty.as_ref();
    let own = annotation.and_then(|ty| ValueType::resolve(context.source, ty, diagnostics));
    if let (Some(symbol), Some(found), Some(annotation)) = (field_symbol, own, annotation) {
        if let Some(expected) = symbol.ty.filter(|expected| *expected != found) {
            let error = redeclaration(&param.name.name, expected, found);
            diagnostics.push(Diagnostic::new(error, annotation.span).with_related(symbol.span));
        }
    }

    let declared = own.or(field_type);
    let geometry = |value| Geometry::of_exprs(&[value], declared, scope, context.functions);
    let inferred = param.value.as_ref().and_then(|value| {
        report_forward_references(value, scope, pending, diagnostics);
        let mut inference = Inference::new(context, scope, geometry(value), diagnostics);
        let inferred = inference.infer(value);
        let expected = Typing::from(declared);
        if expected.unify(inferred).is_none() {
            inference.conflict("=", expected, inferred, value.span);
        }
        // A bare zero for a parameter without any declared dimension is a plain number.
        inferred.settled()
    });

    let bindings = match &param.value {
        _ if diagnostics.len() > errors_before => vec![Binding::Failed],
        None => vec![Binding::Symbolic],
        Some(value) => bind(context, value, geometry(value), scope).unwrap_or_else(|errors| {
            diagnostics.extend(errors);
            vec![Binding::Failed]
        }),
    };
    Checked {
        ty: field_type.or(own).or(inferred),
        bindings,
        span: field_symbol.map_or(param.name.span, |symbol| symbol.span),
    }
}

/// Evaluates every component of `value`, or returns the reasons why it has no value.
fn bind(
    context: Context,
    value: &Expr,
    geometry: Geometry,
    scope: &Scope,
) -> Result<Vec<Binding>, Vec<Diagnostic>> {
    let evaluate = |component: &Expr| {
        let mut evaluation = Evaluation {
            source: context.source,
            scope,
            unknowns: Vec::new(),
        };
        let number = evaluation.eval(component)?;
        Ok(number.map_or(Binding::Symbolic, |number| Binding::Known(number.value)))
    };
    let components = Reducer::new(context, scope).reduce(value, geometry);
    let bindings = components.and_then(|tensor| tensor.items.iter().map(evaluate).collect());
    match bindings {
        Ok(bindings) => Ok(bindings),
        Err(Halt::Invalid(errors)) => Err(errors),
        Err(Halt::Blocked) => Ok(vec![Binding::Failed]),
        Err(Halt::Irreducible) => Ok(vec![Binding::Symbolic]),
    }
}

/// Reports uses of a parameter in its own or an earlier value. If such a name is not visible at all,
/// dimension inference already reports it as unresolved.
fn report_forward_references(
    value: &Expr,
    scope: &Scope,
    pending: &BTreeMap<&str, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut symbols = Vec::new();
    collect_symbols(value, &mut symbols);
    for (name, span) in symbols {
        let visible = scope.symbols.contains_key(name) || !scope.complete;
        if visible && pending.contains_key(name) {
            let error = ArcheError::InvalidExpression {
                expression: name.to_owned(),
                reason: "parameter is used before its value is defined".to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, span));
        }
    }
}
