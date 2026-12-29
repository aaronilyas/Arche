//! Binding of a system's parameters, in order, into the scope of its field.
//! Inputs: `Context`, `&[Param]`, `&mut Scope` of the field; outputs: the extended `Scope` and pushed `Diagnostic`s.

use crate::algebra::{Outcome, Value};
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
use crate::type_table::TypeTable;
use crate::types::{Typing, ValueType};
use std::collections::BTreeMap;

/// Checks and evaluates `params` in order; each may refer to field quantities and earlier parameters.
pub fn bind_params(
    context: Context,
    params: &[Param],
    scope: &mut Scope,
    local_types: &mut TypeTable,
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
        let checked = check_param(context, param, scope, &pending, local_types, diagnostics);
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
    local_types: &mut TypeTable,
    diagnostics: &mut Vec<Diagnostic>,
) -> Checked {
    let errors_before = diagnostics.len();
    let field_symbol = scope.symbols.get(&param.name.name);
    let field_type = field_symbol.and_then(|symbol| symbol.ty.clone());
    let annotation = param.ty.as_ref();
    let own = annotation
        .and_then(|ty| ValueType::resolve(context.source, ty, context.types, diagnostics));
    if let (Some(symbol), Some(found), Some(annotation)) = (field_symbol, &own, annotation) {
        if let Some(expected) = symbol.ty.as_ref().filter(|expected| *expected != found) {
            let error = redeclaration(&param.name.name, expected, found);
            diagnostics.push(Diagnostic::new(error, annotation.span).with_related(symbol.span));
        }
    }

    let declared = own.as_ref().or(field_type.as_ref());
    let geom = param
        .value
        .as_ref()
        .map(|value| Geometry::of_exprs(&[value], declared, scope, context.functions));
    let inferred = param.value.as_ref().zip(geom).and_then(|(value, g)| {
        report_forward_references(value, scope, pending, diagnostics);
        let mut inference = Inference::new(context, scope, g, diagnostics)
            .with_types(local_types);
        let expected = Typing::from(declared);
        let inferred = inference.infer_expected(value, Some(&expected));
        if expected.unify(&inferred).is_none() {
            inference.conflict("=", &expected, &inferred, value.span);
        } else if let Some(vt) = declared.cloned().or_else(|| inferred.settled()) {
            inference.concretize(value, &vt);
        }
        // A bare zero for a parameter without any declared dimension is a plain number.
        inferred.settled()
    });

    let bindings = match (&param.value, geom) {
        _ if diagnostics.len() > errors_before => vec![Binding::Failed],
        (Some(value), Some(g)) => bind(context, value, g, scope, local_types).unwrap_or_else(|errors| {
            diagnostics.extend(errors);
            vec![Binding::Failed]
        }),
        _ => vec![Binding::Symbolic],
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
    local_types: &TypeTable,
) -> Result<Vec<Binding>, Vec<Diagnostic>> {
    let evaluate = |component: &Expr| -> Outcome<Binding> {
        let mut evaluation = Evaluation {
            source: context.source,
            scope,
            unknowns: Vec::new(),
        };
        let number = evaluation.eval(component)?;
        Ok(number.map_or(Binding::Symbolic, |number| Binding::Known(number.value)))
    };
    let mut reducer = Reducer::new(context, scope).with_types(local_types);
    let bindings = if reducer.can_bypass(value, geometry) {
        evaluate(value).map(|b| vec![b])
    } else {
        reducer.reduce_value(value, geometry).and_then(|val| match val {
            Value::Int(n) => Ok(vec![Binding::KnownInt(n)]),
            Value::Rat(r) => Ok(vec![Binding::KnownRat(r)]),
            Value::Bool(b) => Ok(vec![Binding::Known(f64::from(u8::from(b)))]),
            Value::Complex(re, im) => match (evaluate(&re)?, evaluate(&im)?) {
                (Binding::Known(r), Binding::Known(i)) => Ok(vec![Binding::KnownComplex(r, i)]),
                (r, i) => Ok(vec![Binding::Symbolic, r, i]),
            },
            Value::Tensor(tensor) => tensor.items.iter().map(evaluate).collect(),
            _ => Err(Halt::Irreducible),
        })
    };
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
