//! Binding of a system's parameters, in order, into the scope of its field.
//! Inputs: `&str` source, `&[Param]`, `&mut Scope` of the field; outputs: the extended `Scope` and pushed `Diagnostic`s.

use crate::ast::{Expr, Param};
use crate::declarations::{redeclaration, report_duplicates, unit_dimension};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Evaluation, Halt};
use crate::infer::Inference;
use crate::scope::{collect_symbols, Binding, Scope, Symbol};
use crate::units::Dimension;
use std::collections::BTreeMap;

/// Checks and evaluates `params` in order; each may refer to field quantities and earlier parameters.
pub fn bind_params(
    source: &str,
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
        let symbol = check_param(source, param, scope, &pending, diagnostics);
        if first.get(name) == Some(&index) {
            pending.remove(name);
            scope.symbols.insert(name.to_owned(), symbol);
        }
    }
}

fn check_param(
    source: &str,
    param: &Param,
    scope: &Scope,
    pending: &BTreeMap<&str, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Symbol {
    let errors_before = diagnostics.len();
    let field_symbol = scope.symbols.get(&param.name.name);
    let unit = param.unit.as_ref();
    let own = unit.and_then(|unit| unit_dimension(source, unit, diagnostics));
    if let (Some(symbol), Some(found), Some(unit)) = (field_symbol, own, unit) {
        if let Some(expected) = symbol.dimension.filter(|expected| *expected != found) {
            let error = redeclaration(&param.name.name, expected, found);
            diagnostics.push(Diagnostic::new(error, unit.span).with_related(symbol.span));
        }
    }

    let declared = own.or(field_symbol.and_then(|symbol| symbol.dimension));
    let inferred = param.value.as_ref().and_then(|value| {
        report_forward_references(value, scope, pending, diagnostics);
        let mut inference = Inference {
            source,
            scope,
            report_undeclared: scope.complete,
            diagnostics,
        };
        let inferred = inference.infer(value);
        if let (Some(expected), Some(found)) = (declared, inferred) {
            if expected != found {
                inference.mismatch("=", expected, found, value.span);
            }
        }
        inferred
    });

    let mut evaluation = Evaluation {
        source,
        scope,
        unknowns: Vec::new(),
    };
    let binding = match &param.value {
        _ if diagnostics.len() > errors_before => Binding::Failed,
        None => Binding::Symbolic,
        Some(value) => match evaluation.eval(value) {
            Ok(Some(number)) => Binding::Known(number.value),
            Ok(None) => Binding::Symbolic,
            Err(Halt::Blocked) => Binding::Failed,
            Err(Halt::Invalid(errors)) => {
                diagnostics.extend(errors);
                Binding::Failed
            }
        },
    };
    // A bare zero for a parameter without any declared dimension is a plain number.
    let number = matches!(binding, Binding::Known(_)).then_some(Dimension::DIMENSIONLESS);
    Symbol {
        dimension: field_symbol
            .and_then(|symbol| symbol.dimension)
            .or(own)
            .or(inferred)
            .or(number),
        binding,
        span: field_symbol.map_or(param.name.span, |symbol| symbol.span),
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
