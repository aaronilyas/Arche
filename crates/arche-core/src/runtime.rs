//! Execution of verified functions: checks the inputs against the signature, runs the body, tags the result.
//! Inputs: `&str` source, entry name, `RuntimeValue`s by parameter name, search roots; output: `RunOutcome`.

use crate::algebra::{Tensor, Value};
use crate::checker::check;
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::Halt;
use crate::interp::Interpreter;
use crate::numeric::Numeric;
use crate::resolver::{resolve, Resolved};
use crate::runtime_value::RuntimeValue;
use crate::signature::{resolve_functions, Context, Signature};
use crate::span::{Position, Span};
use crate::types::{Shape, Typing, ValueType};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// The result of a run: a value if and only if there are no diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunOutcome {
    /// In SI base units, with the dimension declared by the function.
    pub value: Option<RuntimeValue>,
    /// Errors of verification, of the inputs, or at run time, of which there is only one.
    pub diagnostics: Vec<Diagnostic>,
}

impl RunOutcome {
    /// A run that failed before the program was looked at, e.g. because of unreadable inputs.
    pub fn failed(errors: Vec<ArcheError>) -> Self {
        let start = Position::START;
        let at_start = |error| Diagnostic::new(error, Span { start, end: start });
        Self {
            value: None,
            diagnostics: errors.into_iter().map(at_start).collect(),
        }
    }
}

/// Verifies `source` with its imports and calls its function `entry` with `inputs`.
///
/// Nothing runs unless the whole program is free of errors and there is exactly one input of the right shape
/// and dimension per parameter. Loops are bounded and functions cannot recurse, and a run is given up after
/// ten million steps, so that every run ends.
pub fn run_function(
    source: &str,
    entry: &str,
    inputs: &BTreeMap<String, RuntimeValue>,
    search_paths: &[PathBuf],
) -> RunOutcome {
    let resolved = resolve(source, None, search_paths);
    match execute(&resolved, entry, inputs) {
        Ok(value) => RunOutcome {
            value: Some(value),
            diagnostics: Vec::new(),
        },
        Err(diagnostics) => {
            let diagnostics = diagnostics.into_iter();
            RunOutcome {
                value: None,
                diagnostics: diagnostics.map(|d| resolved.map.relocate(d)).collect(),
            }
        }
    }
}

fn execute(
    resolved: &Resolved,
    entry: &str,
    inputs: &BTreeMap<String, RuntimeValue>,
) -> Result<RuntimeValue, Vec<Diagnostic>> {
    let Resolved {
        source,
        program,
        diagnostics,
        ..
    } = resolved;
    if !diagnostics.is_empty() {
        return Err(diagnostics.clone());
    }
    let errors = check(source, program).diagnostics;
    if !errors.is_empty() {
        return Err(errors);
    }
    let functions = resolve_functions(source, program, &mut Vec::new());
    let Some(signature) = functions.get(entry) else {
        let start = Position::START;
        let error = unresolved(entry, "function");
        return Err(vec![Diagnostic::new(error, Span { start, end: start })]);
    };
    let args = arguments(signature, inputs)?;
    let context = Context {
        source,
        functions: &functions,
    };
    let mut interpreter = Interpreter::new(context, Numeric { source }, signature.geometry);
    let span = signature.decl.name.span;
    match interpreter.invoke(signature, args, span) {
        Ok(value) => tag(value, signature.returns).ok_or_else(|| internal(entry, span)),
        Err(Halt::Invalid(diagnostics)) => Err(diagnostics),
        Err(Halt::Blocked | Halt::Irreducible) => Err(internal(entry, span)),
    }
}

/// The inputs in the order of the parameters, or all the ways in which they do not fit the signature.
fn arguments(
    signature: &Signature,
    inputs: &BTreeMap<String, RuntimeValue>,
) -> Result<Vec<Value<f64>>, Vec<Diagnostic>> {
    let decl = signature.decl;
    let mut diagnostics = Vec::new();
    let mut args = Vec::new();
    for (param, expected) in decl.params.iter().zip(&signature.params) {
        let name = &param.name.name;
        let operation = format!("input {name}");
        let expected = Typing::from(*expected);
        let error = match inputs.get(name) {
            None => ArcheError::RuntimeFailed {
                expression: operation,
                reason: format!("no value is given; it must be {expected}"),
            },
            Some(value) if expected != Typing::from(value.ty()) => {
                expected.conflict(&operation, Typing::from(value.ty()))
            }
            Some(value) if !is_finite(value) => ArcheError::RuntimeFailed {
                expression: operation,
                reason: "the value is not finite or has the wrong number of components".to_owned(),
            },
            Some(value) => {
                args.push(untag(value));
                continue;
            }
        };
        diagnostics.push(Diagnostic::new(error, param.name.span));
    }
    for name in inputs.keys() {
        if !decl.params.iter().any(|param| param.name.name == *name) {
            let error = unresolved(name, &format!("parameter of `{}`", decl.name.name));
            diagnostics.push(Diagnostic::new(error, decl.name.span));
        }
    }
    if diagnostics.is_empty() {
        Ok(args)
    } else {
        Err(diagnostics)
    }
}

/// Whether all components exist, which a matrix built by hand need not have, and are finite.
fn is_finite(value: &RuntimeValue) -> bool {
    match value {
        RuntimeValue::Scalar(quantity) => quantity.value.is_finite(),
        RuntimeValue::Vector { values, .. } | RuntimeValue::Matrix { values, .. } => {
            values.len() == value.ty().shape().size() && values.iter().all(|v| v.is_finite())
        }
        RuntimeValue::Bool(_) => true,
    }
}

fn untag(value: &RuntimeValue) -> Value<f64> {
    let shape = value.ty().shape();
    match value {
        RuntimeValue::Bool(value) => Value::Bool(*value),
        RuntimeValue::Scalar(quantity) => Value::Tensor(Tensor::scalar(quantity.value)),
        RuntimeValue::Vector { values, .. } | RuntimeValue::Matrix { values, .. } => {
            let items = values.clone();
            Value::Tensor(Tensor { shape, items })
        }
    }
}

/// Tags a result with its declared dimension, which the type checker has established.
fn tag(value: Value<f64>, returns: Option<ValueType>) -> Option<RuntimeValue> {
    let tensor = match value {
        Value::Bool(value) => return Some(RuntimeValue::Bool(value)),
        Value::Tensor(tensor) => tensor,
    };
    let dimension = returns?.dimension()?;
    let values = tensor.items;
    Some(match tensor.shape {
        Shape::Scalar => RuntimeValue::scalar(*values.first()?, dimension),
        Shape::Vector(_) => RuntimeValue::vector(values, dimension),
        Shape::Matrix(rows, cols) => RuntimeValue::Matrix {
            rows,
            cols,
            values,
            dimension,
        },
    })
}

/// Unreachable for checked programs, but reported rather than assumed.
fn internal(entry: &str, span: Span) -> Vec<Diagnostic> {
    let error = ArcheError::RuntimeFailed {
        expression: entry.to_owned(),
        reason: "the function has no value".to_owned(),
    };
    vec![Diagnostic::new(error, span)]
}
