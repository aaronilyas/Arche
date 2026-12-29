//! Execution of verified functions: checks inputs against signature, runs body with fuel cap, tags result.
//! Inputs: `&str` source, entry name, `RuntimeValue`s by parameter name, search roots; output: `RunOutcome`.

use crate::algebra::Value;
use crate::checker::check_with_main_len;
use crate::chem_valence::check_molecules;
use crate::declarations::{resolve_traits, unresolved};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::Halt;
use crate::fn_contracts::check_fn_contracts;
use crate::interp::Interpreter;
use crate::models::ModelRegistry;
use crate::numeric::Numeric;
use crate::resolver::{resolve, Resolved};
use crate::runtime_conv::{convert_input, tag};
use crate::runtime_value::RuntimeValue;
use crate::signature::{check_functions, resolve_functions, Context, Signature};
use crate::span::{Position, Span};
use crate::type_defs::{resolve_types, TypeDefs};
use crate::type_table::TypeTable;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// The result of a run: a value if and only if there are no diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunOutcome {
    pub value: Option<RuntimeValue>,
    pub diagnostics: Vec<Diagnostic>,
}

impl RunOutcome {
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
pub fn run_function(
    source: &str,
    entry: &str,
    inputs: &BTreeMap<String, RuntimeValue>,
    search_paths: &[PathBuf],
) -> RunOutcome {
    run_function_with_fuel(source, entry, inputs, search_paths, None)
}

/// Like `run_function`, with an optional custom execution step fuel limit.
pub fn run_function_with_fuel(
    source: &str,
    entry: &str,
    inputs: &BTreeMap<String, RuntimeValue>,
    search_paths: &[PathBuf],
    max_steps: Option<usize>,
) -> RunOutcome {
    let resolved = resolve(source, None, search_paths);
    match execute(&resolved, entry, inputs, max_steps) {
        Ok(value) => RunOutcome {
            value: Some(value),
            diagnostics: Vec::new(),
        },
        Err(diagnostics) => RunOutcome {
            value: None,
            diagnostics: diagnostics.into_iter().map(|d| resolved.map.relocate(d)).collect(),
        },
    }
}

fn execute(
    resolved: &Resolved,
    entry: &str,
    inputs: &BTreeMap<String, RuntimeValue>,
    max_steps: Option<usize>,
) -> Result<RuntimeValue, Vec<Diagnostic>> {
    let Resolved { source, program, diagnostics, map } = resolved;
    if !diagnostics.is_empty() {
        return Err(diagnostics.clone());
    }
    let errors = check_with_main_len(source, program, map.main_len()).diagnostics;
    if !errors.is_empty() {
        return Err(errors);
    }
    let types = resolve_types(source, program, &mut Vec::new());
    let traits = resolve_traits(source, program, &types, &mut Vec::new());
    let functions = resolve_functions(source, program, &types, &mut Vec::new());
    let molecules = check_molecules(source, program, &mut Vec::new(), &mut Vec::new());
    let mut expr_types = TypeTable::default();
    let models = ModelRegistry::build(source, program, &traits, &types, &functions, &molecules, &mut expr_types);
    check_functions(source, &functions, &types, &models, program, &mut expr_types, &mut Vec::new());
    {
        let snapshot = expr_types.clone();
        let fn_ctx = Context { source, functions: &functions, types: &types, expr_types: &snapshot, models: &models };
        check_fn_contracts(
            fn_ctx,
            program,
            map.main_len(),
            &std::collections::BTreeSet::new(),
            &mut expr_types,
            &mut Default::default(),
        );
    }
    let Some(signature) = functions.get(entry) else {
        let start = Position::START;
        let error = unresolved(entry, "function");
        return Err(vec![Diagnostic::new(error, Span { start, end: start })]);
    };
    let args = arguments(signature, inputs, &types)?;
    let context = Context {
        source,
        functions: &functions,
        types: &types,
        expr_types: &expr_types,
        models: &models,
    };
    let mut interpreter = Interpreter::new(context, Numeric { source }, signature.geometry);
    if let Some(limit) = max_steps {
        interpreter = interpreter.with_step_limit(limit);
    }
    let span = signature.decl.name.span;
    let ret_ty = signature.returns.as_ref();
    match interpreter.invoke(signature, args, span) {
        Ok(value) => ret_ty
            .and_then(|ty| tag(value, ty, &types))
            .ok_or_else(|| internal(entry, span)),
        Err(Halt::Invalid(diagnostics)) => Err(diagnostics),
        Err(Halt::Blocked | Halt::Irreducible) => Err(internal(entry, span)),
    }
}

fn arguments(
    signature: &Signature,
    inputs: &BTreeMap<String, RuntimeValue>,
    types: &TypeDefs,
) -> Result<Vec<Value<f64>>, Vec<Diagnostic>> {
    let decl = signature.decl;
    let mut diagnostics = Vec::new();
    let mut args = Vec::new();
    for (param, expected) in decl.params.iter().zip(&signature.params) {
        let name = &param.name.name;
        let operation = format!("input {name}");
        let Some(expected_ty) = expected else { continue };
        match inputs.get(name) {
            None => {
                let err = ArcheError::RuntimeFailed {
                    expression: operation,
                    reason: format!("no value is given; it must be {expected_ty}"),
                };
                diagnostics.push(Diagnostic::new(err, param.name.span));
            }
            Some(value) => match convert_input(value, expected_ty, types, &operation) {
                Ok(v) => args.push(v),
                Err(err) => diagnostics.push(Diagnostic::new(err, param.name.span)),
            },
        }
    }
    for name in inputs.keys() {
        if !decl.params.iter().any(|param| param.name.name == *name) {
            let error = unresolved(name, &format!("parameter of `{}`", decl.name.name));
            diagnostics.push(Diagnostic::new(error, decl.name.span));
        }
    }
    if diagnostics.is_empty() { Ok(args) } else { Err(diagnostics) }
}

fn internal(entry: &str, span: Span) -> Vec<Diagnostic> {
    let error = ArcheError::RuntimeFailed {
        expression: entry.to_owned(),
        reason: "the function has no value".to_owned(),
    };
    vec![Diagnostic::new(error, span)]
}
