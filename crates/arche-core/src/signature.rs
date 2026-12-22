//! User-defined functions: their resolved signatures and the checks on their declarations and bodies.
//! Inputs: `&str` source, `&Program`; outputs: `Functions`, `Context`, and pushed `Diagnostic`s.

use crate::ast::{ExprKind, FnDecl, Ident, Item, Program};
use crate::declarations::report_duplicates;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::functions::lookup;
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::scope::{Scope, Symbol};
use crate::types::{Typing, ValueType};
use std::collections::{BTreeMap, BTreeSet};

/// A user-defined function. Types are `None` if their annotation is erroneous.
#[derive(Debug, Clone)]
pub struct Signature<'a> {
    pub decl: &'a FnDecl,
    /// In the order of `decl.params`.
    pub params: Vec<Option<ValueType>>,
    pub returns: Option<ValueType>,
    pub geometry: Geometry,
}

/// All user-defined functions by name; first definitions win.
pub type Functions<'a> = BTreeMap<&'a str, Signature<'a>>;

/// What every expression of a program can refer to, whatever its scope.
#[derive(Debug, Clone, Copy)]
pub struct Context<'a> {
    pub source: &'a str,
    pub functions: &'a Functions<'a>,
}

/// Resolves the signatures of all functions.
pub fn resolve_functions<'a>(
    source: &str,
    program: &'a Program,
    diagnostics: &mut Vec<Diagnostic>,
) -> Functions<'a> {
    let mut functions = Functions::new();
    for decl in declarations(program) {
        if lookup(&decl.name.name).is_some() {
            let error = ArcheError::DuplicateDefinition {
                name: decl.name.name.clone(),
                category: "built-in function".to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, decl.name.span));
        }
        let params = decl.params.iter();
        let signature = Signature {
            decl,
            params: params
                .map(|param| ValueType::resolve(source, &param.ty, diagnostics))
                .collect(),
            returns: ValueType::resolve(source, &decl.returns, diagnostics),
            geometry: Geometry::of_function(decl),
        };
        functions.entry(&decl.name.name).or_insert(signature);
    }
    functions
}

/// Checks the bodies of all functions, including repeated definitions.
pub fn check_functions(context: Context, program: &Program, diagnostics: &mut Vec<Diagnostic>) {
    for decl in declarations(program) {
        let names = decl.params.iter().map(|param| &param.name);
        report_duplicates("parameter", names, diagnostics);
        // Errors in the annotations have been reported with the signature.
        let resolve = |ty| ValueType::resolve(context.source, ty, &mut Vec::new());
        let mut scope = Scope {
            complete: true,
            ..Scope::default()
        };
        for param in &decl.params {
            let symbol = Symbol::variable(resolve(&param.ty), param.name.span);
            scope.symbols.insert(param.name.name.clone(), symbol);
        }
        let returns = Typing::from(resolve(&decl.returns));
        let mut inference = Inference {
            returns: Some(returns),
            ..Inference::new(context, &scope, Geometry::of_function(decl), diagnostics)
        };
        let found = inference.value_block(&decl.body);
        if returns.unify(found).is_none() {
            let operation = format!("return value of {}", decl.name.name);
            let tail = decl.body.tail.as_ref();
            let span = tail.map_or(decl.body.span, |tail| tail.span);
            inference.conflict(&operation, returns, found, span);
        }
    }
    report_recursion(program, diagnostics);
}

/// Reports functions that call themselves, directly or not: without recursion, every call terminates.
fn report_recursion(program: &Program, diagnostics: &mut Vec<Diagnostic>) {
    let mut callees: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for decl in declarations(program) {
        let calls = callees.entry(&decl.name.name).or_default();
        decl.body.walk(
            &mut |expr| {
                if let ExprKind::Call { function, .. } = &expr.kind {
                    calls.insert(&function.name);
                }
            },
            &mut |_| {},
        );
    }
    // Removing functions without callees or without callers, over and over, leaves the cycles.
    let mut size = usize::MAX;
    while callees.len() < size {
        size = callees.len();
        let called: BTreeSet<&str> = callees.values().flatten().copied().collect();
        let names: BTreeSet<&str> = callees.keys().copied().collect();
        callees.retain(|name, calls| {
            calls.retain(|callee| names.contains(callee));
            !calls.is_empty() && called.contains(name)
        });
    }
    for decl in declarations(program) {
        if callees.contains_key(decl.name.name.as_str()) {
            let error = ArcheError::InvalidExpression {
                expression: decl.name.name.clone(),
                reason: "a function cannot call itself, directly or through others; \
                         use a bounded `for` loop"
                    .to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, decl.name.span));
        }
    }
}

fn declarations(program: &Program) -> impl Iterator<Item = &FnDecl> {
    program.items.iter().filter_map(|item| match item {
        Item::Function(decl) => Some(decl),
        _ => None,
    })
}

/// The name of a function item.
pub fn function_name(item: &Item) -> Option<&Ident> {
    match item {
        Item::Function(decl) => Some(&decl.name),
        _ => None,
    }
}
