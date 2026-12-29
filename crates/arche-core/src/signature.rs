//! User-defined functions: their resolved signatures and the checks on their declarations and bodies.
//! Inputs: `&str` source, `&Program`, `&TypeDefs`; outputs: `Functions`, `Context`, and pushed `Diagnostic`s.

use crate::ast::{ExprKind, FnDecl, Ident, Item, Program};
use crate::declarations::report_duplicates;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::functions::lookup;
use crate::geometry::Geometry;
use crate::infer::{Inference, ReturnMode};
use crate::models::ModelRegistry;
use crate::scope::{Scope, Symbol};
use crate::type_defs::TypeDefs;
use crate::type_table::TypeTable;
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
    pub types: &'a TypeDefs,
    pub expr_types: &'a TypeTable,
    pub models: &'a ModelRegistry<'a>,
}

/// Resolves the signatures of all functions.
pub fn resolve_functions<'a>(
    source: &str,
    program: &'a Program,
    types: &TypeDefs,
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
                .map(|param| ValueType::resolve(source, &param.ty, types, diagnostics))
                .collect(),
            returns: ValueType::resolve(source, &decl.returns, types, diagnostics),
            geometry: Geometry::Line,
        };
        functions.entry(&decl.name.name).or_insert(signature);
    }
    let geometries: Vec<_> = functions
        .iter()
        .map(|(&name, sig)| (name, Geometry::of_function(sig.decl, &functions)))
        .collect();
    for (name, geometry) in geometries {
        if let Some(sig) = functions.get_mut(name) {
            sig.geometry = geometry;
        }
    }
    functions
}

/// Checks the bodies of all functions, including repeated definitions, recording resolved expression types.
pub fn check_functions(
    source: &str,
    functions: &Functions,
    types: &TypeDefs,
    models: &ModelRegistry,
    program: &Program,
    table: &mut TypeTable,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if functions.is_empty() {
        return;
    }
    let empty = TypeTable::default();
    let context = Context {
        source,
        functions,
        types,
        expr_types: &empty,
        models,
    };
    for decl in declarations(program) {
        let names = decl.params.iter().map(|param| &param.name);
        report_duplicates("parameter", names, diagnostics);
        let resolve = |ty| ValueType::resolve(context.source, ty, context.types, &mut Vec::new());
        let mut scope = Scope {
            complete: true,
            ..Scope::default()
        };
        for param in &decl.params {
            let symbol = Symbol::variable(resolve(&param.ty), param.name.span);
            scope.symbols.insert(param.name.name.clone(), symbol);
        }
        let ret_vt = resolve(&decl.returns);
        let returns = Typing::from(ret_vt.as_ref());
        let geometry = Geometry::of_function(decl, context.functions);
        let mut inference = Inference {
            returns: Some(ReturnMode::Fixed(returns.clone())),
            ..Inference::new(context, &scope, geometry, diagnostics).with_types(table)
        };
        let found = inference.value_block_expected(&decl.body, Some(&returns));
        if returns.unify(&found).is_none() {
            let operation = format!("return value of {}", decl.name.name);
            let tail = decl.body.tail.as_ref();
            let span = tail.map_or(decl.body.span, |tail| tail.span);
            inference.conflict(&operation, &returns, &found, span);
        } else if let Some(vt) = &ret_vt {
            inference.concretize_block(&decl.body, vt);
        }
    }
    report_recursion(program, diagnostics);
}

/// Reports functions that call themselves, directly or not: without recursion, every call terminates.
fn report_recursion(program: &Program, diagnostics: &mut Vec<Diagnostic>) {
    let mut callees: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for decl in declarations(program) {
        callees.entry(&decl.name.name).or_default();
    }
    let defined: BTreeSet<&str> = callees.keys().copied().collect();
    for decl in declarations(program) {
        let Some(calls) = callees.get_mut(decl.name.name.as_str()) else {
            continue;
        };
        decl.body.walk(
            &mut |expr| match &expr.kind {
                ExprKind::Call { function, .. } if defined.contains(function.name.as_str()) => {
                    calls.insert(&function.name);
                }
                ExprKind::Symbol(name) if defined.contains(name.as_str()) => {
                    calls.insert(name);
                }
                _ => {}
            },
            &mut |_| {},
        );
    }
    let recursive = cyclic_nodes(&callees);
    for decl in declarations(program) {
        if recursive.contains(decl.name.name.as_str()) {
            let error = ArcheError::InvalidExpression {
                expression: decl.name.name.clone(),
                reason: "a function cannot call itself, directly or through others; \
                         use a bounded `for` or `while` loop"
                    .to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, decl.name.span));
        }
    }
}

/// Returns every node belonging to at least one directed cycle using iterative Kosaraju SCCs.
fn cyclic_nodes<'a>(callees: &BTreeMap<&'a str, BTreeSet<&'a str>>) -> BTreeSet<&'a str> {
    let mut callers: BTreeMap<&'a str, Vec<&'a str>> = BTreeMap::new();
    for (&caller, calls) in callees {
        for &callee in calls {
            callers.entry(callee).or_default().push(caller);
        }
    }
    let mut visited = BTreeSet::new();
    let mut order = Vec::with_capacity(callees.len());
    for &start in callees.keys() {
        if !visited.insert(start) {
            continue;
        }
        let mut stack = vec![(start, false)];
        while let Some((node, done)) = stack.pop() {
            if done {
                order.push(node);
                continue;
            }
            stack.push((node, true));
            if let Some(nexts) = callees.get(node) {
                for &next in nexts {
                    if visited.insert(next) {
                        stack.push((next, false));
                    }
                }
            }
        }
    }
    let mut assigned = BTreeSet::new();
    let mut cyclic = BTreeSet::new();
    for start in order.into_iter().rev() {
        if !assigned.insert(start) {
            continue;
        }
        let mut component = Vec::new();
        let mut stack = vec![start];
        while let Some(node) = stack.pop() {
            component.push(node);
            if let Some(prevs) = callers.get(node) {
                for &prev in prevs {
                    if assigned.insert(prev) {
                        stack.push(prev);
                    }
                }
            }
        }
        let self_loop = callees.get(start).is_some_and(|calls| calls.contains(start));
        if component.len() > 1 || self_loop {
            cyclic.extend(component);
        }
    }
    cyclic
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
