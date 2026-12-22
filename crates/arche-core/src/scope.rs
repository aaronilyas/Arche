//! Symbol tables: what is known about each quantity visible in a field, system, or function, and symbol lookup.
//! Inputs: `&Expr`; outputs: `Scope`, `Symbol`, `Binding`, `Vec<(&str, Span)>` symbol occurrences.

use crate::ast::{Block, Branches, Expr, ExprKind, StmtKind};
use crate::quantity::Quantity;
use crate::span::Span;
use crate::types::{Shape, ValueType};
use crate::units::Dimension;
use std::collections::{BTreeMap, BTreeSet};

/// The static value of a quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Binding {
    /// Value in SI base units; 0 or 1 for a `bool`.
    Known(f64),
    /// Declared, but without a statically known value.
    Symbolic,
    /// Defined by an erroneous parameter whose error has already been reported.
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Symbol {
    /// `None` if the type is undetermined because of an already reported error.
    pub ty: Option<ValueType>,
    /// Meaningless for vectors and matrices: each component has its own symbol.
    pub binding: Binding,
    /// Where the quantity is declared first.
    pub span: Span,
}

/// The quantities visible at some point of a program.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scope {
    /// Quantities by name, and the components of vectors and matrices by theirs, e.g. `v`, `v.x`, `v.y`.
    pub symbols: BTreeMap<String, Symbol>,
    /// The variables that can be assigned to.
    pub mutable: BTreeSet<String>,
    /// `false` if declarations may be missing, e.g. because a field or trait is undefined.
    pub complete: bool,
}

impl Symbol {
    /// A function's parameter or variable, whose value is only known when the function runs.
    pub const fn variable(ty: Option<ValueType>, span: Span) -> Self {
        let binding = Binding::Symbolic;
        Self { ty, binding, span }
    }

    /// The type as a scalar quantity in reports, where a `bool` is a plain number.
    /// `None` for vectors and matrices, which are reported by component.
    fn reported(&self) -> Option<Option<Dimension>> {
        match self.ty {
            Some(ValueType::Vector(..) | ValueType::Matrix(..)) => None,
            Some(ValueType::Bool) => Some(Some(Dimension::DIMENSIONLESS)),
            ty => Some(ty.and_then(ValueType::dimension)),
        }
    }
}

impl Scope {
    /// Adds or replaces a quantity and its components. There is one binding per component, or one for all.
    pub fn declare(&mut self, name: &str, ty: Option<ValueType>, bindings: &[Binding], span: Span) {
        let binding = bindings.first().copied().unwrap_or(Binding::Symbolic);
        self.symbols
            .insert(name.to_owned(), Symbol { ty, binding, span });
        let Some((ty, shape)) = ty.map(|ty| (ty, ty.shape())) else {
            return;
        };
        if shape == Shape::Scalar {
            return;
        }
        for (index, component) in shape.component_names(name).into_iter().enumerate() {
            let binding = bindings.get(index).copied().unwrap_or(binding);
            let ty = ty.dimension().map(ValueType::Scalar);
            self.symbols.insert(component, Symbol { ty, binding, span });
        }
    }

    /// Returns the quantities with a statically known value, by component.
    pub fn known(&self) -> BTreeMap<String, Quantity> {
        let known = |(name, symbol): (&String, &Symbol)| match symbol.binding {
            Binding::Known(value) => {
                let dimension = symbol.reported()?.unwrap_or_default();
                Some((name.clone(), Quantity { value, dimension }))
            }
            Binding::Symbolic | Binding::Failed => None,
        };
        self.symbols.iter().filter_map(known).collect()
    }

    /// Returns the dimensions of the declared quantities without a statically known value, by component.
    pub fn symbolic(&self) -> BTreeMap<String, Option<Dimension>> {
        let symbolic = |(_, symbol): &(&String, &Symbol)| symbol.binding == Binding::Symbolic;
        let entry = |(name, symbol): (&String, &Symbol)| Some((name.clone(), symbol.reported()?));
        self.symbols
            .iter()
            .filter(symbolic)
            .filter_map(entry)
            .collect()
    }
}

/// Appends every quantity mentioned in `expr` to `out`, in source order and with repetitions. Variables
/// bound within `expr` are left out.
pub fn collect_symbols<'a>(expr: &'a Expr, out: &mut Vec<(&'a str, Span)>) {
    collect(expr, &mut Vec::new(), out);
}

fn collect<'a>(expr: &'a Expr, bound: &mut Vec<&'a str>, out: &mut Vec<(&'a str, Span)>) {
    match &expr.kind {
        ExprKind::Literal { .. } | ExprKind::Bool(_) => {}
        ExprKind::Symbol(name) if bound.contains(&name.as_str()) => {}
        ExprKind::Symbol(name) => out.push((name, expr.span)),
        ExprKind::Neg(inner) | ExprKind::Not(inner) | ExprKind::Pow { base: inner, .. } => {
            collect(inner, bound, out);
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Compare { lhs, rhs, .. }
        | ExprKind::Logic { lhs, rhs, .. }
        | ExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            collect(lhs, bound, out);
            collect(rhs, bound, out);
        }
        ExprKind::Call { args: items, .. } | ExprKind::Vector(items) => {
            items.iter().for_each(|item| collect(item, bound, out));
        }
        ExprKind::If(branches) => collect_branches(branches, bound, out),
    }
}

fn collect_branches<'a>(
    branches: &'a Branches,
    bound: &mut Vec<&'a str>,
    out: &mut Vec<(&'a str, Span)>,
) {
    collect(&branches.condition, bound, out);
    for block in branches.blocks() {
        collect_block(block, bound, out);
    }
}

fn collect_block<'a>(block: &'a Block, bound: &mut Vec<&'a str>, out: &mut Vec<(&'a str, Span)>) {
    let outer = bound.len();
    for statement in &block.statements {
        match &statement.kind {
            StmtKind::Let { name, value, .. } => {
                collect(value, bound, out);
                bound.push(&name.name);
            }
            StmtKind::Assign { value, .. } | StmtKind::Return(value) => collect(value, bound, out),
            StmtKind::If(branches) => collect_branches(branches, bound, out),
            StmtKind::For {
                counter,
                start,
                end,
                body,
            } => {
                collect(start, bound, out);
                collect(end, bound, out);
                bound.push(&counter.name);
                collect_block(body, bound, out);
                bound.pop();
            }
        }
    }
    if let Some(tail) = &block.tail {
        collect(tail, bound, out);
    }
    bound.truncate(outer);
}
