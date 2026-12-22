//! Symbol tables: what is known about each quantity visible in a field or system, and symbol lookup in expressions.
//! Inputs: `&Expr`; outputs: `Scope`, `Symbol`, `Binding`, `Vec<(&str, Span)>` symbol occurrences.

use crate::ast::{Expr, ExprKind};
use crate::quantity::Quantity;
use crate::span::Span;
use crate::units::Dimension;
use std::collections::BTreeMap;

/// The static value of a quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Binding {
    /// Value in SI base units.
    Known(f64),
    /// Declared, but without a statically known value.
    Symbolic,
    /// Defined by an erroneous parameter whose error has already been reported.
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Symbol {
    /// `None` if the dimension is undetermined because of an already reported error.
    pub dimension: Option<Dimension>,
    pub binding: Binding,
    /// Where the quantity is declared first.
    pub span: Span,
}

/// The quantities visible at some point of a program.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scope {
    pub symbols: BTreeMap<String, Symbol>,
    /// `false` if declarations may be missing, e.g. because a field or trait is undefined.
    pub complete: bool,
}

impl Scope {
    /// Returns the quantities with a statically known value.
    pub fn known(&self) -> BTreeMap<String, Quantity> {
        let known = |(name, symbol): (&String, &Symbol)| match symbol.binding {
            Binding::Known(value) => {
                let dimension = symbol.dimension.unwrap_or_default();
                Some((name.clone(), Quantity { value, dimension }))
            }
            Binding::Symbolic | Binding::Failed => None,
        };
        self.symbols.iter().filter_map(known).collect()
    }

    /// Returns the dimensions of the declared quantities without a statically known value.
    pub fn symbolic(&self) -> BTreeMap<String, Option<Dimension>> {
        let symbolic = |(_, symbol): &(&String, &Symbol)| symbol.binding == Binding::Symbolic;
        let entry = |(name, symbol): (&String, &Symbol)| (name.clone(), symbol.dimension);
        self.symbols.iter().filter(symbolic).map(entry).collect()
    }
}

/// Appends every quantity mentioned in `expr` to `out`, in source order and with repetitions.
pub fn collect_symbols<'a>(expr: &'a Expr, out: &mut Vec<(&'a str, Span)>) {
    match &expr.kind {
        ExprKind::Literal { .. } => {}
        ExprKind::Symbol(name) => out.push((name, expr.span)),
        ExprKind::Neg(inner) | ExprKind::Pow { base: inner, .. } => collect_symbols(inner, out),
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_symbols(lhs, out);
            collect_symbols(rhs, out);
        }
        ExprKind::Call { args, .. } => args.iter().for_each(|arg| collect_symbols(arg, out)),
    }
}
