//! Symbol tables: what is known about each quantity visible in a field, system, or function, and symbol lookup.
//! Inputs: `&Expr`; outputs: `Scope`, `Symbol`, `Binding`, `Vec<(&str, Span)>` symbol occurrences.

use crate::ast::{
    AssignTarget, Block, Branches, Expr, ExprKind, ForSource, LetTarget, MatchArm, Pattern,
    StmtKind,
};
use crate::quantity::Quantity;
use crate::rational::Rat;
use crate::span::Span;
use crate::types::{Shape, ValueType};
use crate::units::Dimension;
use std::collections::{BTreeMap, BTreeSet};

/// The static value of a quantity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Binding {
    Known(f64),
    KnownInt(i64),
    KnownRat(Rat),
    KnownComplex(f64, f64),
    Symbolic,
    Failed,
}

#[derive(Debug, Clone, PartialEq)]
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
    pub symbols: BTreeMap<String, Symbol>,
    pub mutable: BTreeSet<String>,
    pub complete: bool,
}

impl Symbol {
    pub const fn variable(ty: Option<ValueType>, span: Span) -> Self {
        let binding = Binding::Symbolic;
        Self { ty, binding, span }
    }

    /// The type as a scalar quantity in reports, where a `bool` is a plain number.
    fn reported(&self) -> Option<Option<Dimension>> {
        match &self.ty {
            Some(ValueType::Vector(..) | ValueType::Matrix(..) | ValueType::Complex(_)) => None,
            Some(ValueType::Bool | ValueType::Int | ValueType::Rat) => {
                Some(Some(Dimension::DIMENSIONLESS))
            }
            Some(ty) => Some(ty.dimension()),
            None => Some(None),
        }
    }
}

impl Scope {
    /// Adds or replaces a quantity and its components.
    pub fn declare(&mut self, name: &str, ty: Option<ValueType>, bindings: &[Binding], span: Span) {
        let binding = bindings.first().copied().unwrap_or(Binding::Symbolic);
        let is_complex = matches!(ty, Some(ValueType::Complex(_)));
        let shape = ty.as_ref().map_or(Shape::Scalar, ValueType::shape);
        let dim = ty.as_ref().and_then(ValueType::dimension);
        self.symbols
            .insert(name.to_owned(), Symbol { ty, binding, span });
        if is_complex {
            let (re_b, im_b) = match binding {
                Binding::KnownComplex(re, im) => (Binding::Known(re), Binding::Known(im)),
                _ if bindings.len() >= 3 => (bindings[1], bindings[2]),
                other => (other, other),
            };
            let comp_ty = dim.map(ValueType::Scalar);
            self.symbols.insert(format!("{name}.re"), Symbol { ty: comp_ty.clone(), binding: re_b, span });
            self.symbols.insert(format!("{name}.im"), Symbol { ty: comp_ty, binding: im_b, span });
            return;
        }
        if shape == Shape::Scalar {
            return;
        }
        for (index, component) in shape.component_names(name).into_iter().enumerate() {
            let binding = bindings.get(index).copied().unwrap_or(binding);
            let ty = dim.map(ValueType::Scalar);
            self.symbols.insert(component, Symbol { ty, binding, span });
        }
    }

    pub fn known(&self) -> BTreeMap<String, Quantity> {
        let known = |(name, symbol): (&String, &Symbol)| {
            let value = match symbol.binding {
                Binding::Known(v) => v,
                Binding::KnownInt(n) => n as f64,
                Binding::KnownRat(r) => r.to_f64(),
                Binding::KnownComplex(..) | Binding::Symbolic | Binding::Failed => return None,
            };
            let dimension = symbol.reported()?.unwrap_or_default();
            Some((name.clone(), Quantity { value, dimension }))
        };
        self.symbols.iter().filter_map(known).collect()
    }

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

/// Appends every unbound quantity mentioned in `expr` to `out`, in source order (skips call targets).
pub fn collect_symbols<'a>(expr: &'a Expr, out: &mut Vec<(&'a str, Span)>) {
    collect(expr, &mut Vec::new(), false, out);
}

/// Appends every unbound symbol in `expr` including local callables invoked via `f(x)`, for closure capture.
pub fn collect_captured_symbols<'a>(expr: &'a Expr, out: &mut Vec<(&'a str, Span)>) {
    collect(expr, &mut Vec::new(), true, out);
}

fn collect<'a>(
    expr: &'a Expr,
    bound: &mut Vec<&'a str>,
    include_callees: bool,
    out: &mut Vec<(&'a str, Span)>,
) {
    match &expr.kind {
        ExprKind::Literal { .. } | ExprKind::Bool(_) => {}
        ExprKind::Symbol(name) if bound.contains(&name.as_str()) => {}
        ExprKind::Symbol(name) => out.push((name, expr.span)),
        ExprKind::Neg(inner)
        | ExprKind::Not(inner)
        | ExprKind::TupleIndex { base: inner, .. } => collect(inner, bound, include_callees, out),
        ExprKind::Field(f) => collect(&f.base, bound, include_callees, out),
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Pow {
            base: lhs,
            exponent: rhs,
        }
        | ExprKind::Compare { lhs, rhs, .. }
        | ExprKind::Logic { lhs, rhs, .. }
        | ExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            collect(lhs, bound, include_callees, out);
            collect(rhs, bound, include_callees, out);
        }
        ExprKind::Call { function, args } => {
            if include_callees && !bound.contains(&function.name.as_str()) {
                out.push((&function.name, function.span));
            }
            args.iter().for_each(|i| collect(i, bound, include_callees, out));
        }
        ExprKind::Vector(items) | ExprKind::Tuple(items) => {
            items.iter().for_each(|i| collect(i, bound, include_callees, out));
        }
        ExprKind::EnumVariant(ev) => {
            ev.args.iter().for_each(|i| collect(i, bound, include_callees, out));
        }
        ExprKind::CallExpr(ce) => {
            collect(&ce.callee, bound, include_callees, out);
            ce.args.iter().for_each(|a| collect(a, bound, include_callees, out));
        }
        ExprKind::Closure(cl) => {
            let outer = bound.len();
            for p in &cl.params { bound.push(&p.name.name); }
            collect(&cl.body, bound, include_callees, out);
            bound.truncate(outer);
        }
        ExprKind::MethodCall(mc) => {
            collect(&mc.receiver, bound, include_callees, out);
            mc.args.iter().for_each(|a| collect(a, bound, include_callees, out));
        }
        ExprKind::StructLit(sl) => {
            sl.fields.iter().for_each(|(_, v)| collect(v, bound, include_callees, out));
        }
        ExprKind::If(branches) => collect_branches(branches, bound, include_callees, out),
        ExprKind::Match(m) => {
            collect(&m.scrutinee, bound, include_callees, out);
            collect_arms(&m.arms, bound, include_callees, out);
        }
        ExprKind::Block(block) => collect_block(block, bound, include_callees, out),
        ExprKind::Derive(body) => {
            let outer = bound.len();
            for step in &body.steps {
                match &step.kind {
                    crate::ast::DeriveStepKind::Bind { name, expr, .. } => {
                        collect(expr, bound, include_callees, out);
                        bound.push(&name.name);
                    }
                    crate::ast::DeriveStepKind::Chain { expr } => collect(expr, bound, include_callees, out),
                    crate::ast::DeriveStepKind::Assert { lhs, rhs, .. } => {
                        collect(lhs, bound, include_callees, out);
                        collect(rhs, bound, include_callees, out);
                    }
                }
            }
            collect(&body.conclude, bound, include_callees, out);
            bound.truncate(outer);
        }
    }
}

fn collect_branches<'a>(b: &'a Branches, bound: &mut Vec<&'a str>, callees: bool, out: &mut Vec<(&'a str, Span)>) {
    collect(&b.condition, bound, callees, out);
    for block in b.blocks() { collect_block(block, bound, callees, out); }
}

fn collect_arms<'a>(arms: &'a [MatchArm], bound: &mut Vec<&'a str>, callees: bool, out: &mut Vec<(&'a str, Span)>) {
    for arm in arms {
        let outer = bound.len();
        match &arm.pattern {
            Pattern::Ident(id) => bound.push(&id.name),
            Pattern::EnumVariant { bindings, .. } => {
                for b in bindings { if b.name != "_" { bound.push(&b.name); } }
            }
            Pattern::Wildcard | Pattern::Int(_) | Pattern::Bool(_) => {}
        }
        collect(&arm.body, bound, callees, out);
        bound.truncate(outer);
    }
}

fn collect_block<'a>(block: &'a Block, bound: &mut Vec<&'a str>, callees: bool, out: &mut Vec<(&'a str, Span)>) {
    let outer = bound.len();
    for statement in &block.statements {
        match &statement.kind {
            StmtKind::Let { target, value, .. } => {
                collect(value, bound, callees, out);
                match target {
                    LetTarget::Ident(id) => bound.push(&id.name),
                    LetTarget::Tuple(ids) => ids.iter().for_each(|id| bound.push(&id.name)),
                }
            }
            StmtKind::Assign { target, value, .. } => {
                if let AssignTarget::Index { index, .. } = target { collect(index, bound, callees, out); }
                collect(value, bound, callees, out);
            }
            StmtKind::Return(value) | StmtKind::Expr(value) => collect(value, bound, callees, out),
            StmtKind::If(branches) => collect_branches(branches, bound, callees, out),
            StmtKind::While { condition, body } => {
                collect(condition, bound, callees, out);
                collect_block(body, bound, callees, out);
            }
            StmtKind::For { counter, source, body } => {
                match source {
                    ForSource::Range { start, end } => {
                        collect(start, bound, callees, out);
                        collect(end, bound, callees, out);
                    }
                    ForSource::Iterable(expr) => collect(expr, bound, callees, out),
                }
                bound.push(&counter.name);
                collect_block(body, bound, callees, out);
                bound.pop();
            }
            StmtKind::Match { scrutinee, arms } => {
                collect(scrutinee, bound, callees, out);
                collect_arms(arms, bound, callees, out);
            }
            StmtKind::Break | StmtKind::Continue => {}
        }
    }
    if let Some(tail) = &block.tail { collect(tail, bound, callees, out); }
    bound.truncate(outer);
}
