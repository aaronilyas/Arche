//! Type inference entry point over expressions, dispatching operators, calls, composites, and blocks.
//! Inputs: `&Expr`, `Context`, `&Scope`, `Geometry`; outputs: `Typing` and pushed `Diagnostic`s.

use crate::ast::{Block, CmpOp, Expr, ExprKind, LogicOp};
use crate::constants;
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::geometry::Geometry;
pub use crate::infer_closure::ReturnMode;
pub use crate::infer_ops::{literal_number, static_rational_exp};
use crate::quantity::resolve_unit_scale;
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::type_table::TypeTable;
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;

/// Inference context. Binary ops live in `infer_ops`, built-ins in `infer_builtins`/`infer_call`,
/// composites in `infer_data`, `match` in `infer_match`, blocks/statements in `infer_block`/`infer_stmt`.
pub struct Inference<'a> {
    pub context: Context<'a>,
    pub scope: &'a Scope,
    pub geometry: Geometry,
    pub report_undeclared: bool,
    pub returns: Option<ReturnMode<'a>>,
    pub in_loop: bool,
    pub diagnostics: &'a mut Vec<Diagnostic>,
    pub type_table: Option<&'a mut TypeTable>,
}

impl<'a> Inference<'a> {
    pub fn new(context: Context<'a>, scope: &'a Scope, geometry: Geometry, diagnostics: &'a mut Vec<Diagnostic>) -> Self {
        Self {
            context,
            scope,
            geometry,
            report_undeclared: scope.complete,
            returns: None,
            in_loop: false,
            diagnostics,
            type_table: None,
        }
    }

    pub fn with_types(mut self, table: &'a mut TypeTable) -> Self {
        self.type_table = Some(table);
        self
    }
}

impl Inference<'_> {
    pub(crate) fn record_raw(&mut self, span: Span, ty: &Typing) {
        if let Some(table) = self.type_table.as_deref_mut() { table.record_raw(span, ty); }
    }
    pub(crate) fn record_type(&mut self, span: Span, ty: ValueType) {
        if let Some(table) = self.type_table.as_deref_mut() { table.record(span, ty); }
    }
    pub(crate) fn concretize(&mut self, expr: &Expr, target: &ValueType) {
        if let Some(table) = self.type_table.as_deref_mut() { table.concretize(expr, target); }
    }
    pub(crate) fn concretize_block(&mut self, block: &Block, target: &ValueType) {
        if let Some(table) = self.type_table.as_deref_mut() { table.concretize_block(block, target); }
    }

    /// Infers `expr`, propagating an expected `List<T>` type into bracket literals and branches.
    pub fn infer_expected(&mut self, expr: &Expr, expected: Option<&Typing>) -> Typing {
        let ty = match (&expr.kind, expected) {
            (ExprKind::Vector(items), Some(Typing::List(Some(elem)))) => self.list_literal(expr, items, elem),
            (ExprKind::Tuple(items), Some(Typing::Tuple(exps))) if items.len() == exps.len() => {
                Typing::Tuple(items.iter().zip(exps).map(|(i, e)| self.infer_expected(i, Some(e))).collect())
            }
            (ExprKind::If(branches), exp) => {
                let returns = self.returns.take();
                let ty = self.conditional_expected(expr, branches, exp);
                self.returns = returns;
                ty
            }
            (ExprKind::Match(m), exp) => {
                let returns = self.returns.take();
                let ty = self.match_expr(expr, &m.scrutinee, &m.arms, exp);
                self.returns = returns;
                ty
            }
            (ExprKind::Block(block), exp) => self.value_block_expected(block, exp),
            (ExprKind::Closure(cl), exp) => self.closure(expr, cl, exp),
            _ => self.infer(expr),
        };
        self.record_raw(expr.span, &ty);
        if let Some(exp_vt) = expected.and_then(Typing::settled_concrete) {
            self.concretize(expr, &exp_vt);
        }
        ty
    }

    pub fn infer(&mut self, expr: &Expr) -> Typing {
        let ty = self.infer_inner(expr);
        self.record_raw(expr.span, &ty);
        ty
    }

    fn infer_inner(&mut self, expr: &Expr) -> Typing {
        match &expr.kind {
            ExprKind::Literal { unit: None, raw_int: Some(0), .. } => Typing::ZeroLit,
            ExprKind::Literal { unit: None, raw_int: Some(_), .. } => Typing::IntLit,
            ExprKind::Literal { unit: None, value, .. } => {
                Typing::scalar((*value != 0.0).then_some(Dimension::DIMENSIONLESS))
            }
            ExprKind::Literal { unit: Some(unit), .. } => {
                match resolve_unit_scale(self.context.source, unit) {
                    Ok(scale) => Typing::scalar(Some(scale.dimension)),
                    Err(diagnostics) => {
                        self.diagnostics.extend(diagnostics);
                        Typing::Unknown
                    }
                }
            }
            ExprKind::Bool(_) => Typing::Bool,
            ExprKind::Symbol(name) => self.symbol(name, expr.span),
            ExprKind::Neg(inner) => {
                let ty = self.infer(inner);
                self.numeric("-", ty, inner.span)
            }
            ExprKind::Not(inner) => self.condition("!", inner),
            ExprKind::Binary { op, lhs, rhs } => self.binary_op(expr, *op, lhs, rhs),
            ExprKind::Pow { base, exponent } => self.infer_pow(expr, base, exponent),
            ExprKind::Call { function, args } => self.call(expr, function, args),
            ExprKind::CallExpr(ce) => self.call_expr(expr, &ce.callee, &ce.args),
            ExprKind::MethodCall(mc) => self.method_call(expr, &mc.receiver, &mc.method, &mc.args),
            ExprKind::Closure(cl) => self.closure(expr, cl, None),
            ExprKind::Compare { op, lhs, rhs } => {
                self.comparison(*op, lhs, rhs);
                Typing::Bool
            }
            ExprKind::Logic { op, lhs, rhs } => {
                let operation = match op { LogicOp::And => "&&", LogicOp::Or => "||" };
                self.condition(operation, lhs);
                self.condition(operation, rhs)
            }
            ExprKind::Vector(items) => self.vector(expr, items),
            ExprKind::Tuple(items) => self.tuple(items),
            ExprKind::Index { base, index } => self.index(expr, base, index),
            ExprKind::TupleIndex { base, index } => self.tuple_index(expr, base, *index),
            ExprKind::Field(f) => self.field_access(expr, &f.base, &f.field),
            ExprKind::StructLit(sl) => self.struct_lit(expr, &sl.name, &sl.fields),
            ExprKind::EnumVariant(ev) => self.enum_variant(expr, &ev.enum_name, &ev.variant, &ev.args),
            ExprKind::If(branches) => {
                let returns = self.returns.take();
                let ty = self.conditional_expected(expr, branches, None);
                self.returns = returns;
                ty
            }
            ExprKind::Match(m) => {
                let returns = self.returns.take();
                let ty = self.match_expr(expr, &m.scrutinee, &m.arms, None);
                self.returns = returns;
                ty
            }
            ExprKind::Block(block) => self.value_block_expected(block, None),
        }
    }

    pub fn matching(&mut self, operation: &str, lhs: &Expr, rhs: &Expr) -> Typing {
        let (expected, found) = (self.infer(lhs), self.infer(rhs));
        let unified = expected.unify(&found).unwrap_or_else(|| {
            self.conflict(operation, &expected, &found, rhs.span);
            Typing::Unknown
        });
        if let Some(vt) = unified.settled_concrete() {
            self.concretize(lhs, &vt);
            self.concretize(rhs, &vt);
        }
        unified
    }

    pub fn comparison(&mut self, op: CmpOp, lhs: &Expr, rhs: &Expr) -> Typing {
        let ty = self.matching(op.symbol(), lhs, rhs);
        let cmp_vt = match &ty {
            Typing::IntLit | Typing::ZeroLit => Some(ValueType::Int),
            _ => ty.settled(),
        };
        if let Some(vt) = cmp_vt {
            self.concretize(lhs, &vt);
            self.concretize(rhs, &vt);
        }
        let equality = matches!(op, CmpOp::Eq | CmpOp::Ne);
        let ok = match &ty {
            Typing::Unknown
            | Typing::ZeroLit
            | Typing::IntLit
            | Typing::Int
            | Typing::Rat
            | Typing::Tensor(Shape::Scalar, _) => true,
            Typing::Bool
            | Typing::Complex(_)
            | Typing::Tuple(_)
            | Typing::List(_)
            | Typing::Struct(_)
            | Typing::Enum(_) => equality,
            Typing::Tensor(..)
            | Typing::Fn(_)
            | Typing::System(_)
            | Typing::Network(_)
            | Typing::Molecule(_)
            | Typing::Species(_) => false,
        };
        if !ok {
            self.conflict(op.symbol(), &Typing::scalar(None), &ty, lhs.span);
        }
        ty
    }

    pub fn condition(&mut self, operation: &str, expr: &Expr) -> Typing {
        let found = self.infer(expr);
        if Typing::Bool.unify(&found).is_none() {
            self.conflict(operation, &Typing::Bool, &found, expr.span);
        }
        Typing::Bool
    }

    pub fn scalar(&mut self, operation: &str, ty: &Typing, span: Span) -> Option<Option<Dimension>> {
        match ty {
            Typing::Tensor(Shape::Scalar, dimension) => Some(*dimension),
            Typing::ZeroLit => Some(None),
            Typing::IntLit => Some(Some(Dimension::DIMENSIONLESS)),
            Typing::Unknown => None,
            _ => {
                self.conflict(operation, &Typing::scalar(None), ty, span);
                None
            }
        }
    }

    pub fn numeric(&mut self, operation: &str, ty: Typing, span: Span) -> Typing {
        match ty {
            Typing::Unknown
            | Typing::ZeroLit
            | Typing::IntLit
            | Typing::Int
            | Typing::Rat
            | Typing::Complex(_)
            | Typing::Tensor(..) => ty,
            _ => {
                self.conflict(operation, &Typing::scalar(None), &ty, span);
                Typing::Unknown
            }
        }
    }

    fn symbol(&mut self, name: &str, span: Span) -> Typing {
        if let Some(symbol) = self.scope.symbols.get(name) {
            return Typing::from(symbol.ty.as_ref());
        }
        if let Some(constant) = constants::lookup(name) {
            return Typing::scalar(Some(constant.dimension));
        }
        if let Some(sig) = self.context.functions.get(name) {
            let ps = sig.params.iter().map(|t| Typing::from(t.as_ref())).collect();
            return Typing::Fn(Box::new((ps, Typing::from(sig.returns.as_ref()))));
        }
        if self.context.models.systems.contains_key(name) { return Typing::System(name.to_owned()); }
        if self.context.models.networks.contains_key(name) { return Typing::Network(name.to_owned()); }
        if self.context.models.molecules.contains_key(name) { return Typing::Molecule(name.to_owned()); }
        if self.report_undeclared {
            self.diagnostics.push(Diagnostic::new(unresolved(name, "quantity"), span));
        }
        Typing::Unknown
    }

    pub fn derived(
        &mut self,
        expr: &Expr,
        shape: Shape,
        dimension: Option<Dimension>,
        derive: impl FnOnce(Dimension) -> Option<Dimension>,
    ) -> Typing {
        let Some(dimension) = dimension else {
            return Typing::Tensor(shape, None);
        };
        match derive(dimension) {
            Some(derived) => Typing::Tensor(shape, Some(derived)),
            None => self.invalid(expr, "dimension exponent overflow".to_owned()),
        }
    }

    pub fn conflict(&mut self, operation: &str, expected: &Typing, found: &Typing, span: Span) {
        let error = expected.conflict(operation, found);
        self.diagnostics.push(Diagnostic::new(error, span));
    }

    pub fn invalid(&mut self, expr: &Expr, reason: String) -> Typing {
        let error = ArcheError::InvalidExpression {
            expression: expr.span.slice(self.context.source).to_owned(),
            reason,
        };
        self.diagnostics.push(Diagnostic::new(error, expr.span));
        Typing::Unknown
    }
}
