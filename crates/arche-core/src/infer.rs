//! Type inference over expressions: shape and SI dimension together, reporting mismatches and unknown names.
//! Inputs: `&Expr`, `Context`, `&Scope`, `Geometry`; outputs: `Typing` and pushed `Diagnostic`s.

use crate::ast::{BinaryOp, CmpOp, Expr, ExprKind, LogicOp};
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::geometry::Geometry;
use crate::quantity::resolve_unit;
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::types::{Shape, Typing};
use crate::units::Dimension;

/// Inference context. Calls, vectors, and indices are typed in `infer_call`, blocks and `if` in
/// `infer_block`.
///
/// Dimensions are left open only for bare zeros, and types for undeclared quantities and reported errors.
pub struct Inference<'a> {
    pub context: Context<'a>,
    pub scope: &'a Scope,
    pub geometry: Geometry,
    /// Whether undeclared quantities are errors; otherwise they are unconstrained.
    pub report_undeclared: bool,
    /// The type that `return` must have, or `None` where there can be none.
    pub returns: Option<Typing>,
    pub diagnostics: &'a mut Vec<Diagnostic>,
}

impl<'a> Inference<'a> {
    /// Inference outside of a function; undeclared quantities are errors if `scope` is complete.
    pub fn new(
        context: Context<'a>,
        scope: &'a Scope,
        geometry: Geometry,
        diagnostics: &'a mut Vec<Diagnostic>,
    ) -> Self {
        Self {
            context,
            scope,
            geometry,
            report_undeclared: scope.complete,
            returns: None,
            diagnostics,
        }
    }
}

impl Inference<'_> {
    /// Infers the type of `expr`.
    pub fn infer(&mut self, expr: &Expr) -> Typing {
        match &expr.kind {
            ExprKind::Literal { unit: None, value } => {
                Typing::scalar((*value != 0.0).then_some(Dimension::DIMENSIONLESS))
            }
            ExprKind::Literal {
                unit: Some(unit), ..
            } => match resolve_unit(self.context.source, unit) {
                Ok(quantity) => Typing::scalar(Some(quantity.dimension)),
                Err(diagnostics) => {
                    self.diagnostics.extend(diagnostics);
                    Typing::Unknown
                }
            },
            ExprKind::Bool(_) => Typing::Bool,
            ExprKind::Symbol(name) => self.symbol(name, expr.span),
            ExprKind::Neg(inner) => {
                let ty = self.infer(inner);
                self.numeric("-", ty, inner.span)
            }
            ExprKind::Not(inner) => self.condition("!", inner),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinaryOp::Add | BinaryOp::Sub => {
                    let operation = if *op == BinaryOp::Add { "+" } else { "-" };
                    let ty = self.matching(operation, lhs, rhs);
                    self.numeric(operation, ty, expr.span)
                }
                BinaryOp::Mul | BinaryOp::Div => self.product(expr, *op, lhs, rhs),
            },
            ExprKind::Pow { base, exponent } => {
                let ty = self.factor(base);
                let Some(dimension) = self.scalar("^", ty, base.span) else {
                    return Typing::Unknown;
                };
                if *exponent == 0 {
                    return Typing::scalar(Some(Dimension::DIMENSIONLESS));
                }
                self.derived(expr, Shape::Scalar, dimension, |d| d.checked_pow(*exponent))
            }
            ExprKind::Call { function, args } => self.call(expr, function, args),
            ExprKind::Compare { op, lhs, rhs } => {
                self.comparison(*op, lhs, rhs);
                Typing::Bool
            }
            ExprKind::Logic { op, lhs, rhs } => {
                let operation = match op {
                    LogicOp::And => "&&",
                    LogicOp::Or => "||",
                };
                self.condition(operation, lhs);
                self.condition(operation, rhs)
            }
            ExprKind::Vector(items) => self.vector(expr, items),
            ExprKind::Index { base, index } => self.index(expr, base, index),
            ExprKind::If(branches) => {
                let returns = self.returns.take();
                let ty = self.conditional(expr, branches);
                self.returns = returns;
                ty
            }
        }
    }

    /// Requires both operands of `operation` to agree and returns their common type.
    pub fn matching(&mut self, operation: &str, lhs: &Expr, rhs: &Expr) -> Typing {
        let (expected, found) = (self.infer(lhs), self.infer(rhs));
        expected.unify(found).unwrap_or_else(|| {
            self.conflict(operation, expected, found, rhs.span);
            Typing::Unknown
        })
    }

    /// Requires two scalars of the same dimension, or two conditions if `op` tests equality, and returns
    /// their common type.
    pub fn comparison(&mut self, op: CmpOp, lhs: &Expr, rhs: &Expr) -> Typing {
        let ty = self.matching(op.symbol(), lhs, rhs);
        let equality = matches!(op, CmpOp::Eq | CmpOp::Ne);
        if !(equality && ty == Typing::Bool) {
            self.scalar(op.symbol(), ty, lhs.span);
        }
        ty
    }

    /// Requires `expr` to be a condition.
    pub fn condition(&mut self, operation: &str, expr: &Expr) -> Typing {
        let found = self.infer(expr);
        if Typing::Bool.unify(found).is_none() {
            self.conflict(operation, Typing::Bool, found, expr.span);
        }
        Typing::Bool
    }

    /// The dimension of a scalar, which is itself `None` if any will do. Reports other types.
    pub fn scalar(&mut self, operation: &str, ty: Typing, span: Span) -> Option<Option<Dimension>> {
        match ty {
            Typing::Tensor(Shape::Scalar, dimension) => Some(dimension),
            Typing::Unknown => None,
            Typing::Bool | Typing::Tensor(..) => {
                self.conflict(operation, Typing::scalar(None), ty, span);
                None
            }
        }
    }

    fn numeric(&mut self, operation: &str, ty: Typing, span: Span) -> Typing {
        if ty == Typing::Bool {
            self.conflict(operation, Typing::scalar(None), ty, span);
            return Typing::Unknown;
        }
        ty
    }

    fn symbol(&mut self, name: &str, span: Span) -> Typing {
        if let Some(symbol) = self.scope.symbols.get(name) {
            return Typing::from(symbol.ty);
        }
        if self.report_undeclared {
            let error = unresolved(name, "quantity");
            self.diagnostics.push(Diagnostic::new(error, span));
        }
        Typing::Unknown
    }

    /// Infers an operand of `*`, `/`, or `^`, where any unconstrained bare-zero expression is clamped
    /// to dimensionless: leaving it open would hide mismatches like `(0 + 0) * (1 kg) = 1 m`.
    fn factor(&mut self, expr: &Expr) -> Typing {
        match self.infer(expr) {
            Typing::Tensor(shape, None) => Typing::Tensor(shape, Some(Dimension::DIMENSIONLESS)),
            ty => ty,
        }
    }

    fn product(&mut self, expr: &Expr, op: BinaryOp, lhs: &Expr, rhs: &Expr) -> Typing {
        let (left, right) = (self.factor(lhs), self.factor(rhs));
        let operation = if op == BinaryOp::Mul { "*" } else { "/" };
        let left = self.numeric(operation, left, lhs.span);
        let right = self.numeric(operation, right, rhs.span);
        if op == BinaryOp::Div && self.scalar(operation, right, rhs.span).is_none() {
            return Typing::Unknown;
        }
        let (Typing::Tensor(a, left), Typing::Tensor(b, right)) = (left, right) else {
            return Typing::Unknown;
        };
        let Some(shape) = a.product(b) else {
            let reason = format!("{a} and {b} cannot be multiplied; use `dot` or `cross`");
            return self.invalid(expr, reason);
        };
        let (Some(left), Some(right)) = (left, right) else {
            return Typing::Tensor(shape, None);
        };
        self.derived(expr, shape, Some(left), |left| match op {
            BinaryOp::Div => left.checked_div(right),
            _ => left.checked_mul(right),
        })
    }

    /// A tensor whose dimension follows from `dimension`; reports `None` from `derive` as an overflow.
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

    /// Reports that `found` occurs at `span` instead of `expected`.
    pub fn conflict(&mut self, operation: &str, expected: Typing, found: Typing, span: Span) {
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

/// The numeric value of a bare unitless literal, allowing unary minus (`-1`, `--1`).
pub fn literal_number(mut expr: &Expr) -> Option<f64> {
    let mut sign = 1.0;
    while let ExprKind::Neg(inner) = &expr.kind {
        sign = -sign;
        expr = inner;
    }
    match expr.kind {
        ExprKind::Literal { value, unit: None } => Some(sign * value),
        _ => None,
    }
}
