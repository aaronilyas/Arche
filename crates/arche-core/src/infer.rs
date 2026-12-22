//! Dimension inference over expressions, reporting unit mismatches, unknown names, and invalid calls.
//! Inputs: `&Expr`, `&Scope`, `&str` source; outputs: `Option<Dimension>` (`None` is unconstrained) and pushed `Diagnostic`s.

use crate::ast::{BinaryOp, Expr, ExprKind, Ident};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::functions::{lookup, Function};
use crate::quantity::resolve_unit;
use crate::scope::Scope;
use crate::span::Span;
use crate::units::Dimension;

/// Inference context. `None` results come only from bare zeros, undeclared quantities, and reported errors.
pub struct Inference<'a> {
    pub source: &'a str,
    pub scope: &'a Scope,
    /// Whether undeclared quantities are errors; otherwise they are unconstrained.
    pub report_undeclared: bool,
    pub diagnostics: &'a mut Vec<Diagnostic>,
}

impl Inference<'_> {
    /// Infers the dimension of `expr`.
    pub fn infer(&mut self, expr: &Expr) -> Option<Dimension> {
        match &expr.kind {
            ExprKind::Literal { unit: None, value } => {
                (*value != 0.0).then_some(Dimension::DIMENSIONLESS)
            }
            ExprKind::Literal {
                unit: Some(unit), ..
            } => match resolve_unit(self.source, unit) {
                Ok(quantity) => Some(quantity.dimension),
                Err(diagnostics) => {
                    self.diagnostics.extend(diagnostics);
                    None
                }
            },
            ExprKind::Symbol(name) => self.symbol(name, expr.span),
            ExprKind::Neg(inner) => self.infer(inner),
            ExprKind::Binary { op, lhs, rhs } => match op {
                BinaryOp::Add => self.matching("+", lhs, rhs),
                BinaryOp::Sub => self.matching("-", lhs, rhs),
                BinaryOp::Mul => {
                    let (lhs, rhs) = (self.factor(lhs), self.factor(rhs));
                    self.checked(expr, lhs?.checked_mul(rhs?))
                }
                BinaryOp::Div => {
                    let (lhs, rhs) = (self.factor(lhs), self.factor(rhs));
                    self.checked(expr, lhs?.checked_div(rhs?))
                }
            },
            ExprKind::Pow { base, exponent } => {
                let base = self.factor(base);
                if *exponent == 0 {
                    return Some(Dimension::DIMENSIONLESS);
                }
                self.checked(expr, base?.checked_pow(*exponent))
            }
            ExprKind::Call { function, args } => self.call(expr, function, args),
        }
    }

    /// Requires both operands of `operation` to agree and returns their common dimension.
    pub fn matching(&mut self, operation: &str, lhs: &Expr, rhs: &Expr) -> Option<Dimension> {
        match (self.infer(lhs), self.infer(rhs)) {
            (Some(expected), Some(found)) if expected != found => {
                self.mismatch(operation, expected, found, rhs.span);
                None
            }
            (lhs, rhs) => lhs.or(rhs),
        }
    }

    /// Reports a unit mismatch at `span`.
    pub fn mismatch(&mut self, operation: &str, expected: Dimension, found: Dimension, span: Span) {
        let error = ArcheError::UnitMismatch {
            operation: operation.to_owned(),
            expected,
            found,
            distance: expected.l1_distance(found),
        };
        self.diagnostics.push(Diagnostic::new(error, span));
    }

    fn symbol(&mut self, name: &str, span: Span) -> Option<Dimension> {
        if let Some(symbol) = self.scope.symbols.get(name) {
            return symbol.dimension;
        }
        if self.report_undeclared {
            self.unresolved(name, "quantity", span);
        }
        None
    }

    /// Infers an operand of `*`, `/`, or `^`, where a bare zero is an ordinary dimensionless number:
    /// leaving it unconstrained would hide the mismatch in `0 * a = b`.
    fn factor(&mut self, expr: &Expr) -> Option<Dimension> {
        let mut inner = expr;
        while let ExprKind::Neg(operand) = &inner.kind {
            inner = operand;
        }
        match inner.kind {
            ExprKind::Literal { unit: None, .. } => Some(Dimension::DIMENSIONLESS),
            _ => self.infer(inner),
        }
    }

    fn call(&mut self, expr: &Expr, function: &Ident, args: &[Expr]) -> Option<Dimension> {
        let Some(builtin) = lookup(&function.name) else {
            self.unresolved(&function.name, "function", function.span);
            args.iter().for_each(|arg| {
                self.infer(arg);
            });
            return None;
        };
        let [arg] = args else {
            args.iter().for_each(|arg| {
                self.infer(arg);
            });
            let count = args.len();
            self.invalid(
                expr,
                format!("`{}` takes 1 argument, found {count}", function.name),
            );
            return None;
        };
        let dimension = self.infer(arg);
        match builtin {
            Function::Transcendental(_) => {
                if let Some(found) = dimension.filter(|d| !d.is_dimensionless()) {
                    self.mismatch(&function.name, Dimension::DIMENSIONLESS, found, arg.span);
                }
                Some(Dimension::DIMENSIONLESS)
            }
            Function::Abs => dimension,
            Function::Sqrt => {
                let exponents = dimension?.exponents();
                if exponents.iter().any(|exponent| exponent % 2 != 0) {
                    let reason = format!("`{}` has no square root dimension", dimension?);
                    self.invalid(expr, reason);
                    return None;
                }
                Some(Dimension::new(exponents.map(|exponent| exponent / 2)))
            }
            Function::Derivative(by) => self.checked(expr, dimension?.checked_div(by)),
        }
    }

    fn checked(&mut self, expr: &Expr, dimension: Option<Dimension>) -> Option<Dimension> {
        if dimension.is_none() {
            self.invalid(expr, "dimension exponent overflow".to_owned());
        }
        dimension
    }

    fn invalid(&mut self, expr: &Expr, reason: String) {
        let error = ArcheError::InvalidExpression {
            expression: expr.span.slice(self.source).to_owned(),
            reason,
        };
        self.diagnostics.push(Diagnostic::new(error, expr.span));
    }

    fn unresolved(&mut self, name: &str, expected: &str, span: Span) {
        let error = ArcheError::UnresolvedName {
            name: name.to_owned(),
            expected: expected.to_owned(),
        };
        self.diagnostics.push(Diagnostic::new(error, span));
    }
}
