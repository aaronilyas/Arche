//! Type inference for binary arithmetic (`+`, `-`, `*`, `/`, `%`) and compile-time rational exponent extraction.
//! Inputs: `&Expr` operands and `BinaryOp`; outputs: `Typing`, `Option<f64>`, `Option<DimExp>`.

use crate::ast::{BinaryOp, Expr, ExprKind};
use crate::dim_exp::DimExp;
use crate::infer::Inference;
use crate::rational::Rat;
use crate::span::Span;
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;

impl Inference<'_> {
    /// Clamps bare-zero wildcard expressions in multiplicative/power ops so `(0 + 0) * 1 kg = 1 m` fails.
    pub fn factor(&mut self, expr: &Expr) -> Typing {
        match self.infer(expr) {
            Typing::ZeroLit => Typing::IntLit,
            Typing::Tensor(shape, None) => Typing::Tensor(shape, Some(Dimension::DIMENSIONLESS)),
            Typing::Complex(None) => Typing::Complex(Some(Dimension::DIMENSIONLESS)),
            ty => ty,
        }
    }

    pub fn binary_op(&mut self, expr: &Expr, op: BinaryOp, lhs: &Expr, rhs: &Expr) -> Typing {
        let (left, right) = match op {
            BinaryOp::Mul | BinaryOp::Div => (self.factor(lhs), self.factor(rhs)),
            _ => (self.infer(lhs), self.infer(rhs)),
        };
        let res = self.binary_types(expr, op, left, lhs.span, right, rhs.span);
        match &res {
            Typing::Int => {
                self.concretize(lhs, &ValueType::Int);
                self.concretize(rhs, &ValueType::Int);
            }
            Typing::Rat => {
                self.concretize(lhs, &ValueType::Rat);
                self.concretize(rhs, &ValueType::Rat);
            }
            Typing::Complex(Some(d)) if matches!(op, BinaryOp::Add | BinaryOp::Sub) => {
                let vt = ValueType::Complex(*d);
                self.concretize(lhs, &vt);
                self.concretize(rhs, &vt);
            }
            Typing::Tensor(shape, Some(d))
                if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mod) =>
            {
                let vt = ValueType::new(*shape, *d);
                self.concretize(lhs, &vt);
                self.concretize(rhs, &vt);
            }
            _ => {}
        }
        res
    }

    pub fn binary_types(
        &mut self,
        expr: &Expr,
        op: BinaryOp,
        left: Typing,
        lspan: Span,
        right: Typing,
        rspan: Span,
    ) -> Typing {
        match op {
            BinaryOp::Add | BinaryOp::Sub => self.add_sub_types(op.symbol(), left, lspan, right, rspan),
            BinaryOp::Mul | BinaryOp::Div => self.product_types(expr, op, left, lspan, right, rspan),
            BinaryOp::Mod => self.mod_types(left, lspan, right, rspan),
        }
    }

    fn add_sub_types(
        &mut self,
        op: &str,
        left: Typing,
        lspan: Span,
        right: Typing,
        rspan: Span,
    ) -> Typing {
        if let Some(res) = self.mixed_complex_add(op, &left, &right, rspan) {
            return res;
        }
        let unified = left.unify(&right).unwrap_or_else(|| {
            self.conflict(op, &left, &right, rspan);
            Typing::Unknown
        });
        self.numeric(op, unified, lspan.to(rspan))
    }

    fn mixed_complex_add(&mut self, op: &str, a: &Typing, b: &Typing, rspan: Span) -> Option<Typing> {
        let (cdim, sdim) = match (a, b) {
            (Typing::Complex(c), Typing::Tensor(Shape::Scalar, s))
            | (Typing::Tensor(Shape::Scalar, s), Typing::Complex(c)) => (*c, *s),
            _ => return None,
        };
        match (cdim, sdim) {
            (Some(c), Some(s)) if c != s => {
                self.conflict(op, &Typing::Complex(Some(c)), &Typing::Complex(Some(s)), rspan);
                Some(Typing::Unknown)
            }
            (c, s) => Some(Typing::Complex(c.or(s))),
        }
    }

    fn mod_types(&mut self, left: Typing, lspan: Span, right: Typing, rspan: Span) -> Typing {
        use Typing::*;
        match (&left, &right) {
            (Unknown, _) | (_, Unknown) => Unknown,
            (IntLit | ZeroLit, IntLit | ZeroLit) => IntLit,
            (Int | IntLit | ZeroLit, Int) | (Int, IntLit | ZeroLit) => Int,
            _ => {
                let unified = left.unify(&right).unwrap_or_else(|| {
                    self.conflict("%", &left, &right, rspan);
                    Unknown
                });
                match self.scalar("%", &unified, lspan) {
                    Some(d) => Typing::scalar(d),
                    None => Unknown,
                }
            }
        }
    }

    fn product_types(
        &mut self,
        expr: &Expr,
        op: BinaryOp,
        left: Typing,
        lspan: Span,
        right: Typing,
        rspan: Span,
    ) -> Typing {
        use Typing::*;
        let operation = op.symbol();
        let norm = |ty: Typing| if ty == ZeroLit { IntLit } else { ty };
        let left = norm(self.numeric(operation, left, lspan));
        let right = norm(self.numeric(operation, right, rspan));
        match (&left, &right) {
            (Unknown, _) | (_, Unknown) => return Unknown,
            (Int, Int) | (Int, IntLit) | (IntLit, Int) => return Int,
            (Rat, Rat) | (Rat, IntLit) | (IntLit, Rat) => return Rat,
            (IntLit, IntLit) => {
                return if op == BinaryOp::Mul {
                    IntLit
                } else {
                    Typing::scalar(Some(Dimension::DIMENSIONLESS))
                };
            }
            (Int, _) | (_, Int) | (Rat, _) | (_, Rat) => {
                self.conflict(operation, &left, &right, rspan);
                return Unknown;
            }
            _ => {}
        }
        if matches!(left, Complex(_)) || matches!(right, Complex(_)) {
            return self.complex_product(expr, op, left, lspan, right, rspan);
        }
        let to_tensor = |t: Typing| match t {
            IntLit | ZeroLit => Tensor(Shape::Scalar, Some(Dimension::DIMENSIONLESS)),
            other => other,
        };
        let (left, right) = (to_tensor(left), to_tensor(right));
        if op == BinaryOp::Div && self.scalar(operation, &right, rspan).is_none() {
            return Unknown;
        }
        let (Tensor(a, left), Tensor(b, right)) = (left, right) else {
            return Unknown;
        };
        let Some(shape) = a.product(b) else {
            let reason = format!("{a} and {b} cannot be multiplied; use `dot` or `cross`");
            return self.invalid(expr, reason);
        };
        let (Some(left), Some(right)) = (left, right) else {
            return Tensor(shape, None);
        };
        self.derived(expr, shape, Some(left), |left| match op {
            BinaryOp::Div => left.checked_div(right),
            _ => left.checked_mul(right),
        })
    }

    fn complex_product(
        &mut self,
        expr: &Expr,
        op: BinaryOp,
        left: Typing,
        lspan: Span,
        right: Typing,
        rspan: Span,
    ) -> Typing {
        use Typing::*;
        let operation = op.symbol();
        let ldim = match left {
            Complex(d) | Tensor(Shape::Scalar, d) => d,
            IntLit | ZeroLit => Some(Dimension::DIMENSIONLESS),
            _ => {
                self.conflict(operation, &Complex(None), &left, lspan);
                return Unknown;
            }
        };
        let rdim = match right {
            Complex(d) | Tensor(Shape::Scalar, d) => d,
            IntLit | ZeroLit => Some(Dimension::DIMENSIONLESS),
            _ => {
                self.conflict(operation, &Complex(None), &right, rspan);
                return Unknown;
            }
        };
        let (Some(ld), Some(rd)) = (ldim, rdim) else {
            return Complex(None);
        };
        match if op == BinaryOp::Div { ld.checked_div(rd) } else { ld.checked_mul(rd) } {
            Some(d) => Complex(Some(d)),
            None => self.invalid(expr, "dimension exponent overflow".to_owned()),
        }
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
        ExprKind::Literal { value, unit: None, .. } => Some(sign * value),
        _ => None,
    }
}

/// Extracts a compile-time rational exponent `DimExp` from constant expressions like `2`, `-1`, `3/2`, `0.5`, `rat(3, 2)`.
pub fn static_rational_exp(expr: &Expr) -> Option<DimExp> {
    match &expr.kind {
        ExprKind::Literal { raw_int: Some(n), unit: None, .. } => {
            DimExp::new(i32::try_from(*n).ok()?, 1)
        }
        ExprKind::Literal { value, unit: None, .. } => {
            let r = Rat::from_decimal_str(&format!("{value}"))?;
            DimExp::new(i32::try_from(r.num()).ok()?, i32::try_from(r.den()).ok()?)
        }
        ExprKind::Neg(inner) => static_rational_exp(inner)?.checked_neg(),
        ExprKind::Binary { op: BinaryOp::Div, lhs, rhs } => {
            let a = static_rational_exp(lhs)?;
            let b = static_rational_exp(rhs)?;
            if b.is_zero() {
                return None;
            }
            let num = i32::from(a.num()).checked_mul(i32::from(b.den()))?;
            let den = i32::from(a.den()).checked_mul(i32::from(b.num()))?;
            DimExp::new(num, den)
        }
        ExprKind::Call { function, args } if function.name == "rat" => match args.as_slice() {
            [a] => static_rational_exp(a),
            [a, b] => {
                let n = static_rational_exp(a)?.as_int()?;
                let d = static_rational_exp(b)?.as_int()?;
                DimExp::new(i32::from(n), i32::from(d))
            }
            _ => None,
        },
        _ => None,
    }
}
