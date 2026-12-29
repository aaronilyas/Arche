//! Ordered comparisons and structural equality across all `Value<S>` variants for `Interpreter`.
//! Inputs: `CmpOp`, operand `&Expr`s and `Value<A::Scalar>`s; output: `Outcome<bool>`.

use crate::algebra::{Algebra, Outcome, Value};
use crate::ast::{CmpOp, Expr};
use crate::interp::Interpreter;
use crate::rational::Rat;
use crate::types::Shape;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub fn compare_values(
        &mut self,
        op: CmpOp,
        lhs: &Expr,
        rhs: &Expr,
        a: Value<A::Scalar>,
        b: Value<A::Scalar>,
    ) -> Outcome<bool> {
        if matches!(op, CmpOp::Eq | CmpOp::Ne) {
            let eq = self.values_equal(lhs, rhs, &a, &b)?;
            return Ok(if op == CmpOp::Eq { eq } else { !eq });
        }
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => Ok(ord_cmp(op, x.cmp(&y))),
            (Value::Int(x), y @ Value::Tensor(_)) => {
                let y = self.scalar_to_i64(rhs, y)?;
                Ok(ord_cmp(op, x.cmp(&y)))
            }
            (x @ Value::Tensor(_), Value::Int(y)) => {
                let x = self.scalar_to_i64(lhs, x)?;
                Ok(ord_cmp(op, x.cmp(&y)))
            }
            (Value::Rat(x), Value::Rat(y)) => Ok(ord_cmp(op, x.cmp(&y))),
            (Value::Rat(x), y @ (Value::Int(_) | Value::Tensor(_))) => {
                let y = Rat::from_int(i128::from(self.scalar_to_i64(rhs, y)?));
                Ok(ord_cmp(op, x.cmp(&y)))
            }
            (x @ (Value::Int(_) | Value::Tensor(_)), Value::Rat(y)) => {
                let x = Rat::from_int(i128::from(self.scalar_to_i64(lhs, x)?));
                Ok(ord_cmp(op, x.cmp(&y)))
            }
            (Value::Tensor(x), Value::Tensor(y)) => {
                let (Some(x), Some(y)) = (x.items.first(), y.items.first()) else {
                    return Err(self.ill_typed(lhs.span));
                };
                let (x, y) = (self.algebra.concrete(lhs, x)?.value, self.algebra.concrete(rhs, y)?.value);
                Ok(match op {
                    CmpOp::Lt => x < y,
                    CmpOp::Le => x <= y,
                    CmpOp::Gt => x > y,
                    CmpOp::Ge => x >= y,
                    CmpOp::Eq => x == y,
                    CmpOp::Ne => x != y,
                })
            }
            _ => Err(self.ill_typed(rhs.span)),
        }
    }

    pub fn values_equal(
        &mut self,
        lhs: &Expr,
        rhs: &Expr,
        a: &Value<A::Scalar>,
        b: &Value<A::Scalar>,
    ) -> Outcome<bool> {
        match (a, b) {
            (Value::Bool(x), Value::Bool(y)) => Ok(x == y),
            (Value::Int(x), Value::Int(y)) => Ok(x == y),
            (Value::Int(x), Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(rhs.span))?;
                let v = self.algebra.concrete(rhs, s)?.value;
                Ok(i64_eq_f64(*x, v))
            }
            (Value::Tensor(t), Value::Int(x)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(lhs.span))?;
                let v = self.algebra.concrete(lhs, s)?.value;
                Ok(i64_eq_f64(*x, v))
            }
            (Value::Rat(x), Value::Rat(y)) => Ok(x == y),
            (Value::Rat(x), Value::Int(y)) | (Value::Int(y), Value::Rat(x)) => {
                Ok(*x == Rat::from_int(i128::from(*y)))
            }
            (Value::Rat(x), Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(rhs.span))?;
                let v = self.algebra.concrete(rhs, s)?.value;
                Ok(self.f64_to_i64(rhs.span, v).ok().is_some_and(|n| *x == Rat::from_int(i128::from(n))))
            }
            (Value::Tensor(t), Value::Rat(x)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(lhs.span))?;
                let v = self.algebra.concrete(lhs, s)?.value;
                Ok(self.f64_to_i64(lhs.span, v).ok().is_some_and(|n| *x == Rat::from_int(i128::from(n))))
            }
            (Value::Tensor(x), Value::Tensor(y)) if x.shape == y.shape => {
                for (xi, yi) in x.items.iter().zip(&y.items) {
                    if self.algebra.concrete(lhs, xi)?.value != self.algebra.concrete(rhs, yi)?.value {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Value::Complex(ar, ai), Value::Complex(br, bi)) => Ok(
                self.algebra.concrete(lhs, ar)?.value == self.algebra.concrete(rhs, br)?.value
                    && self.algebra.concrete(lhs, ai)?.value == self.algebra.concrete(rhs, bi)?.value,
            ),
            (Value::Complex(ar, ai), Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(rhs.span))?;
                Ok(self.algebra.concrete(lhs, ar)?.value == self.algebra.concrete(rhs, s)?.value
                    && self.algebra.concrete(lhs, ai)?.value == 0.0)
            }
            (Value::Tensor(t), Value::Complex(br, bi)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(lhs.span))?;
                Ok(self.algebra.concrete(lhs, s)?.value == self.algebra.concrete(rhs, br)?.value
                    && self.algebra.concrete(rhs, bi)?.value == 0.0)
            }
            (Value::Tuple(xs), Value::Tuple(ys))
            | (Value::List { items: xs, .. }, Value::List { items: ys, .. }) => {
                if xs.len() != ys.len() {
                    return Ok(false);
                }
                for (x, y) in xs.iter().zip(ys) {
                    if !self.values_equal(lhs, rhs, x, y)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (Value::Struct { name: n1, fields: f1 }, Value::Struct { name: n2, fields: f2 }) => {
                if n1 != n2 || f1.len() != f2.len() {
                    return Ok(false);
                }
                for ((k1, v1), (k2, v2)) in f1.iter().zip(f2.iter()) {
                    if k1 != k2 || !self.values_equal(lhs, rhs, v1, v2)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (
                Value::Enum { name: n1, variant: v1, fields: f1 },
                Value::Enum { name: n2, variant: v2, fields: f2 },
            ) => {
                if n1 != n2 || v1 != v2 || f1.len() != f2.len() {
                    return Ok(false);
                }
                for (x, y) in f1.iter().zip(f2) {
                    if !self.values_equal(lhs, rhs, x, y)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => Err(self.ill_typed(rhs.span)),
        }
    }
}

/// Exact mathematical equality between an `i64` and an `f64` without rounding `x` to `f64`.
pub(crate) fn i64_eq_f64(x: i64, v: f64) -> bool {
    v.is_finite()
        && v.fract() == 0.0
        && v >= i64::MIN as f64
        && v < 9_223_372_036_854_775_808.0
        && (v as i64) == x
}

fn ord_cmp(op: CmpOp, ord: std::cmp::Ordering) -> bool {
    match op {
        CmpOp::Lt => ord.is_lt(),
        CmpOp::Le => ord.is_le(),
        CmpOp::Gt => ord.is_gt(),
        CmpOp::Ge => ord.is_ge(),
        CmpOp::Eq => ord.is_eq(),
        CmpOp::Ne => ord.is_ne(),
    }
}
