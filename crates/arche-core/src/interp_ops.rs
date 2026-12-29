//! Checked `int` and `rat` arithmetic, type-directed value coercion, and mixed binary dispatch for `Interpreter`.
//! Inputs: `Value<A::Scalar>`, `BinaryOp`, optional `&ValueType`; outputs: `Outcome<Value<S>>`, `Outcome<i64>`, `Outcome<Rat>`.

use crate::algebra::{combine, Algebra, Outcome, Tensor, Value};
use crate::ast::{BinaryOp, Expr, ExprKind};
use crate::interp::Interpreter;
use crate::rational::Rat;
use crate::span::Span;
use crate::types::{Shape, ValueType};

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub fn eval_coerced(&mut self, expr: &'a Expr, target: Option<&ValueType>) -> Outcome<Value<A::Scalar>> {
        match (&expr.kind, target) {
            (ExprKind::Vector(items), Some(ValueType::List(elem_ty))) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.eval_coerced(item, Some(elem_ty))?);
                }
                return Ok(Value::List {
                    elem_ty: Some((**elem_ty).clone()),
                    items: out,
                });
            }
            (ExprKind::Tuple(items), Some(ValueType::Tuple(tys))) if items.len() == tys.len() => {
                let mut out = Vec::with_capacity(items.len());
                for (item, ty) in items.iter().zip(tys) {
                    out.push(self.eval_coerced(item, Some(ty))?);
                }
                return Ok(Value::Tuple(out));
            }
            (ExprKind::If(branches), exp) => return self.branch_value_expected(expr, branches, exp),
            (ExprKind::Match(m), exp) => {
                return self.match_value_expected(expr, &m.scrutinee, &m.arms, exp);
            }
            (ExprKind::Block(block), exp) => return self.block_value_expected(expr, block, exp),
            (ExprKind::Derive(db), exp) => return self.derive_value_expected(db, exp),
            _ => {}
        }
        let val = self.eval(expr)?;
        match target {
            Some(ty) => self.coerce_value(expr.span, val, ty),
            None => Ok(val),
        }
    }

    pub(crate) fn shallow_value_type(&self, val: &Value<A::Scalar>) -> Option<ValueType> {
        Some(match val {
            Value::Bool(_) => ValueType::Bool,
            Value::Int(_) => ValueType::Int,
            Value::Rat(_) => ValueType::Rat,
            Value::Complex(_, _) => ValueType::Complex(Default::default()),
            Value::Struct { name, .. } => ValueType::Struct(name.clone()),
            Value::Enum { name, .. } => ValueType::Enum(name.clone()),
            Value::System(sv) => ValueType::System(sv.name.clone()),
            Value::Network(n) => ValueType::Network(n.clone()),
            Value::Molecule(m) => ValueType::Molecule(m.clone()),
            Value::Species(n, s) => ValueType::Species(Box::new((n.clone(), s.clone()))),
            Value::List { elem_ty, items } => {
                let et = elem_ty
                    .clone()
                    .or_else(|| self.shallow_value_type(items.first()?))?;
                ValueType::List(Box::new(et))
            }
            Value::Tuple(items) => ValueType::Tuple(
                items.iter().map(|i| self.shallow_value_type(i)).collect::<Option<Vec<_>>>()?,
            ),
            Value::Tensor(_) | Value::FnRef(_) | Value::Closure(_) => return None,
        })
    }

    /// O(1) boundary coercion applied by `settle` using the resolved `TypeTable` target.
    pub(crate) fn coerce_shallow(
        &mut self,
        span: Span,
        val: Value<A::Scalar>,
        target: &ValueType,
    ) -> Outcome<Value<A::Scalar>> {
        match (target, val) {
            (ValueType::Rat, Value::Int(n)) => Ok(Value::Rat(Rat::from_int(i128::from(n)))),
            (ValueType::Complex(_), Value::Int(n)) => Ok(Value::Complex(
                self.algebra.number(n as f64, span),
                self.algebra.number(0.0, span),
            )),
            (ValueType::Complex(_), Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.into_iter().next().ok_or_else(|| self.ill_typed(span))?;
                Ok(Value::Complex(s, self.algebra.number(0.0, span)))
            }
            (ValueType::List(elem), Value::List { elem_ty: None, items }) => Ok(Value::List {
                elem_ty: Some((**elem).clone()),
                items,
            }),
            (ValueType::Int | ValueType::Rat, v @ Value::Tensor(_)) => {
                self.coerce_value(span, v, target)
            }
            (_, other) => Ok(other),
        }
    }

    pub fn coerce_value(
        &mut self,
        span: Span,
        val: Value<A::Scalar>,
        target: &ValueType,
    ) -> Outcome<Value<A::Scalar>> {
        let dummy = Expr { kind: ExprKind::Bool(false), span };
        match (target, val) {
            (ValueType::Int, Value::Int(n)) => Ok(Value::Int(n)),
            (ValueType::Int, Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(span))?;
                let v = self.algebra.concrete(&dummy, s)?.value;
                self.f64_to_i64(span, v).map(Value::Int)
            }
            (ValueType::Rat, Value::Rat(r)) => Ok(Value::Rat(r)),
            (ValueType::Rat, Value::Int(n)) => Ok(Value::Rat(Rat::from_int(i128::from(n)))),
            (ValueType::Rat, Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(span))?;
                let v = self.algebra.concrete(&dummy, s)?.value;
                self.f64_to_i64(span, v).map(|n| Value::Rat(Rat::from_int(i128::from(n))))
            }
            (ValueType::Complex(_), Value::Complex(r, i)) => Ok(Value::Complex(r, i)),
            (ValueType::Complex(_), Value::Int(n)) => Ok(Value::Complex(
                self.algebra.number(n as f64, span),
                self.algebra.number(0.0, span),
            )),
            (ValueType::Complex(_), Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.into_iter().next().ok_or_else(|| self.ill_typed(span))?;
                Ok(Value::Complex(s, self.algebra.number(0.0, span)))
            }
            (ValueType::List(elem_ty), Value::List { elem_ty: existing, items }) => {
                if existing.as_ref() == Some(elem_ty.as_ref()) {
                    return Ok(Value::List { elem_ty: existing, items });
                }
                let coerced = items
                    .into_iter()
                    .map(|v| self.coerce_value(span, v, elem_ty))
                    .collect::<Outcome<_>>()?;
                Ok(Value::List { elem_ty: Some((**elem_ty).clone()), items: coerced })
            }
            (ValueType::List(elem_ty), Value::Tensor(t)) if matches!(t.shape, Shape::Vector(_)) => {
                let coerced = t
                    .items
                    .into_iter()
                    .map(|s| self.coerce_value(span, Value::Tensor(Tensor::scalar(s)), elem_ty))
                    .collect::<Outcome<_>>()?;
                Ok(Value::List { elem_ty: Some((**elem_ty).clone()), items: coerced })
            }
            (ValueType::Tuple(tys), Value::Tuple(vals)) if tys.len() == vals.len() => vals
                .into_iter()
                .zip(tys)
                .map(|(v, ty)| self.coerce_value(span, v, ty))
                .collect::<Outcome<_>>()
                .map(Value::Tuple),
            (_, other) => Ok(other),
        }
    }

    pub fn f64_to_i64(&self, span: Span, value: f64) -> Outcome<i64> {
        if !value.is_finite() || value.fract() != 0.0 || value.abs() > 9_007_199_254_740_992.0 {
            return Err(self.algebra.fail(span, format!("{value} is not an exact integer")));
        }
        Ok(value as i64)
    }

    pub fn scalar_to_i64(&mut self, expr: &Expr, val: Value<A::Scalar>) -> Outcome<i64> {
        match val {
            Value::Int(n) => Ok(n),
            Value::Tensor(t) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(expr.span))?;
                let v = self.algebra.concrete(expr, s)?.value;
                self.f64_to_i64(expr.span, v)
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub fn eval_binary_values(
        &mut self,
        node: &Expr,
        op: BinaryOp,
        lhs: Value<A::Scalar>,
        rhs: Value<A::Scalar>,
    ) -> Outcome<Value<A::Scalar>> {
        match (lhs, rhs) {
            (Value::Int(a), Value::Int(b)) => self.int_bin(node.span, op, a, b).map(Value::Int),
            (Value::Int(a), other @ Value::Tensor(_)) => {
                let b = self.scalar_to_i64(node, other)?;
                self.int_bin(node.span, op, a, b).map(Value::Int)
            }
            (other @ Value::Tensor(_), Value::Int(b)) => {
                let a = self.scalar_to_i64(node, other)?;
                self.int_bin(node.span, op, a, b).map(Value::Int)
            }
            (Value::Rat(a), Value::Rat(b)) => self.rat_bin(node.span, op, a, b).map(Value::Rat),
            (Value::Rat(a), other @ (Value::Int(_) | Value::Tensor(_))) => {
                let b = Rat::from_int(i128::from(self.scalar_to_i64(node, other)?));
                self.rat_bin(node.span, op, a, b).map(Value::Rat)
            }
            (other @ (Value::Int(_) | Value::Tensor(_)), Value::Rat(b)) => {
                let a = Rat::from_int(i128::from(self.scalar_to_i64(node, other)?));
                self.rat_bin(node.span, op, a, b).map(Value::Rat)
            }
            (Value::Complex(ar, ai), Value::Complex(br, bi)) => {
                self.complex_bin(node, op, (ar, ai), (br, bi))
            }
            (Value::Complex(ar, ai), Value::Tensor(t)) if t.shape == Shape::Scalar => {
                let s = t.items.into_iter().next().ok_or_else(|| self.ill_typed(node.span))?;
                let z = self.algebra.number(0.0, node.span);
                self.complex_bin(node, op, (ar, ai), (s, z))
            }
            (Value::Tensor(t), Value::Complex(br, bi)) if t.shape == Shape::Scalar => {
                let s = t.items.into_iter().next().ok_or_else(|| self.ill_typed(node.span))?;
                let z = self.algebra.number(0.0, node.span);
                self.complex_bin(node, op, (s, z), (br, bi))
            }
            (Value::Tensor(a), Value::Tensor(b)) => {
                combine(&mut self.algebra, node, op, a, b).map(Value::Tensor)
            }
            _ => Err(self.ill_typed(node.span)),
        }
    }

    pub fn int_bin(&self, span: Span, op: BinaryOp, a: i64, b: i64) -> Outcome<i64> {
        let res = match op {
            BinaryOp::Add => a.checked_add(b),
            BinaryOp::Sub => a.checked_sub(b),
            BinaryOp::Mul => a.checked_mul(b),
            BinaryOp::Div if b == 0 => {
                return Err(self.algebra.fail(span, "division by zero".to_owned()))
            }
            BinaryOp::Div => a.checked_div(b),
            BinaryOp::Mod if b == 0 => {
                return Err(self.algebra.fail(span, "modulo by zero".to_owned()))
            }
            BinaryOp::Mod => a.checked_rem(b),
        };
        res.ok_or_else(|| self.algebra.fail(span, "integer overflow".to_owned()))
    }

    pub fn int_pow(&self, span: Span, base: i64, exp: i64) -> Outcome<i64> {
        let Ok(e) = u32::try_from(exp) else {
            let reason = if exp < 0 {
                "negative exponent on `int` is not an integer; use `float(...)` or `rat(...)`"
            } else {
                "integer exponent overflow"
            };
            return Err(self.algebra.fail(span, reason.to_owned()));
        };
        base.checked_pow(e)
            .ok_or_else(|| self.algebra.fail(span, "integer overflow".to_owned()))
    }

    pub fn rat_bin(&self, span: Span, op: BinaryOp, a: Rat, b: Rat) -> Outcome<Rat> {
        if op == BinaryOp::Div && b.is_zero() {
            return Err(self.algebra.fail(span, "division by zero".to_owned()));
        }
        let res = match op {
            BinaryOp::Add => a.checked_add(b),
            BinaryOp::Sub => a.checked_sub(b),
            BinaryOp::Mul => a.checked_mul(b),
            BinaryOp::Div => a.checked_div(b),
            BinaryOp::Mod => return Err(self.algebra.fail(span, "`%` is not defined on `rat`".to_owned())),
        };
        res.ok_or_else(|| self.algebra.fail(span, "rational arithmetic overflow".to_owned()))
    }
}
