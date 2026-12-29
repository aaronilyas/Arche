//! Type constructors, numeric casts, and complex/rational projections (`rat`, `complex`, `int`, `float`, `re`, `im`, `conj`, `numer`, `denom`).
//! Inputs: `&Expr` call nodes and argument slices on `Interpreter`; output: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::Expr;
use crate::functions::Function;
use crate::interp::Interpreter;
use crate::rational::Rat;
use crate::types::Shape;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_rat_ctor(&mut self, expr: &Expr, args: &'a [Expr]) -> Outcome<Value<A::Scalar>> {
        if args.len() == 1 {
            return match self.eval(&args[0])? {
                Value::Rat(r) => Ok(Value::Rat(r)),
                v => Ok(Value::Rat(Rat::from_int(i128::from(self.scalar_to_i64(&args[0], v)?)))),
            };
        }
        let num = self.eval(&args[0]).and_then(|v| self.scalar_to_i64(&args[0], v))?;
        let den = self.eval(&args[1]).and_then(|v| self.scalar_to_i64(&args[1], v))?;
        if den == 0 {
            return Err(self.algebra.fail(expr.span, "rational denominator cannot be zero".to_owned()));
        }
        Rat::new(i128::from(num), i128::from(den))
            .map(Value::Rat)
            .ok_or_else(|| self.algebra.fail(expr.span, "rational overflow".to_owned()))
    }

    pub(crate) fn eval_rat_part(&mut self, expr: &Expr, builtin: Function, arg: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let Value::Rat(r) = self.eval(arg)? else { return Err(self.ill_typed(expr.span)) };
        let part = match builtin { Function::Numer => r.num(), _ => r.den() };
        i64::try_from(part)
            .map(Value::Int)
            .map_err(|_| self.algebra.fail(expr.span, "rational component exceeds 64-bit integer".to_owned()))
    }

    pub(crate) fn eval_complex_ctor(&mut self, expr: &Expr, args: &'a [Expr]) -> Outcome<Value<A::Scalar>> {
        if args.len() == 1 {
            return match self.eval(&args[0])? {
                Value::Complex(r, i) => Ok(Value::Complex(r, i)),
                Value::Tensor(t) if t.shape == Shape::Scalar => {
                    let r = t.items.into_iter().next().ok_or_else(|| self.ill_typed(expr.span))?;
                    Ok(Value::Complex(r, self.algebra.number(0.0, expr.span)))
                }
                _ => Err(self.ill_typed(expr.span)),
            };
        }
        let re = self.scalar_arg(&args[0])?;
        let im = self.scalar_arg(&args[1])?;
        Ok(Value::Complex(re, im))
    }

    pub(crate) fn eval_complex_proj(&mut self, expr: &Expr, builtin: Function, arg: &'a Expr) -> Outcome<Value<A::Scalar>> {
        match (builtin, self.eval(arg)?) {
            (Function::Re, Value::Complex(re, _)) => Ok(Value::Tensor(Tensor::scalar(re))),
            (Function::Im, Value::Complex(_, im)) => Ok(Value::Tensor(Tensor::scalar(im))),
            (Function::Conj, Value::Complex(re, im)) => {
                Ok(Value::Complex(re, self.algebra.negate(expr, im)?))
            }
            (Function::Re | Function::Conj, v @ Value::Tensor(_)) => Ok(v),
            (Function::Im, Value::Tensor(_)) => {
                Ok(Value::Tensor(Tensor::scalar(self.algebra.number(0.0, expr.span))))
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn eval_int_cast(&mut self, expr: &Expr, arg: &'a Expr) -> Outcome<Value<A::Scalar>> {
        match self.eval(arg)? {
            Value::Int(n) => Ok(Value::Int(n)),
            Value::Bool(b) => Ok(Value::Int(i64::from(b))),
            Value::Rat(r) => i64::try_from(r.num() / r.den())
                .map(Value::Int)
                .map_err(|_| self.algebra.fail(expr.span, "integer overflow".to_owned())),
            Value::Tensor(t) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(expr.span))?;
                let v = self.algebra.concrete(arg, s)?.value.trunc();
                if !v.is_finite() || v < i64::MIN as f64 || v >= 9_223_372_036_854_775_808.0 {
                    return Err(self.algebra.fail(expr.span, "value out of `int` range".to_owned()));
                }
                Ok(Value::Int(v as i64))
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn eval_float_cast(&mut self, expr: &Expr, arg: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let v = match self.eval(arg)? {
            Value::Int(n) => n as f64,
            Value::Rat(r) => r.to_f64(),
            Value::Tensor(t) if t.shape == Shape::Scalar => return Ok(Value::Tensor(t)),
            _ => return Err(self.ill_typed(expr.span)),
        };
        Ok(Value::Tensor(Tensor::scalar(self.algebra.number(v, expr.span))))
    }
}
