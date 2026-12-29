//! Runtime arithmetic on `f64` components in SI base units, including affine temperature units and STEM built-ins.
//! Inputs: `f64` operands and `UnitExpr`s; outputs: `Outcome<f64>`, reporting overflow, division by zero, and NaN/Inf.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{BinaryOp, Expr, UnitExpr};
use crate::constants;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Halt, Number};
use crate::functions::{Function, Operator};
use crate::geometry::Geometry;
use crate::infer_block::MAX_STEPS;
use crate::quantity::resolve_unit_scale;
use crate::span::Span;

pub struct Numeric<'a> {
    pub source: &'a str,
}

impl Numeric<'_> {
    fn finite(&self, expr: &Expr, value: f64) -> Outcome<f64> {
        if value.is_finite() {
            return Ok(value);
        }
        let reason = if value.is_infinite() {
            "floating-point overflow (value out of f64 range)"
        } else {
            "value is undefined or out of floating-point range"
        };
        Err(self.fail(expr.span, reason.to_owned()))
    }

    fn pow_f64(&self, expr: &Expr, base: f64, exp: f64) -> Outcome<f64> {
        if exp == 0.0 {
            return Ok(1.0);
        }
        if base == 0.0 && exp < 0.0 {
            return Err(self.fail(expr.span, "division by zero".to_owned()));
        }
        let val = if exp.fract() == 0.0
            && exp >= f64::from(i32::MIN)
            && exp <= f64::from(i32::MAX)
        {
            base.powi(exp as i32)
        } else {
            base.powf(exp)
        };
        self.finite(expr, val)
    }
}

impl Algebra for Numeric<'_> {
    type Scalar = f64;

    const MAX_STEPS: usize = MAX_STEPS;

    fn literal(&mut self, expr: &Expr, value: f64, unit: Option<&UnitExpr>) -> Outcome<f64> {
        let converted = match unit {
            Some(unit) => resolve_unit_scale(self.source, unit)
                .map_err(Halt::Invalid)?
                .to_si(value),
            None => value,
        };
        self.finite(expr, converted)
    }

    fn number(&mut self, value: f64, _: Span) -> f64 {
        value
    }

    fn free(&mut self, expr: &Expr, name: &str) -> Outcome<Value<f64>> {
        if let Some(constant) = constants::lookup(name) {
            return Ok(Value::Tensor(Tensor::scalar(constant.value)));
        }
        Err(self.fail(expr.span, format!("`{name}` has no value")))
    }

    fn negate(&mut self, _: &Expr, operand: f64) -> Outcome<f64> {
        Ok(-operand)
    }

    fn binary(&mut self, expr: &Expr, op: BinaryOp, lhs: f64, rhs: f64) -> Outcome<f64> {
        let value = match op {
            BinaryOp::Add => lhs + rhs,
            BinaryOp::Sub => lhs - rhs,
            BinaryOp::Mul => lhs * rhs,
            BinaryOp::Div if rhs == 0.0 => {
                return Err(self.fail(expr.span, "division by zero".to_owned()))
            }
            BinaryOp::Div => lhs / rhs,
            BinaryOp::Mod if rhs == 0.0 => {
                return Err(self.fail(expr.span, "modulo by zero".to_owned()))
            }
            BinaryOp::Mod => lhs % rhs,
        };
        self.finite(expr, value)
    }

    fn power(&mut self, expr: &Expr, base: f64, exponent: f64, _: Option<i8>) -> Outcome<f64> {
        self.pow_f64(expr, base, exponent)
    }

    fn apply(&mut self, expr: &Expr, name: &str, function: Function, arg: f64) -> Outcome<f64> {
        if matches!(name, "ln" | "log10" | "log2") && arg <= 0.0 {
            return Err(self.fail(expr.span, "logarithm of non-positive value".to_owned()));
        }
        let value = match function {
            Function::Transcendental(_) if name == "exp" => arg.exp(),
            Function::Transcendental(function) => function(arg),
            Function::Abs => arg.abs(),
            Function::Sqrt => arg.sqrt(),
            Function::Floor => arg.floor(),
            Function::Ceil => arg.ceil(),
            Function::Round => arg.round(),
            _ => f64::NAN,
        };
        self.finite(expr, value)
    }

    fn apply2(
        &mut self,
        expr: &Expr,
        _: &str,
        function: Function,
        lhs: f64,
        rhs: f64,
    ) -> Outcome<f64> {
        match function {
            Function::Atan2 => self.finite(expr, lhs.atan2(rhs)),
            Function::Min => self.finite(expr, lhs.min(rhs)),
            Function::Max => self.finite(expr, lhs.max(rhs)),
            Function::Pow => self.pow_f64(expr, lhs, rhs),
            _ => Err(self.fail(expr.span, "unsupported binary function".to_owned())),
        }
    }

    fn differentiate(
        &mut self,
        expr: &Expr,
        name: &str,
        _: Operator,
        _: Geometry,
        _: Tensor<f64>,
    ) -> Outcome<Tensor<f64>> {
        let reason = format!("`{name}` needs a field that varies in space or time, not a value");
        Err(self.fail(expr.span, reason))
    }

    fn concrete(&mut self, _: &Expr, scalar: &f64) -> Outcome<Number> {
        Ok(Number::new(*scalar))
    }

    fn recover(&mut self, _: &Expr, _: Geometry) -> Outcome<Value<f64>> {
        Err(Halt::Irreducible)
    }

    fn fail(&self, span: Span, reason: String) -> Halt {
        let expression = span.slice(self.source).to_owned();
        let error = ArcheError::RuntimeFailed { expression, reason };
        Halt::Invalid(vec![Diagnostic::new(error, span)])
    }

    fn exhausted(&self, span: Span, reason: String) -> Halt {
        self.fail(span, reason)
    }

    fn is_numeric(&self) -> bool { true }

    fn norm(&mut self, expr: &Expr, items: Vec<f64>) -> Outcome<f64> {
        let largest = items.iter().fold(0.0, |max: f64, item| max.max(item.abs()));
        if largest == 0.0 {
            return Ok(0.0);
        }
        let squares = items.iter().map(|item| (item / largest).powi(2));
        self.finite(expr, largest * squares.sum::<f64>().sqrt())
    }
}
