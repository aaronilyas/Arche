//! The interpreter's arithmetic on `f64` components in SI base units, used when a function runs.
//! Inputs: `f64` operands; outputs: `Outcome<f64>`, where division by zero and non-finite results are errors.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{BinaryOp, Expr, UnitExpr};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Halt, Number};
use crate::functions::{Function, Operator};
use crate::geometry::Geometry;
use crate::infer_block::MAX_STEPS;
use crate::quantity::resolve_unit;
use crate::span::Span;

pub struct Numeric<'a> {
    pub source: &'a str,
}

impl Numeric<'_> {
    fn finite(&self, expr: &Expr, value: f64) -> Outcome<f64> {
        if value.is_finite() {
            return Ok(value);
        }
        let reason = "value is undefined or out of floating-point range";
        Err(self.fail(expr.span, reason.to_owned()))
    }
}

impl Algebra for Numeric<'_> {
    type Scalar = f64;

    const MAX_STEPS: usize = MAX_STEPS;

    fn literal(&mut self, expr: &Expr, value: f64, unit: Option<&UnitExpr>) -> Outcome<f64> {
        let scale = match unit {
            Some(unit) => {
                resolve_unit(self.source, unit)
                    .map_err(Halt::Invalid)?
                    .value
            }
            None => 1.0,
        };
        self.finite(expr, value * scale)
    }

    fn number(&mut self, value: f64, _: Span) -> f64 {
        value
    }

    fn free(&mut self, expr: &Expr, name: &str) -> Outcome<Value<f64>> {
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
        };
        self.finite(expr, value)
    }

    fn power(&mut self, expr: &Expr, base: f64, exponent: i8) -> Outcome<f64> {
        if base == 0.0 && exponent < 0 {
            return Err(self.fail(expr.span, "division by zero".to_owned()));
        }
        self.finite(expr, base.powi(i32::from(exponent)))
    }

    fn apply(&mut self, expr: &Expr, name: &str, function: Function, arg: f64) -> Outcome<f64> {
        let value = match function {
            // Statically, an underflow to zero is refused; in a result it is ordinary rounding.
            Function::Transcendental(_) if name == "exp" => arg.exp(),
            Function::Transcendental(function) => function(arg),
            Function::Abs => arg.abs(),
            Function::Sqrt => arg.sqrt(),
            _ => f64::NAN,
        };
        self.finite(expr, value)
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

    /// Scales by the largest component, so that the squares of small or large ones stay in range.
    fn norm(&mut self, expr: &Expr, items: Vec<f64>) -> Outcome<f64> {
        let largest = items.iter().fold(0.0, |max: f64, item| max.max(item.abs()));
        if largest == 0.0 {
            return Ok(0.0);
        }
        let squares = items.iter().map(|item| (item / largest).powi(2));
        self.finite(expr, largest * squares.sum::<f64>().sqrt())
    }
}
