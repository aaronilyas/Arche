//! Three-valued numeric evaluation of expressions in SI: known, unknown (symbolic), or halted by an error.
//! Inputs: `&Expr`, `&Scope`, `&str` source; outputs: `Result<Option<Number>, Halt>` and collected unknown names.

use crate::ast::{BinaryOp, Expr, ExprKind, Ident};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::functions::{lookup, Function};
use crate::quantity::resolve_unit;
use crate::scope::{Binding, Scope};

/// Relative difference up to which two values count as equal, absorbing unit-conversion rounding
/// (~45 ULPs): `10 nm` is not greater than `1e-8 m`, while real violations like `0.2 mm/s` on `c` fail.
pub const RELATIVE_TOLERANCE: f64 = 1e-14;

/// A known value plus the largest term of the sum it came from, which bounds cancellation error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Number {
    pub value: f64,
    pub magnitude: f64,
}

/// Why an expression has no value even though it is not merely symbolic.
#[derive(Debug, Clone, PartialEq)]
pub enum Halt {
    /// It depends on a parameter whose error has already been reported.
    Blocked,
    /// It has no finite value; the diagnostics point at the offending subexpression.
    Invalid(Vec<Diagnostic>),
    /// It cannot be reduced to scalar arithmetic on known quantities; never the result of `Evaluation`.
    Irreducible,
}

/// Evaluation context. Expressions are expected to have passed type inference and to be reduced to scalar
/// arithmetic by `symbolic::Reducer`.
pub struct Evaluation<'a> {
    pub source: &'a str,
    pub scope: &'a Scope,
    /// Symbolic quantities encountered so far, without duplicates, in order of first occurrence.
    pub unknowns: Vec<String>,
}

impl Number {
    pub fn new(value: f64) -> Self {
        Self {
            value,
            magnitude: value.abs(),
        }
    }

    /// Adds two numbers; a result within unit-conversion rounding of cancelling completely is zero,
    /// resetting its magnitude so subsequent terms cannot be swallowed by stale cancellation scale.
    fn plus(self, rhs: Self) -> Self {
        let sum = self.value + rhs.value;
        let magnitude = self.magnitude.max(rhs.magnitude);
        let cancels = sum == 0.0 || sum.abs() <= RELATIVE_TOLERANCE * magnitude;
        if cancels {
            Self::new(0.0)
        } else {
            Self {
                value: sum,
                magnitude,
            }
        }
    }

    fn negated(self) -> Self {
        Self {
            value: -self.value,
            ..self
        }
    }

    /// Whether two numbers are equal up to `RELATIVE_TOLERANCE` or the rounding noise of their sums.
    pub fn approx_eq(self, rhs: Self) -> bool {
        let tolerance = RELATIVE_TOLERANCE * self.value.abs().max(rhs.value.abs());
        let noise = 4.0 * f64::EPSILON * self.magnitude.max(rhs.magnitude);
        (self.value - rhs.value).abs() <= tolerance.max(noise)
    }
}

impl Evaluation<'_> {
    /// Evaluates `expr`; `Ok(None)` means it depends on `self.unknowns`.
    pub fn eval(&mut self, expr: &Expr) -> Result<Option<Number>, Halt> {
        match &expr.kind {
            ExprKind::Literal { value, unit } => {
                let scale = match unit {
                    Some(unit) => {
                        resolve_unit(self.source, unit)
                            .map_err(Halt::Invalid)?
                            .value
                    }
                    None => 1.0,
                };
                self.product(expr, value * scale, *value == 0.0).map(Some)
            }
            ExprKind::Symbol(name) => match self.scope.symbols.get(name).map(|s| s.binding) {
                Some(Binding::Known(value)) => Ok(Some(Number::new(value))),
                Some(Binding::Failed) => Err(Halt::Blocked),
                Some(Binding::Symbolic) | None => {
                    self.unknown(name);
                    Ok(None)
                }
            },
            ExprKind::Neg(inner) => Ok(self.eval(inner)?.map(Number::negated)),
            ExprKind::Binary { op, lhs, rhs } => {
                let (lhs, rhs) = (self.eval(lhs)?, self.eval(rhs)?);
                self.binary(expr, *op, lhs, rhs)
            }
            ExprKind::Pow { base, exponent } => {
                let Some(base) = self.eval(base)? else {
                    return Ok(None);
                };
                let zero = base.value == 0.0 && *exponent > 0;
                let power = base.value.powi(i32::from(*exponent));
                self.product(expr, power, zero).map(Some)
            }
            ExprKind::Call { function, args } => self.call(expr, function, args),
            _ => Err(self.invalid(expr, "not reduced to scalar arithmetic")),
        }
    }

    fn binary(
        &self,
        expr: &Expr,
        op: BinaryOp,
        lhs: Option<Number>,
        rhs: Option<Number>,
    ) -> Result<Option<Number>, Halt> {
        // Reported even if the numerator is symbolic: no binding can make it valid.
        if op == BinaryOp::Div && rhs.is_some_and(|rhs| rhs.value == 0.0) {
            return Err(self.invalid(expr, "division by zero"));
        }
        let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
            return Ok(None);
        };
        let result = match op {
            BinaryOp::Add => self.finite(expr, lhs.plus(rhs)),
            BinaryOp::Sub => self.finite(expr, lhs.plus(rhs.negated())),
            BinaryOp::Mul => {
                let zero = lhs.value == 0.0 || rhs.value == 0.0;
                self.product(expr, lhs.value * rhs.value, zero)
            }
            BinaryOp::Div => self.product(expr, lhs.value / rhs.value, lhs.value == 0.0),
        };
        result.map(Some)
    }

    fn call(
        &mut self,
        expr: &Expr,
        function: &Ident,
        args: &[Expr],
    ) -> Result<Option<Number>, Halt> {
        let (Some(builtin), [arg]) = (lookup(&function.name), args) else {
            return Err(self.invalid(expr, "not a valid function call"));
        };
        let known_before = self.unknowns.len();
        let arg = self.eval(arg)?;
        if matches!(builtin, Function::Derivative(..)) {
            // With every argument bound, the derivative itself is what blocks evaluation.
            if arg.is_some() && self.unknowns.len() == known_before {
                self.unknown(expr.span.slice(self.source));
            }
            return Ok(None);
        }
        let Some(arg) = arg else {
            return Ok(None);
        };
        let result = match builtin {
            Function::Abs => Number {
                value: arg.value.abs(),
                ..arg
            },
            Function::Sqrt => Number::new(arg.value.sqrt()),
            Function::Transcendental(function) => Number::new(function(arg.value)),
            Function::Derivative(..) | Function::Dot | Function::Cross | Function::Norm => {
                return Err(self.invalid(expr, "not reduced to scalar arithmetic"));
            }
        };
        self.finite(expr, result).map(Some)
    }

    fn unknown(&mut self, name: &str) {
        if !self.unknowns.iter().any(|known| known == name) {
            self.unknowns.push(name.to_owned());
        }
    }

    fn finite(&self, expr: &Expr, number: Number) -> Result<Number, Halt> {
        if number.value.is_finite() {
            Ok(number)
        } else {
            Err(self.invalid(expr, "value is undefined or out of floating-point range"))
        }
    }

    /// Accepts the result of a multiplicative operation, which may only be zero if `exactly_zero`:
    /// an underflow to zero would let `x * x <= 0` pass.
    fn product(&self, expr: &Expr, value: f64, exactly_zero: bool) -> Result<Number, Halt> {
        if exactly_zero {
            return Ok(Number::new(0.0));
        }
        let number = Number::new(if value.is_normal() { value } else { f64::NAN });
        self.finite(expr, number)
    }

    fn invalid(&self, expr: &Expr, reason: &str) -> Halt {
        let error = ArcheError::InvalidExpression {
            expression: expr.span.slice(self.source).to_owned(),
            reason: reason.to_owned(),
        };
        Halt::Invalid(vec![Diagnostic::new(error, expr.span)])
    }
}
