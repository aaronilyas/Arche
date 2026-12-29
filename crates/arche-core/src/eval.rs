//! Three-valued numeric evaluation of expressions in SI: known, unknown (symbolic), or halted by an error.
//! Inputs: `&Expr`, `&Scope`, `&str` source; outputs: `Result<Option<Number>, Halt>` and collected unknown names.

use crate::ast::{BinaryOp, Expr, ExprKind, Ident};
use crate::constants;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::functions::{lookup, Function};
use crate::quantity::resolve_unit_scale;
use crate::scope::{Binding, Scope};

/// Relative difference up to which two values count as equal, absorbing unit-conversion rounding.
pub const RELATIVE_TOLERANCE: f64 = 1e-14;

/// A known value plus the largest term of the sum it came from, which bounds cancellation error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Number {
    pub value: f64,
    pub magnitude: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Halt {
    Blocked,
    Invalid(Vec<Diagnostic>),
    Irreducible,
}

pub struct Evaluation<'a> {
    pub source: &'a str,
    pub scope: &'a Scope,
    pub unknowns: Vec<String>,
}

impl Number {
    pub fn new(value: f64) -> Self {
        Self {
            value,
            magnitude: value.abs(),
        }
    }

    fn plus(self, rhs: Self) -> Self {
        let sum = self.value + rhs.value;
        let magnitude = self.magnitude.max(rhs.magnitude);
        let cancels = sum == 0.0 || sum.abs() <= RELATIVE_TOLERANCE * magnitude;
        if cancels {
            Self::new(0.0)
        } else {
            Self { value: sum, magnitude }
        }
    }

    fn negated(self) -> Self {
        Self { value: -self.value, ..self }
    }

    pub fn approx_eq(self, rhs: Self) -> bool {
        let tolerance = RELATIVE_TOLERANCE * self.value.abs().max(rhs.value.abs());
        let noise = 4.0 * f64::EPSILON * self.magnitude.max(rhs.magnitude);
        (self.value - rhs.value).abs() <= tolerance.max(noise)
    }
}

impl Evaluation<'_> {
    pub fn eval(&mut self, expr: &Expr) -> Result<Option<Number>, Halt> {
        match &expr.kind {
            ExprKind::Literal { value, unit, .. } => {
                if let Some(unit) = unit {
                    let scale = resolve_unit_scale(self.source, unit).map_err(Halt::Invalid)?;
                    if scale.is_affine() {
                        return self.finite(expr, Number::new(scale.to_si(*value))).map(Some);
                    }
                    return self.product(expr, value * scale.scale, *value == 0.0).map(Some);
                }
                self.product(expr, *value, *value == 0.0).map(Some)
            }
            ExprKind::Symbol(name) => match self.scope.symbols.get(name).map(|s| s.binding) {
                Some(Binding::Known(value)) => Ok(Some(Number::new(value))),
                Some(Binding::KnownInt(n)) => Ok(Some(Number::new(n as f64))),
                Some(Binding::KnownRat(r)) => Ok(Some(Number::new(r.to_f64()))),
                Some(Binding::Failed) => Err(Halt::Blocked),
                Some(Binding::Symbolic | Binding::KnownComplex(..)) => {
                    self.unknown(name);
                    Ok(None)
                }
                None => {
                    if let Some(c) = constants::lookup(name) {
                        return Ok(Some(Number::new(c.value)));
                    }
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
                let (Some(base), Some(exp)) = (self.eval(base)?, self.eval(exponent)?) else {
                    return Ok(None);
                };
                self.eval_pow(expr, base.value, exp.value).map(Some)
            }
            ExprKind::Call { function, args } => self.call(expr, function, args),
            _ => Err(self.invalid(expr, "not reduced to scalar arithmetic")),
        }
    }

    fn eval_pow(&self, expr: &Expr, base: f64, exp: f64) -> Result<Number, Halt> {
        if exp == 0.0 {
            return Ok(Number::new(1.0));
        }
        if base == 0.0 && exp < 0.0 {
            return Err(self.invalid(expr, "division by zero"));
        }
        let zero = base == 0.0 && exp > 0.0;
        let power = if exp.fract() == 0.0
            && exp >= f64::from(i32::MIN)
            && exp <= f64::from(i32::MAX)
        {
            base.powi(exp as i32)
        } else {
            base.powf(exp)
        };
        self.product(expr, power, zero)
    }

    fn binary(
        &self,
        expr: &Expr,
        op: BinaryOp,
        lhs: Option<Number>,
        rhs: Option<Number>,
    ) -> Result<Option<Number>, Halt> {
        if matches!(op, BinaryOp::Div | BinaryOp::Mod) && rhs.is_some_and(|rhs| rhs.value == 0.0) {
            let reason = if op == BinaryOp::Div { "division by zero" } else { "modulo by zero" };
            return Err(self.invalid(expr, reason));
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
            BinaryOp::Mod => self.finite(expr, Number::new(lhs.value % rhs.value)),
        };
        result.map(Some)
    }

    fn call(
        &mut self,
        expr: &Expr,
        function: &Ident,
        args: &[Expr],
    ) -> Result<Option<Number>, Halt> {
        let Some(builtin) = lookup(&function.name) else {
            return Err(self.invalid(expr, "not a valid function call"));
        };
        if let [lhs, rhs] = args {
            let (Some(a), Some(b)) = (self.eval(lhs)?, self.eval(rhs)?) else {
                return Ok(None);
            };
            let result = match builtin {
                Function::Atan2 => Number::new(a.value.atan2(b.value)),
                Function::Min => Number::new(a.value.min(b.value)),
                Function::Max => Number::new(a.value.max(b.value)),
                Function::Pow => return self.eval_pow(expr, a.value, b.value).map(Some),
                _ => return Err(self.invalid(expr, "not reduced to scalar arithmetic")),
            };
            return self.finite(expr, result).map(Some);
        }
        let [arg] = args else {
            return Err(self.invalid(expr, "not a valid function call"));
        };
        let known_before = self.unknowns.len();
        let arg = self.eval(arg)?;
        if matches!(builtin, Function::Derivative(..)) {
            if arg.is_some() && self.unknowns.len() == known_before {
                self.unknown(expr.span.slice(self.source));
            }
            return Ok(None);
        }
        let Some(arg) = arg else { return Ok(None) };
        let result = match builtin {
            Function::Abs => Number { value: arg.value.abs(), ..arg },
            Function::Sqrt => Number::new(arg.value.sqrt()),
            Function::Floor => Number::new(arg.value.floor()),
            Function::Ceil => Number::new(arg.value.ceil()),
            Function::Round => Number::new(arg.value.round()),
            Function::Re | Function::Conj | Function::FloatCast => arg,
            Function::Im => Number::new(0.0),
            Function::Transcendental(f) => Number::new(f(arg.value)),
            _ => return Err(self.invalid(expr, "not reduced to scalar arithmetic")),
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
