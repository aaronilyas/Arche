//! The built-in functions and differential operators of the expression language.
//! Inputs: `&str` function names; outputs: `Option<Function>`.

use crate::units::Dimension;

#[derive(Debug, Clone, Copy)]
pub enum Function {
    /// Dimensionless to dimensionless; a non-finite result marks an argument outside its domain or range.
    Transcendental(fn(f64) -> f64),
    /// Preserves the dimension of a scalar.
    Abs,
    /// Halves all dimension exponents of a scalar.
    Sqrt,
    /// Divides by the given dimension; its value is never statically known.
    Derivative(Operator, Dimension),
    /// Two vectors of the same length to a scalar with the product of their dimensions.
    Dot,
    /// Two `vec3` to a `vec3` with the product of their dimensions.
    Cross,
    /// A vector to its length, with the same dimension.
    Norm,
}

/// What a differential operator does to the shape of its argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operator {
    /// `ddt` and `laplacian` act on each component.
    Componentwise,
    /// Scalar to `vec3`, or to a scalar in one dimension.
    Grad,
    /// `vec3` to scalar, or scalar to scalar in one dimension.
    Div,
    /// `vec3` to `vec3`, or scalar to scalar in one dimension.
    Curl,
}

impl Function {
    /// The number of arguments.
    pub const fn arity(self) -> usize {
        match self {
            Self::Dot | Self::Cross => 2,
            _ => 1,
        }
    }
}

/// Looks up a built-in function by name.
pub fn lookup(name: &str) -> Option<Function> {
    Some(match name {
        "exp" => Function::Transcendental(exp),
        "ln" => Function::Transcendental(f64::ln),
        "sin" => Function::Transcendental(f64::sin),
        "cos" => Function::Transcendental(f64::cos),
        "tan" => Function::Transcendental(f64::tan),
        "tanh" => Function::Transcendental(f64::tanh),
        "abs" => Function::Abs,
        "sqrt" => Function::Sqrt,
        "ddt" => Function::Derivative(Operator::Componentwise, Dimension::TIME),
        "laplacian" => Function::Derivative(Operator::Componentwise, Dimension::AREA),
        "grad" => Function::Derivative(Operator::Grad, Dimension::LENGTH),
        "div" => Function::Derivative(Operator::Div, Dimension::LENGTH),
        "curl" => Function::Derivative(Operator::Curl, Dimension::LENGTH),
        "dot" => Function::Dot,
        "cross" => Function::Cross,
        "norm" => Function::Norm,
        _ => return None,
    })
}

/// `e^x`, or NaN if it underflows: a zero would let `exp(x) <= 0` pass.
fn exp(x: f64) -> f64 {
    let y = x.exp();
    if y.is_normal() {
        y
    } else {
        f64::NAN
    }
}
