//! The built-in one-argument functions and differential operators of the expression language.
//! Inputs: `&str` function names; outputs: `Option<Function>`.

use crate::units::Dimension;

#[derive(Debug, Clone, Copy)]
pub enum Function {
    /// Dimensionless to dimensionless; a non-finite result marks an argument outside its domain or range.
    Transcendental(fn(f64) -> f64),
    /// Preserves the dimension.
    Abs,
    /// Halves all dimension exponents.
    Sqrt,
    /// Divides by the given dimension; its value is never statically known.
    Derivative(Dimension),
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
        "ddt" => Function::Derivative(Dimension::TIME),
        "grad" | "div" | "curl" => Function::Derivative(Dimension::LENGTH),
        "laplacian" => Function::Derivative(Dimension::AREA),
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
