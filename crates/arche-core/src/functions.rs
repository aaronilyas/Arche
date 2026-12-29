//! Built-in mathematical, scientific, complex, list, and differential functions of the Arche language.
//! Inputs: `&str` function names; outputs: `Option<Function>` and accepted arity bounds.

use crate::units::Dimension;

#[derive(Debug, Clone, Copy)]
pub enum Function {
    /// Dimensionless real (or complex) to dimensionless; non-finite marks domain/range error.
    Transcendental(fn(f64) -> f64),
    /// Preserves dimension on scalar/complex, or preserves `int`/`rat`.
    Abs,
    /// Halves rational dimension exponents on scalar or complex.
    Sqrt,
    /// `atan2(y, x)` for two scalars of the same dimension -> dimensionless angle (rad).
    Atan2,
    /// `pow(base, exp)`: general runtime scalar power (dimensionless) or compile-time rational power (dimensioned).
    Pow,
    /// `min(a, b)` / `max(a, b)` on two matching ordered numeric values.
    Min,
    Max,
    /// `floor(x)`, `ceil(x)`, `round(x)` on dimensionless scalar, `int`, or `rat`.
    Floor,
    Ceil,
    Round,
    /// `sum(xs)` / `prod(xs)` over a `List` or `Vector`.
    Sum,
    Prod,
    /// Complex/real projections `re(z)`, `im(z)`, `conj(z)`.
    Re,
    Im,
    Conj,
    /// Exact rational constructor `rat(n)` or `rat(num, den)`.
    RatCtor,
    /// Exact rational numerator/denominator accessors `numer(r)`, `denom(r)` -> `int`.
    Numer,
    Denom,
    /// Complex constructor `complex(re)` or `complex(re, im)`.
    ComplexCtor,
    /// Explicit conversions `int(x)` -> `int` and `float(x)` -> dimensionless scalar.
    IntCast,
    FloatCast,
    /// `len(xs)` -> `int` on `List<T>` or `Vector`.
    Len,
    /// `push(xs, val)` statement on a mutable `List<T>`.
    Push,
    /// Differential operator dividing by the given dimension.
    Derivative(Operator, Dimension),
    /// Vector operations `dot`, `cross`, `norm`.
    Dot,
    Cross,
    Norm,
    /// Dimension-aware numerical solvers and system ODE simulation.
    Integrate,
    SolveRoot,
    LinearSolve,
    OdeStep,
    Simulate,
}

/// What a differential operator does to the shape of its argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operator {
    Componentwise,
    Grad,
    Div,
    Curl,
}

impl Function {
    /// Minimum and maximum accepted argument counts `(min, max)`.
    pub const fn arity_range(self) -> (usize, usize) {
        match self {
            Self::RatCtor | Self::ComplexCtor => (1, 2),
            Self::Dot
            | Self::Cross
            | Self::Atan2
            | Self::Pow
            | Self::Min
            | Self::Max
            | Self::Push
            | Self::LinearSolve => (2, 2),
            Self::Simulate => (3, 3),
            Self::Integrate | Self::SolveRoot => (3, 4),
            Self::OdeStep => (4, 5),
            _ => (1, 1),
        }
    }
}

/// Looks up a built-in function by name.
pub fn lookup(name: &str) -> Option<Function> {
    Some(match name {
        "exp" => Function::Transcendental(exp),
        "ln" => Function::Transcendental(f64::ln),
        "log10" => Function::Transcendental(f64::log10),
        "log2" => Function::Transcendental(f64::log2),
        "sin" => Function::Transcendental(f64::sin),
        "cos" => Function::Transcendental(f64::cos),
        "tan" => Function::Transcendental(f64::tan),
        "asin" => Function::Transcendental(f64::asin),
        "acos" => Function::Transcendental(f64::acos),
        "atan" => Function::Transcendental(f64::atan),
        "sinh" => Function::Transcendental(f64::sinh),
        "cosh" => Function::Transcendental(f64::cosh),
        "tanh" => Function::Transcendental(f64::tanh),
        "atan2" => Function::Atan2,
        "pow" => Function::Pow,
        "min" => Function::Min,
        "max" => Function::Max,
        "floor" => Function::Floor,
        "ceil" => Function::Ceil,
        "round" => Function::Round,
        "sum" => Function::Sum,
        "prod" => Function::Prod,
        "re" => Function::Re,
        "im" => Function::Im,
        "conj" => Function::Conj,
        "abs" => Function::Abs,
        "sqrt" => Function::Sqrt,
        "rat" => Function::RatCtor,
        "numer" => Function::Numer,
        "denom" => Function::Denom,
        "complex" => Function::ComplexCtor,
        "int" => Function::IntCast,
        "float" => Function::FloatCast,
        "len" => Function::Len,
        "push" => Function::Push,
        "ddt" => Function::Derivative(Operator::Componentwise, Dimension::TIME),
        "laplacian" => Function::Derivative(Operator::Componentwise, Dimension::AREA),
        "grad" => Function::Derivative(Operator::Grad, Dimension::LENGTH),
        "div" => Function::Derivative(Operator::Div, Dimension::LENGTH),
        "curl" => Function::Derivative(Operator::Curl, Dimension::LENGTH),
        "dot" => Function::Dot,
        "cross" => Function::Cross,
        "norm" => Function::Norm,
        "integrate" => Function::Integrate,
        "solve_root" => Function::SolveRoot,
        "linear_solve" => Function::LinearSolve,
        "ode_step" => Function::OdeStep,
        "simulate" => Function::Simulate,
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
