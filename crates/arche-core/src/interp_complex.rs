//! Complex-number arithmetic, polar powers, and complex transcendentals for `Interpreter`.
//! Inputs: real/imaginary `f64` or `A::Scalar` pairs and `BinaryOp`/function name; output: `Outcome<Value<S>>`.

use crate::algebra::{Algebra, Outcome, Value};
use crate::ast::{BinaryOp, Expr};
use crate::interp::Interpreter;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub fn complex_bin(
        &mut self,
        expr: &Expr,
        op: BinaryOp,
        (ar, ai): (A::Scalar, A::Scalar),
        (br, bi): (A::Scalar, A::Scalar),
    ) -> Outcome<Value<A::Scalar>> {
        let a = (self.algebra.concrete(expr, &ar)?.value, self.algebra.concrete(expr, &ai)?.value);
        let b = (self.algebra.concrete(expr, &br)?.value, self.algebra.concrete(expr, &bi)?.value);
        let (re, im) = match op {
            BinaryOp::Add => (a.0 + b.0, a.1 + b.1),
            BinaryOp::Sub => (a.0 - b.0, a.1 - b.1),
            BinaryOp::Mul => (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0),
            BinaryOp::Div => {
                if b.0 == 0.0 && b.1 == 0.0 {
                    return Err(self.algebra.fail(expr.span, "division by zero".to_owned()));
                }
                if b.0.abs() >= b.1.abs() {
                    let r = b.1 / b.0;
                    let d = b.0 + b.1 * r;
                    ((a.0 + a.1 * r) / d, (a.1 - a.0 * r) / d)
                } else {
                    let r = b.0 / b.1;
                    let d = b.1 + b.0 * r;
                    ((a.0 * r + a.1) / d, (a.1 * r - a.0) / d)
                }
            }
            BinaryOp::Mod => {
                return Err(self.algebra.fail(expr.span, "`%` is not defined on `complex`".to_owned()))
            }
        };
        if !re.is_finite() || !im.is_finite() {
            return Err(self.algebra.fail(expr.span, "complex result is not finite".to_owned()));
        }
        Ok(Value::Complex(
            self.algebra.number(re, expr.span),
            self.algebra.number(im, expr.span),
        ))
    }

    pub fn complex_pow_f64(&mut self, expr: &Expr, re: f64, im: f64, exp: f64) -> Outcome<Value<A::Scalar>> {
        let (out_re, out_im) = if exp == 0.0 {
            (1.0, 0.0)
        } else if re == 0.0 && im == 0.0 {
            if exp < 0.0 {
                return Err(self.algebra.fail(expr.span, "division by zero".to_owned()));
            }
            (0.0, 0.0)
        } else {
            let r = re.hypot(im);
            let theta = im.atan2(re);
            let mag = r.powf(exp);
            let ang = theta * exp;
            (mag * ang.cos(), mag * ang.sin())
        };
        if !out_re.is_finite() || !out_im.is_finite() {
            return Err(self.algebra.fail(expr.span, "complex power is not finite".to_owned()));
        }
        Ok(Value::Complex(
            self.algebra.number(out_re, expr.span),
            self.algebra.number(out_im, expr.span),
        ))
    }

    pub fn complex_unary(&mut self, expr: &Expr, name: &str, a: f64, b: f64) -> Outcome<Value<A::Scalar>> {
        let (re, im) = match name {
            "sqrt" => c_sqrt(a, b),
            "exp" => {
                let e = a.exp();
                (e * b.cos(), e * b.sin())
            }
            "ln" | "log10" | "log2" => {
                if a == 0.0 && b == 0.0 {
                    return Err(self.algebra.fail(expr.span, format!("{name}(0) is undefined")));
                }
                let (lr, li) = c_ln(a, b);
                let div = match name {
                    "log10" => std::f64::consts::LN_10,
                    "log2" => std::f64::consts::LN_2,
                    _ => 1.0,
                };
                (lr / div, li / div)
            }
            "sin" => (a.sin() * b.cosh(), a.cos() * b.sinh()),
            "cos" => (a.cos() * b.cosh(), -a.sin() * b.sinh()),
            "sinh" => (a.sinh() * b.cos(), a.cosh() * b.sin()),
            "cosh" => (a.cosh() * b.cos(), a.sinh() * b.sin()),
            "tan" => {
                let d = (2.0 * a).cos() + (2.0 * b).cosh();
                ((2.0 * a).sin() / d, (2.0 * b).sinh() / d)
            }
            "tanh" => {
                let d = (2.0 * a).cosh() + (2.0 * b).cos();
                ((2.0 * a).sinh() / d, (2.0 * b).sin() / d)
            }
            "asin" => c_asin(a, b),
            "acos" => {
                let (sr, si) = c_asin(a, b);
                (std::f64::consts::FRAC_PI_2 - sr, -si)
            }
            "atan" => {
                if a == 0.0 && b.abs() == 1.0 {
                    return Err(self.algebra.fail(expr.span, "atan(±i) is undefined".to_owned()));
                }
                let d = (1.0 + b) * (1.0 + b) + a * a;
                let (qr, qi) = ((1.0 - b * b - a * a) / d, (2.0 * a) / d);
                let (lr, li) = c_ln(qr, qi);
                (0.5 * li, -0.5 * lr)
            }
            _ => return Err(self.algebra.fail(expr.span, format!("`{name}` is not supported on `complex`"))),
        };
        if !re.is_finite() || !im.is_finite() {
            return Err(self.algebra.fail(expr.span, "complex result is not finite".to_owned()));
        }
        Ok(Value::Complex(
            self.algebra.number(re, expr.span),
            self.algebra.number(im, expr.span),
        ))
    }
}

fn c_sqrt(a: f64, b: f64) -> (f64, f64) {
    let r = a.hypot(b);
    (((r + a) * 0.5).max(0.0).sqrt(), ((r - a) * 0.5).max(0.0).sqrt().copysign(b))
}

fn c_ln(a: f64, b: f64) -> (f64, f64) {
    (a.hypot(b).ln(), b.atan2(a))
}

fn c_asin(a: f64, b: f64) -> (f64, f64) {
    let (sr, si) = c_sqrt(1.0 - a * a + b * b, -2.0 * a * b);
    let (lr, li) = c_ln(-b + sr, a + si);
    (li, -lr)
}
