//! Numerical 1D root-finding via Brent's method with bisection fallback (`solve_root`).
//! Inputs: `&Expr` call node and `&[Expr]` arguments `(f, lo, hi [, tol])`; output: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::Expr;
use crate::eval::Halt;
use crate::interp::Interpreter;

const MAX_ITER: usize = 200;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_solve_root(
        &mut self,
        expr: &'a Expr,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        if !self.algebra.is_numeric() {
            return Err(Halt::Irreducible);
        }
        let [f_expr, lo_expr, hi_expr, rest @ ..] = args else {
            return Err(self.ill_typed(expr.span));
        };
        if rest.len() > 1 {
            return Err(self.ill_typed(expr.span));
        }
        let (f_val, lo_val, hi_val) = (self.eval(f_expr)?, self.eval(lo_expr)?, self.eval(hi_expr)?);
        let lo = self.value_to_f64(lo_expr, lo_val)?;
        let hi = self.value_to_f64(hi_expr, hi_val)?;
        let tol = match rest.first() {
            Some(tol_expr) => {
                let tol_val = self.eval(tol_expr)?;
                let tol = self.value_to_f64(tol_expr, tol_val)?;
                if !tol.is_finite() || tol <= 0.0 {
                    return Err(self.algebra.fail(
                        tol_expr.span,
                        format!("`solve_root` requires a positive finite tolerance, got {tol}"),
                    ));
                }
                tol
            }
            None => 1e-12 * lo.abs().max(hi.abs()).max(1.0),
        };
        if lo > hi {
            return Err(self.algebra.fail(
                expr.span,
                format!("`solve_root` requires `lo <= hi`, got [{lo}, {hi}]"),
            ));
        }
        let fa = self.invoke_scalar_fn(&f_val, &[lo], expr.span)?;
        if fa == 0.0 {
            return Ok(Value::Tensor(Tensor::scalar(self.algebra.number(lo, expr.span))));
        }
        if lo == hi {
            return Err(self.algebra.fail(
                expr.span,
                format!("`solve_root` requires a sign change on [{lo}, {hi}]: f(lo) = {fa}, f(hi) = {fa}"),
            ));
        }
        let fb = self.invoke_scalar_fn(&f_val, &[hi], expr.span)?;
        if fb == 0.0 {
            return Ok(Value::Tensor(Tensor::scalar(self.algebra.number(hi, expr.span))));
        }
        if same_sign(fa, fb) {
            return Err(self.algebra.fail(
                expr.span,
                format!("`solve_root` requires a sign change on [{lo}, {hi}]: f(lo) = {fa}, f(hi) = {fb}"),
            ));
        }
        let root = self.brent_root(expr, &f_val, (lo, fa), (hi, fb), tol)?;
        Ok(Value::Tensor(Tensor::scalar(self.algebra.number(root, expr.span))))
    }

    fn brent_root(
        &mut self,
        expr: &Expr,
        f_val: &Value<A::Scalar>,
        (mut a, mut fa): (f64, f64),
        (mut b, mut fb): (f64, f64),
        tol: f64,
    ) -> Outcome<f64> {
        let (mut c, mut fc) = (b, fb);
        let (mut d, mut e) = (b - a, b - a);
        for _ in 0..MAX_ITER {
            self.charge(1, expr.span)?;
            if same_sign(fb, fc) {
                (c, fc) = (a, fa);
                (d, e) = (b - a, b - a);
            }
            if fc.abs() < fb.abs() {
                (a, b, c) = (b, c, b);
                (fa, fb, fc) = (fb, fc, fb);
            }
            let tol_eff = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
            let m = 0.5 * (c - b);
            if fb == 0.0 || m.abs() <= tol_eff {
                return Ok(b);
            }
            let mut bisect = true;
            if e.abs() >= tol_eff && fa.abs() > fb.abs() {
                let (p, q) = brent_interp((a, fa), (b, fb), (c, fc), m);
                let min1 = 3.0 * m * q - (tol_eff * q).abs();
                let min2 = (e * q).abs();
                if 2.0 * p < min1 && 2.0 * p < min2 {
                    let step = p / q;
                    if step.is_finite() {
                        e = d;
                        d = step;
                        bisect = false;
                    }
                }
            }
            if bisect {
                d = m;
                e = d;
            }
            a = b;
            fa = fb;
            b += if d.abs() > tol_eff { d } else { tol_eff.copysign(m) };
            fb = self.invoke_scalar_fn(f_val, &[b], expr.span)?;
            if fb == 0.0 {
                return Ok(b);
            }
        }
        Err(self.algebra.fail(
            expr.span,
            format!("`solve_root` did not converge within {MAX_ITER} iterations"),
        ))
    }
}

fn brent_interp((a, fa): (f64, f64), (b, fb): (f64, f64), (c, fc): (f64, f64), m: f64) -> (f64, f64) {
    let s = fb / fa;
    let (p, q) = if a == c {
        (2.0 * m * s, 1.0 - s)
    } else {
        let q_r = fa / fc;
        let r = fb / fc;
        let p = s * (2.0 * m * q_r * (q_r - r) - (b - a) * (r - 1.0));
        let q = (q_r - 1.0) * (r - 1.0) * (s - 1.0);
        (p, q)
    };
    if p > 0.0 { (p, -q) } else { (-p, q) }
}

fn same_sign(x: f64, y: f64) -> bool {
    (x > 0.0 && y > 0.0) || (x < 0.0 && y < 0.0)
}
