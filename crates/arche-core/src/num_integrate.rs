//! Composite 5-point Gauss-Legendre numerical quadrature (`integrate(f, a, b [, n])`).
//! Inputs: callable `f`, scalar bounds `a`, `b`, optional panel count `n`; output: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::Expr;
use crate::eval::Halt;
use crate::interp::Interpreter;

/// Default number of equal subintervals when `n` is omitted.
const DEFAULT_PANELS: usize = 64;

/// Exact 5-point Gauss-Legendre nodes and weights on `[-1, 1]` (exact through degree 9).
const GL5_RULE: [(f64, f64); 5] = [
    (-0.906_179_845_938_664, 0.236_926_885_056_189_08),
    (-0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.0, 0.568_888_888_888_888_9),
    (0.538_469_310_105_683_1, 0.478_628_670_499_366_47),
    (0.906_179_845_938_664, 0.236_926_885_056_189_08),
];

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_integrate(
        &mut self,
        expr: &'a Expr,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        if !self.algebra.is_numeric() {
            return Err(Halt::Irreducible);
        }
        let (f_arg, a_arg, b_arg, n_arg) = match args {
            [f, a, b] => (f, a, b, None),
            [f, a, b, n] => (f, a, b, Some(n)),
            _ => return Err(self.ill_typed(expr.span)),
        };

        let f_val = self.eval(f_arg)?;
        let a_val = self.eval(a_arg)?;
        let a = self.value_to_f64(a_arg, a_val)?;
        let b_val = self.eval(b_arg)?;
        let b = self.value_to_f64(b_arg, b_val)?;

        let panels = match n_arg {
            Some(n_expr) => {
                let n_val = self.eval(n_expr)?;
                let n = self.scalar_to_i64(n_expr, n_val)?;
                if n < 1 {
                    let msg = format!("`integrate` panel count must be >= 1, found {n}");
                    return Err(self.algebra.fail(n_expr.span, msg));
                }
                usize::try_from(n).map_err(|_| {
                    let msg = format!("`integrate` panel count {n} exceeds platform limit");
                    self.algebra.fail(n_expr.span, msg)
                })?
            }
            None => DEFAULT_PANELS,
        };

        if a == b {
            return Ok(Value::Tensor(Tensor::scalar(self.algebra.number(0.0, expr.span))));
        }

        let panels_f = panels as f64;
        let span_ab = b - a;
        let finite_span = span_ab.is_finite();
        let h = if finite_span { span_ab / panels_f } else { (b / panels_f) - (a / panels_f) };
        let half_h = 0.5 * h;
        if !half_h.is_finite() {
            return Err(self.algebra.fail(expr.span, "integration step width is not finite".to_owned()));
        }

        let mut total = 0.0_f64;
        let mut comp = 0.0_f64;
        for i in 0..panels {
            self.charge(1, expr.span)?;
            let idx = i as f64 + 0.5;
            let mid = if finite_span {
                a + idx * h
            } else {
                let t = idx / panels_f;
                a * (1.0 - t) + b * t
            };
            let mut panel_sum = 0.0_f64;
            for (node, weight) in GL5_RULE {
                let x = mid + half_h * node;
                let fx = self.invoke_scalar_fn(&f_val, &[x], expr.span)?;
                panel_sum += weight * fx;
            }
            let term = half_h * panel_sum;
            let next = total + term;
            comp += if total.abs() >= term.abs() {
                (total - next) + term
            } else {
                (term - next) + total
            };
            total = next;
        }

        let result = total + comp;
        if !result.is_finite() {
            let msg = "numerical integration produced a non-finite result".to_owned();
            return Err(self.algebra.fail(expr.span, msg));
        }
        Ok(Value::Tensor(Tensor::scalar(self.algebra.number(result, expr.span))))
    }
}
