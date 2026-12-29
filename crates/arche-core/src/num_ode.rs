//! Classical fourth-order Runge-Kutta (`ode_step`) integrator for scalar and vector ODEs.
//! Inputs: `&Expr` call node and `&[Expr]` args `(f, y0, t0, dt [, steps])`; output: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::Expr;
use crate::eval::Halt;
use crate::interp::Interpreter;
use crate::span::Span;
use crate::type_table::span_key;
use crate::types::Shape;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_ode_step(&mut self, expr: &'a Expr, args: &'a [Expr]) -> Outcome<Value<A::Scalar>> {
        if !self.algebra.is_numeric() {
            return Err(Halt::Irreducible);
        }
        let ([f_arg, y0_arg, t0_arg, dt_arg], steps_arg) = match args {
            [f, y0, t0, dt] => ([f, y0, t0, dt], None),
            [f, y0, t0, dt, steps] => ([f, y0, t0, dt], Some(steps)),
            _ => return Err(self.ill_typed(expr.span)),
        };

        let f_val = self.eval(f_arg)?;
        let y0_val = self.eval(y0_arg)?;
        let t0_val = self.eval(t0_arg)?;
        let t0 = self.value_to_f64(t0_arg, t0_val)?;
        let dt_val = self.eval(dt_arg)?;
        let dt = self.value_to_f64(dt_arg, dt_val)?;
        let steps = self.eval_ode_steps(steps_arg)?;
        let (mut y, is_vec) = self.extract_ode_state(y0_arg, y0_val)?;
        let autonomous = match &f_val {
            Value::FnRef(name) => self.context.functions.get(name.as_str()).is_some_and(|s| s.params.len() == 1),
            Value::Closure(cv) => self.context.models.closures.get(&span_key(cv.span)).is_some_and(|c| c.params.len() == 1),
            _ => return Err(self.ill_typed(f_arg.span)),
        };

        let dim = y.len();
        let mut y_stage = vec![0.0; dim];
        let mut t = t0;
        let t_opt = |tv: f64| if autonomous { None } else { Some(tv) };
        let half_dt = 0.5 * dt;

        for step in 0..steps {
            self.charge(1, expr.span)?;
            let k1 = self.eval_ode_slope(&f_val, t_opt(t), &y, is_vec, dim, expr.span)?;
            if !advance_stage(&mut y_stage, &y, &k1, half_dt) {
                return Err(self.ode_diverged(expr.span));
            }
            let k2 = self.eval_ode_slope(&f_val, t_opt(t + half_dt), &y_stage, is_vec, dim, expr.span)?;
            if !advance_stage(&mut y_stage, &y, &k2, half_dt) {
                return Err(self.ode_diverged(expr.span));
            }
            let k3 = self.eval_ode_slope(&f_val, t_opt(t + half_dt), &y_stage, is_vec, dim, expr.span)?;
            if !advance_stage(&mut y_stage, &y, &k3, dt) {
                return Err(self.ode_diverged(expr.span));
            }
            let k4 = self.eval_ode_slope(&f_val, t_opt(t + dt), &y_stage, is_vec, dim, expr.span)?;
            if !combine_rk4(&mut y, &k1, &k2, &k3, &k4, dt) {
                return Err(self.ode_diverged(expr.span));
            }
            t = t0 + ((step + 1) as f64) * dt;
            if !t.is_finite() {
                return Err(self.ode_diverged(expr.span));
            }
        }

        if is_vec {
            let items = y.into_iter().map(|v| self.algebra.number(v, expr.span)).collect();
            Ok(Value::Tensor(Tensor { shape: Shape::Vector(dim), items }))
        } else {
            let first = y.first().copied().ok_or_else(|| self.ill_typed(expr.span))?;
            Ok(Value::Tensor(Tensor::scalar(self.algebra.number(first, expr.span))))
        }
    }

    fn eval_ode_steps(&mut self, steps_arg: Option<&'a Expr>) -> Outcome<usize> {
        let Some(arg) = steps_arg else { return Ok(1) };
        let val = self.eval(arg)?;
        let n = self.scalar_to_i64(arg, val)?;
        if n < 0 {
            return Err(self.algebra.fail(arg.span, format!("`ode_step` steps must be non-negative, got {n}")));
        }
        usize::try_from(n).map_err(|_| self.algebra.fail(arg.span, "step count exceeds platform limit".to_owned()))
    }

    fn extract_ode_state(&mut self, expr: &Expr, val: Value<A::Scalar>) -> Outcome<(Vec<f64>, bool)> {
        let Value::Tensor(t) = val else { return Err(self.ill_typed(expr.span)) };
        let is_vec = match t.shape {
            Shape::Scalar if t.items.len() == 1 => false,
            Shape::Vector(n) if t.items.len() == n => true,
            _ => return Err(self.ill_typed(expr.span)),
        };
        let mut ys = Vec::with_capacity(t.items.len());
        for s in &t.items {
            let v = self.algebra.concrete(expr, s)?.value;
            if !v.is_finite() {
                return Err(self.algebra.fail(expr.span, "initial ODE state is not finite".to_owned()));
            }
            ys.push(v);
        }
        Ok((ys, is_vec))
    }

    fn eval_ode_slope(
        &mut self,
        callee: &Value<A::Scalar>,
        t: Option<f64>,
        y: &[f64],
        is_vec: bool,
        expected_len: usize,
        span: Span,
    ) -> Outcome<Vec<f64>> {
        if t.is_some_and(|tv| !tv.is_finite()) {
            return Err(self.ode_diverged(span));
        }
        let k = self.invoke_ode_rhs(callee, t, y, is_vec, span)?;
        if k.len() != expected_len {
            return Err(self.ill_typed(span));
        }
        Ok(k)
    }

    fn ode_diverged(&self, span: Span) -> Halt {
        self.algebra.fail(span, "ODE integration produced non-finite value".to_owned())
    }
}

fn advance_stage(dst: &mut [f64], base: &[f64], slope: &[f64], h: f64) -> bool {
    for ((out, &yi), &ki) in dst.iter_mut().zip(base).zip(slope) {
        let v = yi + h * ki;
        if !v.is_finite() { return false; }
        *out = v;
    }
    true
}

fn combine_rk4(y: &mut [f64], k1: &[f64], k2: &[f64], k3: &[f64], k4: &[f64], dt: f64) -> bool {
    let scale = dt / 6.0;
    for (yi, (((&a, &b), &c), &d)) in y.iter_mut().zip(k1.iter().zip(k2).zip(k3).zip(k4)) {
        let next = *yi + scale * (a + 2.0 * b + 2.0 * c + d);
        if !next.is_finite() { return false; }
        *yi = next;
    }
    true
}
