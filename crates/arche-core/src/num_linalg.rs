//! Dense linear system solver (`linear_solve(A, b)`) via Gaussian elimination with partial pivoting.
//! Inputs: `&Expr` call node and `&[Expr]` (`(mat<N,N>, vec<N>)` or `(List<List<S>>, List<S>)`); output: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::Expr;
use crate::eval::Halt;
use crate::interp::Interpreter;
use crate::types::{Shape, ValueType};

/// Relative pivot threshold below which a matrix is declared singular or ill-conditioned.
const SINGULAR_REL_TOL: f64 = 1e-14;

struct LinearSystem {
    a: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    is_list: bool,
}

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_linear_solve(&mut self, expr: &'a Expr, args: &'a [Expr]) -> Outcome<Value<A::Scalar>> {
        if !self.algebra.is_numeric() {
            return Err(Halt::Irreducible);
        }
        let [a_expr, b_expr] = args else {
            return Err(self.ill_typed(expr.span));
        };
        let mut sys = self.extract_linear_system(expr, a_expr, b_expr)?;
        let x = self.gaussian_solve(expr, &mut sys.a, &mut sys.rhs)?;
        if sys.is_list {
            let elem_ty = match self.resolved_type(expr.span) {
                Some(ValueType::List(e)) => Some((**e).clone()),
                _ => None,
            };
            let items = x
                .into_iter()
                .map(|v| Value::Tensor(Tensor::scalar(self.algebra.number(v, expr.span))))
                .collect();
            Ok(Value::List { elem_ty, items })
        } else {
            let n = x.len();
            let items = x.into_iter().map(|v| self.algebra.number(v, expr.span)).collect();
            Ok(Value::Tensor(Tensor { shape: Shape::Vector(n), items }))
        }
    }

    fn extract_linear_system(
        &mut self,
        expr: &Expr,
        a_expr: &'a Expr,
        b_expr: &'a Expr,
    ) -> Outcome<LinearSystem> {
        match (self.eval(a_expr)?, self.eval(b_expr)?) {
            (Value::Tensor(a_t), Value::Tensor(b_t)) => {
                let (Shape::Matrix(r, c), Shape::Vector(n)) = (a_t.shape, b_t.shape) else {
                    return Err(self.ill_typed(expr.span));
                };
                if r == 0 || c == 0 || n == 0 {
                    return Err(self.algebra.fail(expr.span, "linear_solve requires a non-empty square matrix".to_owned()));
                }
                if r != c {
                    return Err(self.algebra.fail(expr.span, format!("linear_solve requires a square matrix, found {r}x{c}")));
                }
                if r != n {
                    return Err(self.algebra.fail(expr.span, format!("matrix size {r}x{c} does not match vector length {n}")));
                }
                if a_t.items.len() != r.saturating_mul(c) || b_t.items.len() != n {
                    return Err(self.ill_typed(expr.span));
                }
                let a_flat = a_t.items.into_iter()
                    .map(|s| self.value_to_f64(a_expr, Value::Tensor(Tensor::scalar(s))))
                    .collect::<Outcome<Vec<_>>>()?;
                let a = a_flat.chunks_exact(n).map(<[f64]>::to_vec).collect();
                let rhs = b_t.items.into_iter()
                    .map(|s| self.value_to_f64(b_expr, Value::Tensor(Tensor::scalar(s))))
                    .collect::<Outcome<Vec<_>>>()?;
                Ok(LinearSystem { a, rhs, is_list: false })
            }
            (Value::List { items: rows, .. }, Value::List { items: rhs_vals, .. }) => {
                let n = rows.len();
                if n == 0 {
                    return Err(self.algebra.fail(expr.span, "linear_solve requires a non-empty square matrix".to_owned()));
                }
                if rhs_vals.len() != n {
                    return Err(self.algebra.fail(
                        expr.span,
                        format!("matrix size {n}x{n} does not match vector length {}", rhs_vals.len()),
                    ));
                }
                let mut a = Vec::with_capacity(n);
                for (r_idx, row_val) in rows.into_iter().enumerate() {
                    let Value::List { items: cols, .. } = row_val else {
                        return Err(self.ill_typed(a_expr.span));
                    };
                    if cols.len() != n {
                        return Err(self.algebra.fail(a_expr.span, format!("matrix row {r_idx} has length {}, expected {n}", cols.len())));
                    }
                    a.push(cols.into_iter().map(|v| self.value_to_f64(a_expr, v)).collect::<Outcome<Vec<_>>>()?);
                }
                let rhs = rhs_vals.into_iter().map(|v| self.value_to_f64(b_expr, v)).collect::<Outcome<Vec<_>>>()?;
                Ok(LinearSystem { a, rhs, is_list: true })
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn gaussian_solve(&mut self, expr: &Expr, a: &mut [Vec<f64>], rhs: &mut [f64]) -> Outcome<Vec<f64>> {
        let n = a.len();
        let scale = a.iter().flat_map(|r| r.iter()).fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if scale == 0.0 || !scale.is_finite() {
            return Err(self.algebra.fail(expr.span, "matrix is singular".to_owned()));
        }
        let tol = SINGULAR_REL_TOL * scale;
        for k in 0..n {
            let rem = n - k;
            self.charge(rem.saturating_mul(rem).max(1), expr.span)?;
            let mut pivot = k;
            let mut max_abs = a[k][k].abs();
            for (i, row) in a.iter().enumerate().skip(k + 1) {
                let cand = row[k].abs();
                if cand > max_abs {
                    max_abs = cand;
                    pivot = i;
                }
            }
            if !max_abs.is_finite() || max_abs <= tol {
                return Err(self.algebra.fail(expr.span, format!("matrix is singular or ill-conditioned at column {k}")));
            }
            if pivot != k {
                a.swap(k, pivot);
                rhs.swap(k, pivot);
            }
            let pivot_val = a[k][k];
            let (head, tail) = a.split_at_mut(k + 1);
            let (pivot_row, rhs_k) = (&head[k], rhs[k]);
            for (row, rhs_i) in tail.iter_mut().zip(rhs.iter_mut().skip(k + 1)) {
                let factor = row[k] / pivot_val;
                row[k] = 0.0;
                for (cell, &p_cell) in row[k + 1..].iter_mut().zip(&pivot_row[k + 1..]) {
                    *cell -= factor * p_cell;
                }
                *rhs_i -= factor * rhs_k;
            }
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let sum = a[i][i + 1..].iter().zip(&x[i + 1..]).fold(rhs[i], |acc, (&a_ij, &x_j)| acc - a_ij * x_j);
            let xi = sum / a[i][i];
            if !xi.is_finite() {
                return Err(self.algebra.fail(expr.span, "linear_solve produced a non-finite solution".to_owned()));
            }
            x[i] = xi;
        }
        Ok(x)
    }
}
