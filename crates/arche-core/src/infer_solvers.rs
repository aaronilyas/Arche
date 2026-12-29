//! Type inference for dimension-aware numerical solvers (`integrate`, `solve_root`, `linear_solve`, `ode_step`, `simulate`).
//! Inputs: `&Expr`, `&str` name, `Function`, argument `&[Expr]`; outputs: `Typing`, `TypeTable` entries, `Diagnostic`s.

use crate::ast::{Expr, ExprKind};
use crate::functions::Function;
use crate::infer::Inference;
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;

impl Inference<'_> {
    pub(crate) fn solver_builtin(
        &mut self,
        expr: &Expr,
        name: &str,
        builtin: Function,
        args: &[Expr],
    ) -> Typing {
        match builtin {
            Function::Integrate => self.infer_integrate(expr, name, args),
            Function::SolveRoot => self.infer_solve_root(expr, name, args),
            Function::LinearSolve => self.infer_linear_solve(expr, name, args),
            Function::OdeStep => self.infer_ode_step(expr, name, args),
            Function::Simulate => self.infer_simulate(expr, name, args),
            _ => Typing::Unknown,
        }
    }

    fn infer_integrate(&mut self, expr: &Expr, name: &str, args: &[Expr]) -> Typing {
        let (a_ty, b_ty) = (self.infer(&args[1]), self.infer(&args[2]));
        let x_ty = a_ty.unify(&b_ty).unwrap_or_else(|| {
            self.conflict(name, &a_ty, &b_ty, args[2].span);
            Typing::Unknown
        });
        let Some(x_dim_opt) = self.scalar(name, &x_ty, args[1].span) else {
            self.infer(&args[0]);
            if let Some(n_arg) = args.get(3) { self.infer(n_arg); }
            return Typing::Unknown;
        };
        let x_dim = x_dim_opt.unwrap_or_default();
        let x_scalar = Typing::scalar(Some(x_dim));
        let exp_fn = Typing::Fn(Box::new((vec![x_scalar], Typing::Unknown)));
        let errors_before = self.diagnostics.len();
        let f_ty = self.infer_expected(&args[0], Some(&exp_fn));
        if let Some(n_arg) = args.get(3) {
            let n_ty = self.infer(n_arg);
            self.check_index_type(n_arg.span, &n_ty);
            if matches!(n_ty, Typing::IntLit | Typing::ZeroLit) {
                self.concretize(n_arg, &ValueType::Int);
            }
        }
        let Typing::Fn(sig) = f_ty else {
            if f_ty != Typing::Unknown {
                self.conflict(name, &exp_fn, &f_ty, args[0].span);
            }
            return Typing::Unknown;
        };
        let (ps, ret) = (sig.0, sig.1);
        if ps.len() != 1 || ps[0].unify(&Typing::scalar(Some(x_dim))).is_none() {
            self.conflict(name, &exp_fn, &Typing::Fn(Box::new((ps, ret))), args[0].span);
            return Typing::Unknown;
        }
        if ret == Typing::Unknown {
            if self.diagnostics.len() == errors_before {
                self.invalid(&args[0], format!("could not determine return type of `{name}` integrand"));
            }
            return Typing::Unknown;
        }
        let Some(y_dim_opt) = self.scalar(name, &ret, args[0].span) else {
            return Typing::Unknown;
        };
        let y_dim = y_dim_opt.unwrap_or_default();
        self.derived(expr, Shape::Scalar, Some(y_dim), |yd| yd.checked_mul(x_dim))
    }

    fn infer_solve_root(&mut self, expr: &Expr, name: &str, args: &[Expr]) -> Typing {
        let (lo_ty, hi_ty) = (self.infer(&args[1]), self.infer(&args[2]));
        let x_ty = lo_ty.unify(&hi_ty).unwrap_or_else(|| {
            self.conflict(name, &lo_ty, &hi_ty, args[2].span);
            Typing::Unknown
        });
        let Some(x_dim_opt) = self.scalar(name, &x_ty, args[1].span) else {
            self.infer(&args[0]);
            if let Some(tol) = args.get(3) { self.infer(tol); }
            return Typing::Unknown;
        };
        let x_dim = x_dim_opt.unwrap_or_default();
        let x_scalar = Typing::scalar(Some(x_dim));
        if let Some(tol) = args.get(3) {
            let tol_ty = self.infer(tol);
            if x_scalar.unify(&tol_ty).is_none() {
                self.conflict(name, &x_scalar, &tol_ty, tol.span);
            }
        }
        let exp_fn = Typing::Fn(Box::new((vec![x_scalar.clone()], Typing::Unknown)));
        let errors_before = self.diagnostics.len();
        let f_ty = self.infer_expected(&args[0], Some(&exp_fn));
        let Typing::Fn(sig) = f_ty else {
            if f_ty != Typing::Unknown {
                self.conflict(name, &exp_fn, &f_ty, args[0].span);
            }
            return Typing::Unknown;
        };
        let (ps, ret) = (sig.0, sig.1);
        if ps.len() != 1 || ps[0].unify(&x_scalar).is_none() {
            self.conflict(name, &exp_fn, &Typing::Fn(Box::new((ps, ret))), args[0].span);
            return Typing::Unknown;
        }
        if ret == Typing::Unknown {
            if self.diagnostics.len() == errors_before {
                self.invalid(&args[0], format!("could not determine return type of `{name}` function"));
            }
            return Typing::Unknown;
        }
        let _ = self.scalar(name, &ret, args[0].span);
        let _ = expr;
        x_scalar
    }

    fn infer_linear_solve(&mut self, expr: &Expr, name: &str, args: &[Expr]) -> Typing {
        let (a_ty, b_ty) = (self.infer(&args[0]), self.infer(&args[1]));
        match (a_ty, b_ty) {
            (Typing::Unknown, _) | (_, Typing::Unknown) => Typing::Unknown,
            (Typing::Tensor(Shape::Matrix(r, c), da), Typing::Tensor(Shape::Vector(n), db)) => {
                if r != c {
                    return self.invalid(expr, format!("`{name}` requires a square matrix, found mat{r}x{c}"));
                }
                if r != n {
                    return self.invalid(
                        expr,
                        format!("`{name}` matrix size {r}x{c} does not match vector length {n}"),
                    );
                }
                let da = da.unwrap_or_default();
                let db = db.unwrap_or_default();
                self.derived(expr, Shape::Vector(n), Some(db), |d| d.checked_div(da))
            }
            (Typing::List(Some(row)), Typing::List(Some(b_elem))) => {
                let Typing::List(Some(a_elem)) = row.as_ref() else {
                    return self.invalid(expr, format!("`{name}` expects `mat<N,N,U>` or `List<List<U>>`, found List<{row}>"));
                };
                let (Some(da), Some(db)) = (
                    self.scalar(name, a_elem, args[0].span),
                    self.scalar(name, &b_elem, args[1].span),
                ) else {
                    return Typing::Unknown;
                };
                let (da, db) = (da.unwrap_or_default(), db.unwrap_or_default());
                match db.checked_div(da) {
                    Some(d) => Typing::List(Some(Box::new(Typing::scalar(Some(d))))),
                    None => self.invalid(expr, "dimension exponent overflow".to_owned()),
                }
            }
            (a, b) => self.invalid(
                expr,
                format!("`{name}` expects `(mat<N,N,U>, vec<N,V>)` or `(List<List<U>>, List<V>)`, found ({a}, {b})"),
            ),
        }
    }

    fn infer_ode_step(&mut self, expr: &Expr, name: &str, args: &[Expr]) -> Typing {
        let y0_ty = self.infer(&args[1]);
        let (t0_ty, dt_ty) = (self.infer(&args[2]), self.infer(&args[3]));
        let t_ty = t0_ty.unify(&dt_ty).unwrap_or_else(|| {
            self.conflict(name, &t0_ty, &dt_ty, args[3].span);
            Typing::Unknown
        });
        let Some(t_dim_opt) = self.scalar(name, &t_ty, args[2].span) else {
            self.infer(&args[0]);
            if let Some(s) = args.get(4) { self.infer(s); }
            return Typing::Unknown;
        };
        let t_dim = t_dim_opt.unwrap_or_default();
        if let Some(steps) = args.get(4) {
            let st = self.infer(steps);
            self.check_index_type(steps.span, &st);
            if matches!(st, Typing::IntLit | Typing::ZeroLit) {
                self.concretize(steps, &ValueType::Int);
            }
        }
        let (y_shape, y_dim) = match &y0_ty {
            Typing::Tensor(shape @ (Shape::Scalar | Shape::Vector(_)), d) => (*shape, d.unwrap_or_default()),
            Typing::ZeroLit | Typing::IntLit => (Shape::Scalar, Dimension::DIMENSIONLESS),
            Typing::Unknown => {
                self.infer(&args[0]);
                return Typing::Unknown;
            }
            other => {
                self.conflict(name, &Typing::scalar(None), other, args[1].span);
                self.infer(&args[0]);
                return Typing::Unknown;
            }
        };
        let Some(dy_dim) = y_dim.checked_div(t_dim) else {
            return self.invalid(expr, "dimension exponent overflow".to_owned());
        };
        let y_typing = Typing::Tensor(y_shape, Some(y_dim));
        let dy_typing = Typing::Tensor(y_shape, Some(dy_dim));
        let t_typing = Typing::scalar(Some(t_dim));

        // Support both 2-arg `f(t, y) -> y/t` and autonomous 1-arg `f(y) -> y/t`, including
        // closures nested inside `if`/`match`/blocks and non-closure function values.
        let exp_1 = Typing::Fn(Box::new((vec![y_typing.clone()], dy_typing.clone())));
        let exp_2 = Typing::Fn(Box::new((vec![t_typing.clone(), y_typing.clone()], dy_typing.clone())));
        let hint = match ode_callable_arity(&args[0]) {
            Some(1) => Some(&exp_1),
            Some(2) => Some(&exp_2),
            _ => None,
        };
        let f_ty = self.infer_expected(&args[0], hint);
        let Typing::Fn(sig) = f_ty else {
            if f_ty != Typing::Unknown {
                self.conflict(name, hint.unwrap_or(&exp_2), &f_ty, args[0].span);
            }
            return Typing::Unknown;
        };
        let (ps, ret) = (sig.0, sig.1);
        let expected_sig = if ps.len() == 1 { exp_1 } else { exp_2 };
        let found_sig = Typing::Fn(Box::new((ps.clone(), ret.clone())));
        if expected_sig.unify(&found_sig).is_none() {
            // Emit a targeted UnitMismatch if the return dimension disagrees with `dim(y0) / dim(dt)`.
            if ps.len() == expected_sig_len(&expected_sig) && dy_typing.unify(&ret).is_none() {
                self.conflict(name, &dy_typing, &ret, args[0].span);
            } else {
                self.conflict(name, &expected_sig, &found_sig, args[0].span);
            }
            return Typing::Unknown;
        }
        if let Some(vt) = expected_sig.settled_concrete() {
            self.concretize(&args[0], &vt);
        }
        y_typing
    }

    fn infer_simulate(&mut self, expr: &Expr, name: &str, args: &[Expr]) -> Typing {
        let sys_ty = self.infer(&args[0]);
        let dt_ty = self.infer(&args[1]);
        let steps_ty = self.infer(&args[2]);
        let time = Typing::scalar(Some(Dimension::TIME));
        if time.unify(&dt_ty).is_none() {
            self.conflict(name, &time, &dt_ty, args[1].span);
        }
        self.check_index_type(args[2].span, &steps_ty);
        if matches!(steps_ty, Typing::IntLit | Typing::ZeroLit) {
            self.concretize(&args[2], &ValueType::Int);
        }
        match sys_ty {
            Typing::System(s) => Typing::System(s),
            Typing::Unknown => Typing::Unknown,
            other => self.invalid(expr, format!("`{name}` expects a `system` instance, found {other}")),
        }
    }
}

fn expected_sig_len(ty: &Typing) -> usize {
    match ty {
        Typing::Fn(sig) => sig.0.len(),
        _ => 0,
    }
}

fn ode_callable_arity(expr: &Expr) -> Option<usize> {
    match &expr.kind {
        ExprKind::Closure(cl) => Some(cl.params.len()),
        ExprKind::If(b) => b
            .then
            .tail
            .as_deref()
            .and_then(ode_callable_arity)
            .or_else(|| {
                b.otherwise
                    .as_ref()
                    .and_then(|o| o.tail.as_deref())
                    .and_then(ode_callable_arity)
            }),
        ExprKind::Match(m) => m.arms.iter().find_map(|a| ode_callable_arity(&a.body)),
        ExprKind::Block(b) => b.tail.as_deref().and_then(ode_callable_arity),
        _ => None,
    }
}
