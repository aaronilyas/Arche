//! Runtime evaluation of closures, callable invocation (for user calls and solvers), and `fn` contracts.
//! Inputs: `ClosureExpr`, callable `Value<S>`, arguments, `&Signature`; outputs: `Outcome<Value<S>>`, `Outcome<()>`.

use crate::algebra::{Algebra, ClosureVal, Outcome, Tensor, Value};
use crate::ast::{ClosureExpr, Constraint, Expr, ExprKind};
use crate::constants;
use crate::diagnostic::Diagnostic;
use crate::eval::Halt;
use crate::interp::Interpreter;
use crate::interp_block::Flow;
use crate::regime::{holds, violation_error, violation_margin};
use crate::scope::{collect_captured_symbols, collect_symbols};
use crate::signature::Signature;
use crate::span::Span;
use crate::type_table::span_key;
use crate::types::{Shape, ValueType};
use std::collections::BTreeSet;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_closure(
        &mut self,
        expr: &'a Expr,
        cl: &'a ClosureExpr,
    ) -> Outcome<Value<A::Scalar>> {
        let mut free = Vec::new();
        collect_captured_symbols(&cl.body, &mut free);
        let param_names: BTreeSet<&str> = cl.params.iter().map(|p| p.name.name.as_str()).collect();
        let mut seen = BTreeSet::new();
        let mut captures = Vec::new();
        for (name, _) in free {
            if param_names.contains(name) || !seen.insert(name) {
                continue;
            }
            if let Some(local) = self.find_local(name) {
                captures.push((name.to_owned(), local.value.clone(), local.ty.clone()));
            }
        }
        let (param_tys, ret_ty) = match self.resolved_type(expr.span).cloned() {
            Some(ValueType::Fn(sig)) => (sig.0.into_iter().map(Some).collect(), Some(sig.1)),
            _ => (
                cl.params
                    .iter()
                    .map(|p| self.resolved_type(p.name.span).cloned())
                    .collect(),
                None,
            ),
        };
        Ok(Value::Closure(Box::new(ClosureVal {
            span: expr.span,
            param_tys,
            ret_ty,
            captures,
        })))
    }

    pub(crate) fn eval_call_expr(
        &mut self,
        expr: &'a Expr,
        callee: &'a Expr,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let fn_val = self.eval(callee)?;
        let vals = args.iter().map(|a| self.eval(a)).collect::<Outcome<Vec<_>>>()?;
        self.invoke_callable(fn_val, vals, expr.span)
    }

    pub(crate) fn invoke_callable(
        &mut self,
        callee: Value<A::Scalar>,
        args: Vec<Value<A::Scalar>>,
        span: Span,
    ) -> Outcome<Value<A::Scalar>> {
        match callee {
            Value::FnRef(name) => {
                let Some(sig) = self.context.functions.get(name.as_str()) else {
                    return Err(self.ill_typed(span));
                };
                if args.len() != sig.params.len() {
                    return Err(self.ill_typed(span));
                }
                let mut coerced = Vec::with_capacity(args.len());
                for (val, expected) in args.into_iter().zip(&sig.params) {
                    coerced.push(match expected {
                        Some(ty) => self.coerce_value(span, val, ty)?,
                        None => val,
                    });
                }
                self.invoke(sig, coerced, span)
            }
            Value::Closure(cv) => {
                self.charge(1, span)?;
                let Some(&cl) = self.context.models.closures.get(&span_key(cv.span)) else {
                    return Err(self.ill_typed(span));
                };
                if args.len() != cl.params.len() {
                    return Err(self.ill_typed(span));
                }
                let base = self.locals.len();
                let frame = std::mem::replace(&mut self.frame, base);
                let prev_ret = std::mem::replace(&mut self.current_return, cv.ret_ty.clone());
                for (cname, cval, cty) in cv.captures {
                    self.push_owned_local(cname, cval, cty);
                }
                for ((param, pty), arg) in cl.params.iter().zip(&cv.param_tys).zip(args) {
                    let coerced = match pty {
                        Some(ty) => self.coerce_value(span, arg, ty)?,
                        None => arg,
                    };
                    self.push_local(&param.name.name, coerced, pty.clone());
                }
                let result = self.nested(span, |i| match &cl.body.kind {
                    ExprKind::Block(block) => match i.block_expected(block, cv.ret_ty.as_ref())? {
                        Flow::End(Some(v)) | Flow::Return(v) => Ok(v),
                        _ => Err(i.ill_typed(span)),
                    },
                    _ => i.eval_coerced(&cl.body, cv.ret_ty.as_ref()),
                });
                self.locals.truncate(base);
                self.frame = frame;
                self.current_return = prev_ret;
                result
            }
            _ => Err(self.ill_typed(span)),
        }
    }

    /// Invokes a scalar-valued callable `f(x0, ...)` under `Numeric` algebra for numerical solvers.
    pub(crate) fn invoke_scalar_fn(
        &mut self,
        callee: &Value<A::Scalar>,
        xs: &[f64],
        span: Span,
    ) -> Outcome<f64> {
        let dummy = Expr { kind: ExprKind::Bool(false), span };
        let args = xs
            .iter()
            .map(|&x| Value::Tensor(Tensor::scalar(self.algebra.number(x, span))))
            .collect();
        let val = self.invoke_callable(callee.clone(), args, span)?;
        self.value_to_f64(&dummy, val)
    }

    /// Invokes an ODE right-hand side `f(t, y)` (or autonomous `f(y)` when `t` is `None`).
    pub(crate) fn invoke_ode_rhs(
        &mut self,
        callee: &Value<A::Scalar>,
        t: Option<f64>,
        y: &[f64],
        is_vec: bool,
        span: Span,
    ) -> Outcome<Vec<f64>> {
        let dummy = Expr { kind: ExprKind::Bool(false), span };
        let mut args = Vec::with_capacity(2);
        if let Some(tv) = t {
            args.push(Value::Tensor(Tensor::scalar(self.algebra.number(tv, span))));
        }
        let y_val = if is_vec {
            let items = y.iter().map(|&v| self.algebra.number(v, span)).collect();
            Value::Tensor(Tensor { shape: Shape::Vector(y.len()), items })
        } else {
            Value::Tensor(Tensor::scalar(self.algebra.number(y[0], span)))
        };
        args.push(y_val);
        let out = self.invoke_callable(callee.clone(), args, span)?;
        match out {
            Value::Tensor(tensor) => tensor
                .items
                .iter()
                .map(|s| {
                    let v = self.algebra.concrete(&dummy, s)?.value;
                    if v.is_finite() { Ok(v) } else {
                        Err(self.algebra.fail(span, "ODE right-hand side produced non-finite value".to_owned()))
                    }
                })
                .collect(),
            _ => Err(self.ill_typed(span)),
        }
    }

    /// Extracts a finite `f64` from a scalar `Value<A::Scalar>`.
    pub(crate) fn value_to_f64(&mut self, expr: &Expr, val: Value<A::Scalar>) -> Outcome<f64> {
        let v = match val {
            Value::Tensor(t) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(expr.span))?;
                self.algebra.concrete(expr, s)?.value
            }
            Value::Int(n) => n as f64,
            Value::Rat(r) => r.to_f64(),
            _ => return Err(self.ill_typed(expr.span)),
        };
        if !v.is_finite() {
            return Err(self.algebra.fail(expr.span, "value is not finite".to_owned()));
        }
        Ok(v)
    }

    /// Checks `requires:`, `assume:`, and applicable `in Field` constraints upon entering a `fn`.
    pub(crate) fn check_runtime_contracts(
        &mut self,
        signature: &'a Signature<'a>,
        call_span: Span,
    ) -> Outcome<()> {
        for constraint in &signature.decl.contracts {
            if constraint.kind == crate::ast::ConstraintKind::Ensures {
                continue;
            }
            self.eval_contract_constraint(constraint, call_span)?;
        }
        if let Some(target) = &signature.decl.field {
            if let Some((_, fscope)) = self.context.models.resolve_fn_field(&target.name) {
                for constraint in &fscope.envelope.constraints {
                    if self.constraint_symbols_bound(constraint) {
                        self.eval_contract_constraint(constraint, call_span)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn constraint_symbols_bound(&self, constraint: &Constraint) -> bool {
        let mut syms = Vec::new();
        collect_symbols(&constraint.lhs, &mut syms);
        collect_symbols(&constraint.rhs, &mut syms);
        syms.iter()
            .all(|(name, _)| self.find_local(name).is_some() || constants::lookup(name).is_some())
    }

    pub(crate) fn eval_contract_constraint(
        &mut self,
        constraint: &'a Constraint,
        call_span: Span,
    ) -> Outcome<()> {
        let (lhs_val, rhs_val) = match (self.eval(&constraint.lhs), self.eval(&constraint.rhs)) {
            (Ok(l), Ok(r)) => (l, r),
            (Err(Halt::Irreducible), _) | (_, Err(Halt::Irreducible))
                if !self.algebra.is_numeric() =>
            {
                return Ok(());
            }
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        if let (Value::Tensor(lt), Value::Tensor(rt)) = (&lhs_val, &rhs_val) {
            if lt.shape == Shape::Scalar && rt.shape == Shape::Scalar {
                if let (Some(ls), Some(rs)) = (lt.items.first(), rt.items.first()) {
                    let (Ok(lnum), Ok(rnum)) = (
                        self.algebra.concrete(&constraint.lhs, ls),
                        self.algebra.concrete(&constraint.rhs, rs),
                    ) else {
                        return if self.algebra.is_numeric() {
                            Err(self.ill_typed(constraint.span))
                        } else {
                            Ok(())
                        };
                    };
                    if holds(constraint.op, lnum, rnum) {
                        return Ok(());
                    }
                    let approx = lnum.approx_eq(rnum);
                    let margin = violation_margin(lnum.value, rnum.value, approx);
                    let reason = format!(
                        "in SI units, `{}` is {} and `{}` is {}, so `{}` does not hold",
                        constraint.lhs.span.slice(self.context.source),
                        lnum.value,
                        constraint.rhs.span.slice(self.context.source),
                        rnum.value,
                        constraint.op.symbol(),
                    );
                    let err = violation_error(
                        self.context.source, constraint, reason, lnum.value, rnum.value, margin,
                    );
                    return Err(Halt::Invalid(vec![
                        Diagnostic::new(err, constraint.span).with_related(call_span),
                    ]));
                }
            }
        }
        let ok = self.compare_values(constraint.op, &constraint.lhs, &constraint.rhs, lhs_val, rhs_val)?;
        if ok {
            return Ok(());
        }
        let text = constraint.span.slice(self.context.source);
        let err = violation_error(
            self.context.source,
            constraint,
            format!("contract `{text}` failed at runtime"),
            0.0,
            1.0,
            1.0,
        );
        Err(Halt::Invalid(vec![
            Diagnostic::new(err, constraint.span).with_related(call_span),
        ]))
    }
}
