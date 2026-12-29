//! Runtime evaluation of `system` instantiation, field queries, and equation residuals inside `fn`.
//! Inputs: model names, runtime overrides, `SystemVal`, equation indices; outputs: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, SystemVal, Tensor, Value};
use crate::ast::{BinaryOp, Expr, ExprKind, Ident};
use crate::constants;
use crate::eval::Halt;
use crate::interp::Interpreter;
use crate::models::SystemInfo;
use crate::scope::collect_symbols;
use crate::span::Span;
use crate::types::ValueType;
use std::collections::BTreeMap;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn instantiate_system(
        &mut self,
        sys_name: &str,
        overrides: &'a [(Ident, Expr)],
        span: Span,
    ) -> Outcome<Value<A::Scalar>> {
        let Some(info) = self.context.models.systems.get(sys_name) else {
            return Err(self.ill_typed(span));
        };
        let mut ov_vals = BTreeMap::new();
        for (fname, fexpr) in overrides {
            let expected = info.scope.symbols.get(&fname.name).and_then(|s| s.ty.as_ref());
            let val = self.eval_coerced(fexpr, expected)?;
            ov_vals.insert(fname.name.clone(), val);
        }
        let bindings = self.build_system_bindings(info, ov_vals, span, true)?;
        Ok(Value::System(Box::new(SystemVal { name: sys_name.to_owned(), bindings })))
    }

    pub(crate) fn build_system_bindings(
        &mut self,
        info: &'a SystemInfo<'a>,
        mut bindings: BTreeMap<String, Value<A::Scalar>>,
        span: Span,
        check_regimes: bool,
    ) -> Outcome<BTreeMap<String, Value<A::Scalar>>> {
        let base = self.locals.len();
        let frame = std::mem::replace(&mut self.frame, base);
        let res = (|| {
            for (k, v) in &bindings {
                let ty = info.scope.symbols.get(k).and_then(|s| s.ty.clone());
                self.push_owned_local(k.clone(), v.clone(), ty);
            }
            for param in &info.decl.params {
                if bindings.contains_key(&param.name.name) { continue; }
                let Some(val_expr) = &param.value else { continue };
                if !self.expr_symbols_bound(val_expr) { continue; }
                let expected = info.scope.symbols.get(&param.name.name).and_then(|s| s.ty.as_ref());
                match self.eval_coerced(val_expr, expected) {
                    Ok(val) => {
                        bindings.insert(param.name.name.clone(), val.clone());
                        self.push_local(&param.name.name, val, expected.cloned());
                    }
                    Err(Halt::Irreducible) => {}
                    Err(err) => return Err(err),
                }
            }
            self.fill_explicit_algebraic(info, &mut bindings)?;
            if check_regimes && self.algebra.is_numeric() {
                if let Some(fscope) = self.context.models.fields.get(info.field_name.as_str()) {
                    for c in &fscope.envelope.constraints {
                        if self.constraint_symbols_bound(c) {
                            self.eval_contract_constraint(c, span)?;
                        }
                    }
                }
            }
            Ok(bindings)
        })();
        self.locals.truncate(base);
        self.frame = frame;
        res
    }

    fn fill_explicit_algebraic(
        &mut self,
        info: &'a SystemInfo<'a>,
        bindings: &mut BTreeMap<String, Value<A::Scalar>>,
    ) -> Outcome<()> {
        loop {
            let mut progress = false;
            for eq in &info.decl.equations {
                let ExprKind::Symbol(lhs_name) = &eq.lhs.kind else { continue };
                if bindings.contains_key(lhs_name) || has_derivative(&eq.rhs) { continue; }
                if !self.expr_symbols_bound(&eq.rhs) { continue; }
                let expected = info.scope.symbols.get(lhs_name).and_then(|s| s.ty.as_ref());
                match self.eval_coerced(&eq.rhs, expected) {
                    Ok(val) => {
                        bindings.insert(lhs_name.clone(), val.clone());
                        self.push_owned_local(lhs_name.clone(), val, expected.cloned());
                        progress = true;
                    }
                    Err(Halt::Irreducible) => {}
                    Err(err) => return Err(err),
                }
            }
            if !progress {
                return Ok(());
            }
        }
    }

    pub(crate) fn expr_symbols_bound(&self, expr: &Expr) -> bool {
        let mut syms = Vec::new();
        collect_symbols(expr, &mut syms);
        syms.iter().all(|(name, _)| {
            self.find_local(name).is_some()
                || constants::lookup(name).is_some()
                || self.context.functions.contains_key(*name)
                || self.context.models.systems.contains_key(*name)
                || self.context.models.networks.contains_key(*name)
                || self.context.models.molecules.contains_key(*name)
        })
    }

    pub(crate) fn eval_system_field(
        &self,
        expr: &Expr,
        sv: &SystemVal<A::Scalar>,
        field: &Ident,
    ) -> Outcome<Value<A::Scalar>> {
        sv.bindings.get(&field.name).cloned().ok_or_else(|| {
            self.algebra.fail(
                expr.span,
                format!("system `{}` parameter `{}` is symbolic / unbound", sv.name, field.name),
            )
        })
    }

    pub(crate) fn eval_system_method(
        &mut self,
        expr: &'a Expr,
        sv: SystemVal<A::Scalar>,
        method: &Ident,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let Some(info) = self.context.models.systems.get(sv.name.as_str()) else {
            return Err(self.ill_typed(expr.span));
        };
        match method.name.as_str() {
            "residual" => {
                let idx = self.eval(&args[0]).and_then(|v| self.scalar_to_i64(&args[0], v))? as usize;
                let Some(eq) = info.decl.equations.get(idx) else {
                    return Err(self.algebra.fail(expr.span, format!("invalid equation index {idx}")));
                };
                if has_derivative(&eq.lhs) || has_derivative(&eq.rhs) {
                    return Err(self.algebra.fail(
                        expr.span,
                        "cannot evaluate algebraic residual of a differential equation".to_owned(),
                    ));
                }
                self.eval_in_system(info, &sv.bindings, |i| {
                    let (l, r) = (i.eval(&eq.lhs)?, i.eval(&eq.rhs)?);
                    i.eval_binary_values(expr, BinaryOp::Sub, l, r)
                })
            }
            "residuals" => {
                let mut out = Vec::new();
                self.eval_in_system(info, &sv.bindings, |i| {
                    for eq in &info.decl.equations {
                        if has_derivative(&eq.lhs) || has_derivative(&eq.rhs) { continue; }
                        let (l, r) = (i.eval(&eq.lhs)?, i.eval(&eq.rhs)?);
                        let diff = i.eval_binary_values(expr, BinaryOp::Sub, l, r)?;
                        i.push_residual_components(eq.span, diff, &mut out)?;
                    }
                    Ok(())
                })?;
                Ok(Value::List { elem_ty: Some(ValueType::Scalar(Default::default())), items: out })
            }
            "simulate" => {
                let dt = self.eval(&args[0]).and_then(|v| self.value_to_f64(&args[0], v))?;
                let steps = self.eval(&args[1]).and_then(|v| self.scalar_to_i64(&args[1], v))?;
                self.simulate_system(sv, dt, steps, expr.span)
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn push_residual_components(
        &mut self,
        span: Span,
        val: Value<A::Scalar>,
        out: &mut Vec<Value<A::Scalar>>,
    ) -> Outcome<()> {
        let dummy = Expr { kind: ExprKind::Bool(false), span };
        match val {
            Value::Tensor(t) => {
                for s in t.items {
                    let v = self.algebra.concrete(&dummy, &s)?.value;
                    if !v.is_finite() {
                        return Err(self.algebra.fail(span, "residual is not finite".to_owned()));
                    }
                    out.push(Value::Tensor(Tensor::scalar(self.algebra.number(v, span))));
                }
            }
            Value::Complex(re, im) => {
                for s in [re, im] {
                    let v = self.algebra.concrete(&dummy, &s)?.value;
                    if !v.is_finite() {
                        return Err(self.algebra.fail(span, "residual is not finite".to_owned()));
                    }
                    out.push(Value::Tensor(Tensor::scalar(self.algebra.number(v, span))));
                }
            }
            other => {
                let v = self.value_to_f64(&dummy, other)?;
                out.push(Value::Tensor(Tensor::scalar(self.algebra.number(v, span))));
            }
        }
        Ok(())
    }

    pub(crate) fn eval_in_system<T>(
        &mut self,
        info: &'a SystemInfo<'a>,
        bindings: &BTreeMap<String, Value<A::Scalar>>,
        f: impl FnOnce(&mut Self) -> Outcome<T>,
    ) -> Outcome<T> {
        let base = self.locals.len();
        let frame = std::mem::replace(&mut self.frame, base);
        for (k, v) in bindings {
            let ty = info.scope.symbols.get(k).and_then(|s| s.ty.clone());
            self.push_owned_local(k.clone(), v.clone(), ty);
        }
        let res = f(self);
        self.locals.truncate(base);
        self.frame = frame;
        res
    }
}

pub(crate) fn has_derivative(expr: &Expr) -> bool {
    let mut found = false;
    expr.walk(
        &mut |e| {
            if let ExprKind::Call { function, .. } = &e.kind {
                if matches!(function.name.as_str(), "ddt" | "grad" | "div" | "curl" | "laplacian") {
                    found = true;
                }
            }
        },
        &mut |_| {},
    );
    found
}
