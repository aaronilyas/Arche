//! RK4 ODE simulation (`simulate(sys, dt, steps)`) with transitive derived-parameter and algebraic-equation updates.
//! Inputs: `SystemVal`, `dt: f64`, `steps: i64`, `Span`; outputs: stepped `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, SystemVal, Tensor, Value};
use crate::ast::{Expr, ExprKind, SystemDecl};
use crate::eval::Halt;
use crate::interp::Interpreter;
use crate::interp_models::has_derivative;
use crate::models::SystemInfo;
use crate::scope::collect_symbols;
use crate::span::Span;
use crate::types::ValueType;
use crate::units::Dimension;
use std::collections::{BTreeMap, BTreeSet};

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_simulate_builtin(
        &mut self,
        expr: &'a Expr,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let Value::System(sv) = self.eval(&args[0])? else {
            return Err(self.ill_typed(args[0].span));
        };
        let dt = self.eval(&args[1]).and_then(|v| self.value_to_f64(&args[1], v))?;
        let steps = self.eval(&args[2]).and_then(|v| self.scalar_to_i64(&args[2], v))?;
        self.simulate_system(*sv, dt, steps, expr.span)
    }

    pub(crate) fn simulate_system(
        &mut self,
        mut sv: SystemVal<A::Scalar>,
        dt: f64,
        steps: i64,
        span: Span,
    ) -> Outcome<Value<A::Scalar>> {
        if !self.algebra.is_numeric() {
            return Err(Halt::Irreducible);
        }
        if steps < 0 {
            return Err(self.algebra.fail(span, format!("`simulate` steps must be >= 0, found {steps}")));
        }
        let Some(info) = self.context.models.systems.get(sv.name.as_str()) else {
            return Err(self.ill_typed(span));
        };
        let odes = extract_odes(info.decl).map_err(|msg| self.algebra.fail(span, msg))?;
        if odes.is_empty() {
            return Err(self.algebra.fail(
                span,
                format!("system `{}` has no `ddt(var) = ...` ODE equations", sv.name),
            ));
        }
        let state_names: BTreeSet<&str> = odes.iter().map(|(n, _)| *n).collect();
        let dummy = Expr { kind: ExprKind::Bool(false), span };
        let mut y: Vec<f64> = Vec::with_capacity(odes.len());
        for &(var, _) in &odes {
            let val = sv.bindings.get(var).cloned().ok_or_else(|| {
                self.algebra.fail(span, format!("ODE state `{var}` of `{}` has no initial value", sv.name))
            })?;
            y.push(self.value_to_f64(&dummy, val)?);
        }

        // Advance `t: s` automatically for non-autonomous systems without an explicit `ddt(t)`.
        let t_is_time = !state_names.contains("t")
            && info.scope.symbols.get("t").and_then(|s| s.ty.as_ref())
                == Some(&ValueType::Scalar(Dimension::TIME));
        let mut time_state: Option<f64> = if t_is_time {
            if let Some(val) = sv.bindings.get("t").cloned() {
                Some(self.value_to_f64(&dummy, val)?)
            } else {
                system_mentions_symbol(info.decl, "t").then_some(0.0)
            }
        } else {
            None
        };

        let ordered_derived = build_derived_schedule(info.decl, &state_names, time_state.is_some())
            .map_err(|msg| self.algebra.fail(span, msg))?;

        let n = y.len();
        let mut y_stage = vec![0.0; n];
        let t0 = time_state.unwrap_or(0.0);
        let half_dt = 0.5 * dt;

        for step in 0..steps {
            self.charge(1, span)?;
            let t_cur = time_state.map(|_| t0 + (step as f64) * dt);
            let t_mid = t_cur.map(|t| t + half_dt);
            let t_next = t_cur.map(|_| t0 + ((step + 1) as f64) * dt);
            if t_mid.is_some_and(|t| !t.is_finite()) || t_next.is_some_and(|t| !t.is_finite()) {
                return Err(self.sim_diverged(span, &sv.name));
            }
            let k1 = self.eval_sys_ode_rhs(info, &sv.bindings, &odes, &ordered_derived, &y, t_cur, span)?;
            if !advance_stage(&mut y_stage, &y, &k1, half_dt) { return Err(self.sim_diverged(span, &sv.name)); }
            let k2 = self.eval_sys_ode_rhs(info, &sv.bindings, &odes, &ordered_derived, &y_stage, t_mid, span)?;
            if !advance_stage(&mut y_stage, &y, &k2, half_dt) { return Err(self.sim_diverged(span, &sv.name)); }
            let k3 = self.eval_sys_ode_rhs(info, &sv.bindings, &odes, &ordered_derived, &y_stage, t_mid, span)?;
            if !advance_stage(&mut y_stage, &y, &k3, dt) { return Err(self.sim_diverged(span, &sv.name)); }
            let k4 = self.eval_sys_ode_rhs(info, &sv.bindings, &odes, &ordered_derived, &y_stage, t_next, span)?;
            for i in 0..n {
                y[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                if !y[i].is_finite() { return Err(self.sim_diverged(span, &sv.name)); }
            }
            if let Some(tn) = t_next { time_state = Some(tn); }
        }

        for (&(var, _), &val) in odes.iter().zip(&y) {
            sv.bindings.insert(var.to_owned(), Value::Tensor(Tensor::scalar(self.algebra.number(val, span))));
        }
        if let Some(t_end) = time_state {
            sv.bindings.insert("t".to_owned(), Value::Tensor(Tensor::scalar(self.algebra.number(t_end, span))));
        }
        for &(name, _) in &ordered_derived {
            sv.bindings.remove(name);
        }
        // Recompute all derived params and explicit algebraic equations in dependency order, then validate regimes.
        let recomputed = self.eval_in_system(info, &sv.bindings, |i| {
            let mut vals = Vec::with_capacity(ordered_derived.len());
            for &(name, expr) in &ordered_derived {
                if !i.expr_symbols_bound(expr) { continue; }
                let expected = info.scope.symbols.get(name).and_then(|s| s.ty.as_ref());
                match i.eval_coerced(expr, expected) {
                    Ok(v) => {
                        i.push_local(name, v.clone(), expected.cloned());
                        vals.push((name.to_owned(), v));
                    }
                    Err(Halt::Irreducible) => {}
                    Err(err) => return Err(err),
                }
            }
            Ok(vals)
        })?;
        for (k, v) in recomputed {
            sv.bindings.insert(k, v);
        }
        sv.bindings = self.build_system_bindings(info, sv.bindings, span, true)?;
        Ok(Value::System(Box::new(sv)))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_sys_ode_rhs(
        &mut self,
        info: &'a SystemInfo<'a>,
        base_bindings: &BTreeMap<String, Value<A::Scalar>>,
        odes: &[(&'a str, &'a Expr)],
        derived: &[(&'a str, &'a Expr)],
        y: &[f64],
        t_val: Option<f64>,
        span: Span,
    ) -> Outcome<Vec<f64>> {
        let mut trial = base_bindings.clone();
        for (&(var, _), &val) in odes.iter().zip(y) {
            trial.insert(var.to_owned(), Value::Tensor(Tensor::scalar(self.algebra.number(val, span))));
        }
        if let Some(t) = t_val {
            trial.insert("t".to_owned(), Value::Tensor(Tensor::scalar(self.algebra.number(t, span))));
        }
        for &(name, _) in derived {
            trial.remove(name);
        }
        self.eval_in_system(info, &trial, |i| {
            for &(name, expr) in derived {
                if !i.expr_symbols_bound(expr) { continue; }
                let expected = info.scope.symbols.get(name).and_then(|s| s.ty.as_ref());
                match i.eval_coerced(expr, expected) {
                    Ok(v) => i.push_local(name, v, expected.cloned()),
                    Err(Halt::Irreducible) => {}
                    Err(err) => return Err(err),
                }
            }
            let mut out = Vec::with_capacity(odes.len());
            for &(_, rhs) in odes {
                let v = i.eval(rhs)?;
                out.push(i.value_to_f64(rhs, v)?);
            }
            Ok(out)
        })
    }

    fn sim_diverged(&self, span: Span, sys_name: &str) -> Halt {
        self.algebra.fail(span, format!("`simulate` diverged to non-finite state in `{sys_name}`"))
    }
}

fn extract_odes(decl: &SystemDecl) -> Result<Vec<(&str, &Expr)>, String> {
    let mut odes = Vec::new();
    let mut seen = BTreeSet::new();
    for eq in &decl.equations {
        let pair = ddt_target(&eq.lhs)
            .map(|v| (v, &eq.rhs))
            .or_else(|| ddt_target(&eq.rhs).map(|v| (v, &eq.lhs)));
        if let Some((var, rhs)) = pair {
            if !seen.insert(var) {
                return Err(format!("system `{}` defines multiple `ddt({var})` equations", decl.name.name));
            }
            odes.push((var, rhs));
        }
    }
    Ok(odes)
}

fn build_derived_schedule<'a>(
    decl: &'a SystemDecl,
    state_names: &BTreeSet<&str>,
    has_time: bool,
) -> Result<Vec<(&'a str, &'a Expr)>, String> {
    let mut defs: Vec<(&'a str, &'a Expr, BTreeSet<&'a str>)> = Vec::new();
    let mut defined: BTreeSet<&str> = BTreeSet::new();
    let is_state = |n: &str| state_names.contains(n) || (has_time && n == "t");
    for p in &decl.params {
        if let Some(expr) = &p.value {
            let name = p.name.name.as_str();
            if !is_state(name) && defined.insert(name) {
                defs.push((name, expr, expr_deps(expr)));
            }
        }
    }
    for eq in &decl.equations {
        if let ExprKind::Symbol(lhs_name) = &eq.lhs.kind {
            let name = lhs_name.as_str();
            if !is_state(name) && !has_derivative(&eq.rhs) && defined.insert(name) {
                defs.push((name, &eq.rhs, expr_deps(&eq.rhs)));
            }
        }
    }
    let mut changing: BTreeSet<&str> = state_names.clone();
    if has_time { changing.insert("t"); }
    loop {
        let mut added = false;
        for &(name, _, ref deps) in &defs {
            if !changing.contains(name) && deps.iter().any(|d| changing.contains(d)) {
                changing.insert(name);
                added = true;
            }
        }
        if !added { break; }
    }
    let mut remaining: Vec<_> = defs.into_iter().filter(|(n, _, _)| changing.contains(n)).collect();
    let rem_names: BTreeSet<&str> = remaining.iter().map(|(n, _, _)| *n).collect();
    let mut ready: BTreeSet<&str> = state_names.clone();
    if has_time { ready.insert("t"); }
    let mut ordered = Vec::with_capacity(remaining.len());
    loop {
        let before = ordered.len();
        let mut next = Vec::new();
        for (name, expr, deps) in remaining {
            if deps.iter().any(|d| rem_names.contains(d) && !ready.contains(d)) {
                next.push((name, expr, deps));
            } else {
                ready.insert(name);
                ordered.push((name, expr));
            }
        }
        remaining = next;
        if ordered.len() == before {
            if !remaining.is_empty() {
                let names: Vec<_> = remaining.iter().map(|(n, _, _)| *n).collect();
                return Err(format!(
                    "cyclic algebraic dependency among `{}` in `{}`",
                    names.join(", "),
                    decl.name.name
                ));
            }
            break;
        }
    }
    Ok(ordered)
}

fn ddt_target(expr: &Expr) -> Option<&str> {
    let ExprKind::Call { function, args } = &expr.kind else { return None };
    if function.name != "ddt" || args.len() != 1 { return None; }
    match &args[0].kind { ExprKind::Symbol(name) => Some(name.as_str()), _ => None }
}

fn expr_deps(expr: &Expr) -> BTreeSet<&str> {
    let mut syms = Vec::new();
    collect_symbols(expr, &mut syms);
    syms.into_iter().map(|(n, _)| n).collect()
}

fn system_mentions_symbol(decl: &SystemDecl, target: &str) -> bool {
    decl.equations.iter().any(|eq| expr_deps(&eq.rhs).contains(target) || expr_deps(&eq.lhs).contains(target))
        || decl.params.iter().any(|p| p.value.as_ref().is_some_and(|e| expr_deps(e).contains(target)))
}

fn advance_stage(dst: &mut [f64], base: &[f64], slope: &[f64], h: f64) -> bool {
    for ((out, &yi), &ki) in dst.iter_mut().zip(base).zip(slope) {
        let v = yi + h * ki;
        if !v.is_finite() { return false; }
        *out = v;
    }
    true
}
