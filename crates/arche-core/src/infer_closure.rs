//! Type inference for closures (`|x: m| -> m^2 { ... }`, untyped `|x| ...`) and indirect/local function calls.
//! Inputs: `&Expr`, `&ClosureExpr`, optional expected `&Typing`, argument `&[Expr]`; outputs: `Typing`, recorded `TypeTable` entries.

use crate::ast::{ClosureExpr, Expr, ExprKind};
use crate::declarations::report_duplicates;
use crate::infer::Inference;
use crate::scope::{Scope, Symbol};
use crate::span::Span;
use crate::types::{Typing, ValueType};

/// How `return` statements are checked inside a `fn` or closure body.
pub enum ReturnMode<'a> {
    /// Expected return type is known upfront (`fn` return annotation or closure expected type).
    Fixed(Typing),
    /// Closure without a known return type: unify every `return` statement into this slot.
    Infer(&'a mut Option<Typing>),
}

impl ReturnMode<'_> {
    pub fn reborrow(&mut self) -> ReturnMode<'_> {
        match self {
            Self::Fixed(t) => ReturnMode::Fixed(t.clone()),
            Self::Infer(slot) => ReturnMode::Infer(slot),
        }
    }
}

impl Inference<'_> {
    /// Checks a `return value;` statement against the enclosing function or closure return mode.
    pub(crate) fn check_return(&mut self, stmt_span: Span, value: &Expr, scope: &Scope) {
        let exp = match &self.returns {
            Some(ReturnMode::Fixed(t)) => Some(t.clone()),
            Some(ReturnMode::Infer(slot)) => (**slot).clone(),
            None => None,
        };
        let found = self.within(scope).infer_expected(value, exp.as_ref());
        match &mut self.returns {
            None => self.report(
                stmt_span,
                "`return` is only possible as a statement of a function, not within an expression",
            ),
            Some(ReturnMode::Fixed(t)) => {
                if t.unify(&found).is_none() {
                    let expected = t.clone();
                    self.conflict("return", &expected, &found, value.span);
                }
            }
            Some(ReturnMode::Infer(slot)) => match slot.as_ref() {
                None => **slot = Some(found),
                Some(prev) => match prev.unify(&found) {
                    Some(u) => **slot = Some(u),
                    None => {
                        let expected = prev.clone();
                        self.conflict("return", &expected, &found, value.span);
                    }
                },
            },
        }
    }

    /// Typechecks a closure literal, using `expected` (`Typing::Fn`) to infer untyped parameters.
    pub fn closure(&mut self, expr: &Expr, cl: &ClosureExpr, expected: Option<&Typing>) -> Typing {
        report_duplicates("parameter", cl.params.iter().map(|p| &p.name), self.diagnostics);

        let (exp_params, exp_ret) = match expected {
            Some(Typing::Fn(sig)) => (
                Some(sig.0.as_slice()),
                (!matches!(sig.1, Typing::Unknown)).then_some(&sig.1),
            ),
            _ => (None, None),
        };
        if let Some(eps) = exp_params {
            if eps.len() != cl.params.len() {
                let reason = format!(
                    "closure has {} parameter(s), expected {}",
                    cl.params.len(),
                    eps.len()
                );
                return self.invalid(expr, reason);
            }
        }

        // Closures capture outer variables by value: mutating outer `let mut` bindings is disallowed.
        let mut child_scope = self.scope.clone();
        child_scope.mutable.clear();
        let mut param_typings = Vec::with_capacity(cl.params.len());
        let mut param_vts = Vec::with_capacity(cl.params.len());
        for (idx, param) in cl.params.iter().enumerate() {
            let exp_ty = exp_params.and_then(|eps| eps.get(idx));
            let resolved = match (&param.ty, exp_ty) {
                (Some(ann), Some(exp)) => {
                    let vt = ValueType::resolve(
                        self.context.source,
                        ann,
                        self.context.types,
                        self.diagnostics,
                    );
                    let t = Typing::from(vt.as_ref());
                    if exp.unify(&t).is_none() {
                        let op = format!("closure parameter {}", param.name.name);
                        self.conflict(&op, exp, &t, param.name.span);
                    }
                    (t, vt)
                }
                (Some(ann), None) => {
                    let vt = ValueType::resolve(
                        self.context.source,
                        ann,
                        self.context.types,
                        self.diagnostics,
                    );
                    (Typing::from(vt.as_ref()), vt)
                }
                (None, Some(exp)) => {
                    let vt = exp.settled();
                    (exp.clone(), vt)
                }
                (None, None) => {
                    let reason = format!(
                        "closure parameter `{}` needs a type annotation (e.g. `|{}: m| ...`)",
                        param.name.name, param.name.name
                    );
                    self.invalid(expr, reason);
                    (Typing::Unknown, None)
                }
            };
            if let Some(vt) = &resolved.1 {
                self.record_type(param.name.span, vt.clone());
            }
            child_scope
                .symbols
                .insert(param.name.name.clone(), Symbol::variable(resolved.1.clone(), param.name.span));
            param_typings.push(resolved.0);
            param_vts.push(resolved.1);
        }

        let explicit_ret_vt = cl.returns.as_ref().and_then(|r| {
            ValueType::resolve(self.context.source, r, self.context.types, self.diagnostics)
        });
        let explicit_ret_failed = cl.returns.is_some() && explicit_ret_vt.is_none();
        let expected_ret = match (&explicit_ret_vt, exp_ret) {
            (Some(vt), Some(exp)) => {
                let t = Typing::from(vt);
                if exp.unify(&t).is_none() {
                    self.conflict("closure return type", exp, &t, cl.returns.as_ref().map_or(expr.span, |r| r.span));
                }
                Some(t)
            }
            (Some(vt), None) => Some(Typing::from(vt)),
            (None, Some(exp)) if !explicit_ret_failed => Some(exp.clone()),
            _ => None,
        };

        let mut inferred_ret: Option<Typing> = None;
        let found_ret = {
            let returns = if let Some(exp) = &expected_ret {
                Some(ReturnMode::Fixed(exp.clone()))
            } else if explicit_ret_failed {
                Some(ReturnMode::Fixed(Typing::Unknown))
            } else {
                Some(ReturnMode::Infer(&mut inferred_ret))
            };
            let mut inner = Inference {
                context: self.context,
                scope: &child_scope,
                geometry: self.geometry,
                report_undeclared: self.report_undeclared,
                returns,
                in_loop: false,
                diagnostics: self.diagnostics,
                type_table: self.type_table.as_deref_mut(),
            };
            inner.infer_expected(&cl.body, expected_ret.as_ref())
        };
        let diverges_without_tail =
            matches!(&cl.body.kind, ExprKind::Block(b) if b.tail.is_none() && b.diverges());
        let final_ret = match (&expected_ret, inferred_ret) {
            (Some(exp), _) => match exp.unify(&found_ret) {
                Some(u) => {
                    if let Some(vt) = u.settled_concrete() {
                        self.concretize(&cl.body, &vt);
                    }
                    u
                }
                None => {
                    self.conflict("closure return value", exp, &found_ret, cl.body.span);
                    exp.clone()
                }
            },
            (None, Some(ret_ty)) if diverges_without_tail => ret_ty,
            (None, Some(ret_ty)) => match ret_ty.unify(&found_ret) {
                Some(u) => {
                    if let Some(vt) = u.settled_concrete() {
                        self.concretize(&cl.body, &vt);
                    }
                    u
                }
                None => {
                    self.conflict("closure return value", &ret_ty, &found_ret, cl.body.span);
                    ret_ty
                }
            },
            (None, None) => found_ret,
        };

        let fn_typing = Typing::Fn(Box::new((param_typings, final_ret)));
        if let Some(fn_vt) = fn_typing.settled() {
            self.record_type(expr.span, fn_vt);
        }
        fn_typing
    }

    /// Typechecks an indirect call `callee(args...)`.
    pub fn call_expr(&mut self, expr: &Expr, callee: &Expr, args: &[Expr]) -> Typing {
        let callee_ty = self.infer(callee);
        self.call_fn_typing(expr, callee.span.slice(self.context.source), callee_ty, args)
    }

    /// Checks `args` against a callable `Typing::Fn(params, ret)`.
    pub(crate) fn call_fn_typing(
        &mut self,
        expr: &Expr,
        label: &str,
        callee_ty: Typing,
        args: &[Expr],
    ) -> Typing {
        match callee_ty {
            Typing::Unknown => {
                for a in args { self.infer(a); }
                Typing::Unknown
            }
            Typing::Fn(sig) => {
                let (params, ret) = (sig.0, sig.1);
                if params.len() != args.len() {
                    for a in args { self.infer(a); }
                    let plural = if params.len() == 1 { "" } else { "s" };
                    return self.invalid(
                        expr,
                        format!("`{label}` takes {} argument{plural}, found {}", params.len(), args.len()),
                    );
                }
                for (idx, (expected, arg)) in params.iter().zip(args).enumerate() {
                    let found = self.infer_expected(arg, Some(expected));
                    if expected.unify(&found).is_none() {
                        let op = format!("argument {} of {label}", idx + 1);
                        self.conflict(&op, expected, &found, arg.span);
                    }
                }
                ret
            }
            other => {
                for a in args { self.infer(a); }
                self.invalid(expr, format!("`{label}` has type {other} and cannot be called"))
            }
        }
    }
}
