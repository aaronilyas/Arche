//! Pattern typing and exhaustiveness checking for `match` expressions and statements.
//! Inputs: scrutinee `&Expr`/`&Typing`, `&[MatchArm]`, optional expected `Typing`; outputs: `Typing` and `Diagnostic`s.

use crate::ast::{Expr, ExprKind, MatchArm, Pattern};
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::infer::Inference;
use crate::scope::Symbol;
use crate::types::{Typing, ValueType};
use std::collections::BTreeSet;

impl Inference<'_> {
    pub fn match_expr(
        &mut self,
        expr: &Expr,
        scrutinee: &Expr,
        arms: &[MatchArm],
        expected: Option<&Typing>,
    ) -> Typing {
        let target = self.infer(scrutinee);
        self.check_match_arms(expr, scrutinee, &target, arms, true, expected)
    }

    pub fn check_match_arms(
        &mut self,
        span_expr: &Expr,
        scrutinee: &Expr,
        target: &Typing,
        arms: &[MatchArm],
        needs_value: bool,
        expected: Option<&Typing>,
    ) -> Typing {
        let mut covered_variants = BTreeSet::new();
        let mut covered_bools = (false, false);
        let mut has_catchall = false;
        let mut result_ty = expected.cloned().unwrap_or(Typing::Unknown);

        for arm in arms {
            let mut inner = self.scope.clone();
            match &arm.pattern {
                Pattern::Wildcard => has_catchall = true,
                Pattern::Ident(id) => {
                    has_catchall = true;
                    let settled = target.settled();
                    if let Some(vt) = &settled {
                        self.record_type(id.span, vt.clone());
                    }
                    let sym = Symbol::variable(settled, id.span);
                    inner.symbols.insert(id.name.clone(), sym);
                    inner.mutable.remove(&id.name);
                }
                Pattern::Int(_) => {
                    if Typing::Int.unify(target).is_none() {
                        self.conflict("match pattern", target, &Typing::Int, arm.span);
                    } else if matches!(target, Typing::IntLit | Typing::ZeroLit) {
                        self.concretize(scrutinee, &ValueType::Int);
                    }
                }
                Pattern::Bool(v) => {
                    if Typing::Bool.unify(target).is_none() {
                        self.conflict("match pattern", target, &Typing::Bool, arm.span);
                    }
                    if *v { covered_bools.0 = true; } else { covered_bools.1 = true; }
                }
                Pattern::EnumVariant { enum_name, variant, bindings } => {
                    let pat_ty = Typing::Enum(enum_name.name.clone());
                    if pat_ty.unify(target).is_none() {
                        self.conflict("match pattern", target, &pat_ty, arm.span);
                    } else if let Some(def) = self.context.types.enums.get(&enum_name.name) {
                        if let Some(fields) = def.variant(&variant.name) {
                            covered_variants.insert(variant.name.as_str());
                            if fields.len() != bindings.len() {
                                let msg = format!(
                                    "pattern `{}::{}` expects {} binding(s), found {}",
                                    enum_name.name, variant.name, fields.len(), bindings.len()
                                );
                                self.report(arm.span, &msg);
                            }
                            for (binding, fty) in bindings.iter().zip(fields) {
                                if binding.name != "_" {
                                    if let Some(vt) = fty {
                                        self.record_type(binding.span, vt.clone());
                                    }
                                    let sym = Symbol::variable(fty.clone(), binding.span);
                                    inner.symbols.insert(binding.name.clone(), sym);
                                    inner.mutable.remove(&binding.name);
                                }
                            }
                        } else {
                            let msg = format!("enum `{}` has no variant `{}`", enum_name.name, variant.name);
                            self.report(variant.span, &msg);
                        }
                    } else {
                        let error = unresolved(&enum_name.name, "enum");
                        self.diagnostics.push(Diagnostic::new(error, enum_name.span));
                    }
                }
            }
            if needs_value {
                let found = self.within(&inner).infer_expected(&arm.body, expected);
                match result_ty.unify(&found) {
                    Some(u) => result_ty = u,
                    None => self.conflict("match arms", &result_ty, &found, arm.body.span),
                }
            } else if let ExprKind::Block(b) = &arm.body.kind {
                self.effect_block(b, inner);
            } else {
                self.within(&inner).infer(&arm.body);
            }
        }

        if !has_catchall {
            self.check_exhaustiveness(span_expr, target, &covered_variants, covered_bools);
        }
        if needs_value {
            self.record_raw(span_expr.span, &result_ty);
            if let Some(vt) = result_ty.settled_concrete() {
                for arm in arms {
                    self.concretize(&arm.body, &vt);
                }
                self.record_type(span_expr.span, vt);
            }
        }
        result_ty
    }

    fn check_exhaustiveness(
        &mut self,
        span_expr: &Expr,
        target: &Typing,
        covered_variants: &BTreeSet<&str>,
        covered_bools: (bool, bool),
    ) {
        match target {
            Typing::Enum(name) => {
                if let Some(def) = self.context.types.enums.get(name) {
                    let missing: Vec<_> = def
                        .variants
                        .iter()
                        .filter(|(v, _)| !covered_variants.contains(v.as_str()))
                        .map(|(v, _)| v.as_str())
                        .collect();
                    if !missing.is_empty() {
                        self.invalid(
                            span_expr,
                            format!("non-exhaustive `match` on `{name}`: missing {}", missing.join(", ")),
                        );
                    }
                }
            }
            Typing::Bool if !(covered_bools.0 && covered_bools.1) => {
                self.invalid(span_expr, "non-exhaustive `match` on `bool`".to_owned());
            }
            Typing::Int | Typing::IntLit | Typing::ZeroLit => {
                self.invalid(
                    span_expr,
                    "non-exhaustive `match` on `int`: add a `_` wildcard arm".to_owned(),
                );
            }
            Typing::Unknown => {}
            other => {
                self.invalid(span_expr, format!("cannot `match` on value of type {other}"));
            }
        }
    }
}
