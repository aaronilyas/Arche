//! Static checking of mutating statements: simple/compound/indexed/field assignments and `push` calls.
//! Inputs: `&AssignTarget`, `Option<BinaryOp>`, `&Expr`, `&Scope`; outputs: pushed `Diagnostic`s.

use crate::ast::{AssignTarget, BinaryOp, Expr, ExprKind};
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::infer::Inference;
use crate::scope::Scope;
use crate::span::Span;
use crate::types::{Typing, ValueType};

impl Inference<'_> {
    pub(crate) fn assignment(
        &mut self,
        span: Span,
        target: &AssignTarget,
        op: Option<BinaryOp>,
        value: &Expr,
        scope: &Scope,
    ) {
        let var = target.var_ident();
        let Some(symbol) = scope.symbols.get(&var.name) else {
            let error = unresolved(&var.name, "variable");
            self.diagnostics.push(Diagnostic::new(error, var.span));
            self.within(scope).infer(value);
            return;
        };
        if !scope.mutable.contains(&var.name) {
            self.report(var.span, "only variables declared with `let mut` can be assigned to");
        }
        let target_ty = match target {
            AssignTarget::Var(_) => Typing::from(symbol.ty.as_ref()),
            AssignTarget::Index { index, .. } => {
                let idx_ty = self.within(scope).infer(index);
                self.check_index_type(index.span, &idx_ty);
                if matches!(idx_ty, Typing::IntLit | Typing::ZeroLit) {
                    self.concretize(index, &ValueType::Int);
                }
                match &symbol.ty {
                    Some(ValueType::List(elem)) => Typing::from(elem.as_ref()),
                    Some(other) => {
                        self.report(span, &format!("cannot assign to index of `{other}`"));
                        Typing::Unknown
                    }
                    None => Typing::Unknown,
                }
            }
            AssignTarget::Field { field, .. } => match &symbol.ty {
                Some(ValueType::Struct(sname)) => {
                    match self.context.types.structs.get(sname).and_then(|s| s.field(&field.name)) {
                        Some(fty) => Typing::from(fty.as_ref()),
                        None => {
                            self.report(field.span, &format!("struct `{sname}` has no field `{}`", field.name));
                            Typing::Unknown
                        }
                    }
                }
                Some(other) => {
                    self.report(field.span, &format!("cannot assign to field of `{other}`"));
                    Typing::Unknown
                }
                None => Typing::Unknown,
            },
        };
        let found = if matches!(op, Some(BinaryOp::Mul | BinaryOp::Div)) {
            self.within(scope).factor(value)
        } else {
            self.within(scope)
                .infer_expected(value, op.is_none().then_some(&target_ty))
        };
        let rhs_ty = if let Some(bin) = op {
            self.within(scope)
                .binary_types(value, bin, target_ty.clone(), var.span, found, value.span)
        } else {
            found
        };
        if target_ty.unify(&rhs_ty).is_none() {
            let label = match op {
                Some(b) => format!("{} {}=", var.name, b.symbol()),
                None => format!("{} =", var.name),
            };
            self.conflict(&label, &target_ty, &rhs_ty, value.span);
        } else if let Some(bin) = op {
            match &target_ty {
                Typing::Int => self.concretize(value, &ValueType::Int),
                Typing::Rat => self.concretize(value, &ValueType::Rat),
                Typing::Complex(Some(d)) if matches!(bin, BinaryOp::Add | BinaryOp::Sub) => {
                    self.concretize(value, &ValueType::Complex(*d));
                }
                _ => {}
            }
        }
    }

    pub(crate) fn effect_stmt(&mut self, expr: &Expr, scope: &Scope) {
        let (var_expr, item_expr) = match &expr.kind {
            ExprKind::MethodCall(mc) if mc.method.name == "push" => {
                if mc.args.len() != 1 {
                    self.report(expr.span, "`push` takes 1 argument");
                    return;
                }
                (&mc.receiver, &mc.args[0])
            }
            ExprKind::Call { function, args } if function.name == "push" => {
                if args.len() != 2 {
                    self.report(expr.span, "`push` takes 2 arguments: `push(list, value)`");
                    return;
                }
                (&args[0], &args[1])
            }
            _ => return,
        };
        let ExprKind::Symbol(name) = &var_expr.kind else {
            self.report(var_expr.span, "`push` requires a mutable `List` variable");
            return;
        };
        let Some(symbol) = scope.symbols.get(name) else {
            let error = unresolved(name, "variable");
            self.diagnostics.push(Diagnostic::new(error, var_expr.span));
            self.within(scope).infer(item_expr);
            return;
        };
        if !scope.mutable.contains(name) {
            self.report(var_expr.span, "cannot `push` onto immutable list; declare with `let mut`");
        }
        let expected = match &symbol.ty {
            Some(ValueType::List(elem)) => Typing::from(elem.as_ref()),
            Some(ValueType::Vector(..)) => {
                self.report(
                    var_expr.span,
                    "cannot `push` onto a fixed-size vector; annotate with `List<T>`",
                );
                return;
            }
            Some(other) => {
                self.report(var_expr.span, &format!("cannot `push` onto `{other}`"));
                return;
            }
            None => Typing::Unknown,
        };
        let found = self.within(scope).infer_expected(item_expr, Some(&expected));
        if expected.unify(&found).is_none() {
            self.conflict("push", &expected, &found, item_expr.span);
        }
    }
}
