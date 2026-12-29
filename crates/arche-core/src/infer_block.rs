//! Typing of blocks, `if`, `while`, `for`, `let`, `break`/`continue`, and `return`.
//! Inputs: `&Block`, `&Stmt`, `&Expr`; outputs: `Typing` of block values and pushed `Diagnostic`s.

use crate::ast::{
    Block, Branches, DeriveBody, DeriveStepKind, Expr, ExprKind, ForSource, Ident, LetTarget, Stmt,
    StmtKind, TypeExpr,
};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::infer::{literal_number, Inference};
use crate::scope::{Scope, Symbol};
use crate::span::Span;
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;

/// Most steps a run may take: a step is a statement, a loop iteration, a call, or a computed component.
pub const MAX_STEPS: usize = 10_000_000;

const NUMBER: Typing = Typing::scalar(Some(Dimension::DIMENSIONLESS));

impl Inference<'_> {
    pub fn value_block_expected(&mut self, block: &Block, expected: Option<&Typing>) -> Typing {
        let mut scope = self.scope.clone();
        self.statements(&block.statements, &mut scope);
        if let Some(tail) = &block.tail {
            return self.within(&scope).tail(tail, expected);
        }
        if !block.diverges() {
            let reason = "this block can end without a value; end it with an expression";
            self.report(block.span, reason);
        }
        Typing::Unknown
    }

    pub fn derive_value_expected(&mut self, body: &DeriveBody, expected: Option<&Typing>) -> Typing {
        let mut scope = self.scope.clone();
        for step in &body.steps {
            match &step.kind {
                DeriveStepKind::Bind { name, ty, expr } => {
                    self.let_stmt(&LetTarget::Ident(name.clone()), false, ty.as_ref(), expr, &mut scope);
                }
                DeriveStepKind::Chain { expr } => {
                    self.within(&scope).infer(expr);
                }
                DeriveStepKind::Assert { lhs, op, rhs } => {
                    self.within(&scope).comparison(*op, lhs, rhs);
                }
            }
        }
        self.within(&scope).tail(&body.conclude, expected)
    }

    pub fn effect_block(&mut self, block: &Block, mut scope: Scope) {
        self.statements(&block.statements, &mut scope);
        if let Some(tail) = &block.tail {
            self.within(&scope).infer(tail);
            self.report(tail.span, "this value is not used");
        }
    }

    pub fn conditional_expected(
        &mut self,
        expr: &Expr,
        branches: &Branches,
        expected: Option<&Typing>,
    ) -> Typing {
        self.condition("if", &branches.condition);
        let then_ty = self.value_block_expected(&branches.then, expected);
        let Some(otherwise) = &branches.otherwise else {
            return self.invalid(expr, "an `if` with a value needs an `else`".to_owned());
        };
        let else_ty = self.value_block_expected(otherwise, expected);
        let unified = then_ty.unify(&else_ty).unwrap_or_else(|| {
            let span = otherwise.tail.as_ref().map_or(otherwise.span, |t| t.span);
            self.conflict("if branches", &then_ty, &else_ty, span);
            Typing::Unknown
        });
        self.record_raw(expr.span, &unified);
        if let Some(vt) = unified.settled_concrete() {
            self.concretize_block(&branches.then, &vt);
            self.concretize_block(otherwise, &vt);
            self.record_type(expr.span, vt);
        }
        unified
    }

    fn tail(&mut self, expr: &Expr, expected: Option<&Typing>) -> Typing {
        let ty = match &expr.kind {
            ExprKind::If(branches) => self.conditional_expected(expr, branches, expected),
            ExprKind::Match(m) => self.match_expr(expr, &m.scrutinee, &m.arms, expected),
            _ => return self.infer_expected(expr, expected),
        };
        self.record_raw(expr.span, &ty);
        if let Some(vt) = expected.and_then(Typing::settled_concrete) {
            self.concretize(expr, &vt);
        }
        ty
    }

    fn statements(&mut self, statements: &[Stmt], scope: &mut Scope) {
        for statement in statements {
            match &statement.kind {
                StmtKind::Let { target, mutable, ty, value } => {
                    self.let_stmt(target, *mutable, ty.as_ref(), value, scope);
                }
                StmtKind::Assign { target, op, value } => {
                    self.assignment(statement.span, target, *op, value, scope);
                }
                StmtKind::If(branches) => {
                    self.within(scope).condition("if", &branches.condition);
                    for block in branches.blocks() {
                        self.effect_block(block, scope.clone());
                    }
                }
                StmtKind::While { condition, body } => {
                    self.within(scope).condition("while", condition);
                    let prev = self.in_loop;
                    self.in_loop = true;
                    self.effect_block(body, scope.clone());
                    self.in_loop = prev;
                }
                StmtKind::For { counter, source, body } => {
                    self.for_stmt(statement.span, counter, source, body, scope);
                }
                StmtKind::Match { scrutinee, arms } => {
                    let target = self.within(scope).infer(scrutinee);
                    self.within(scope).check_match_arms(scrutinee, scrutinee, &target, arms, false, None);
                }
                StmtKind::Expr(expr) => self.effect_stmt(expr, scope),
                StmtKind::Break | StmtKind::Continue => {
                    if !self.in_loop {
                        self.report(
                            statement.span,
                            "`break` and `continue` are only allowed inside a loop",
                        );
                    }
                }
                StmtKind::Return(value) => self.check_return(statement.span, value, scope),
            }
        }
    }

    fn let_stmt(
        &mut self,
        target: &LetTarget,
        mutable: bool,
        annotation: Option<&TypeExpr>,
        value: &Expr,
        scope: &mut Scope,
    ) {
        let declared = annotation.and_then(|a| {
            ValueType::resolve(self.context.source, a, self.context.types, self.diagnostics)
        });
        let expected_typing = declared.as_ref().map(Typing::from);
        let found = self.within(scope).infer_expected(value, expected_typing.as_ref());
        if let Some(exp) = &expected_typing {
            if exp.unify(&found).is_none() {
                self.conflict("let", exp, &found, value.span);
            }
        }
        let resolved = declared.or_else(|| found.settled());
        if let Some(vt) = &resolved {
            self.concretize(value, vt);
        }
        match target {
            LetTarget::Ident(name) => {
                if resolved.is_none() && matches!(found, Typing::List(None)) {
                    self.report(
                        name.span,
                        "cannot infer element type of empty `[]`; add a type annotation such as `: List<int>`",
                    );
                }
                if let Some(vt) = &resolved {
                    self.record_type(name.span, vt.clone());
                }
                if mutable {
                    scope.mutable.insert(name.name.clone());
                } else {
                    scope.mutable.remove(&name.name);
                }
                scope.symbols.insert(name.name.clone(), Symbol::variable(resolved, name.span));
            }
            LetTarget::Tuple(names) => {
                let elem_tys: Vec<Option<ValueType>> = match &resolved {
                    Some(ValueType::Tuple(elems)) if elems.len() == names.len() => {
                        elems.iter().cloned().map(Some).collect()
                    }
                    Some(ValueType::Tuple(elems)) => {
                        self.report(value.span, &format!("cannot destructure tuple of length {} into {} variables", elems.len(), names.len()));
                        vec![None; names.len()]
                    }
                    Some(other) => {
                        self.conflict("let tuple", &Typing::Tuple(vec![]), &Typing::from(other), value.span);
                        vec![None; names.len()]
                    }
                    None => match &found {
                        Typing::Tuple(elems) if elems.len() == names.len() => elems
                            .iter()
                            .zip(names)
                            .map(|(ty, name)| {
                                if matches!(ty, Typing::List(None)) {
                                    self.report(name.span, "cannot infer element type of empty `[]`; add a type annotation");
                                }
                                ty.settled()
                            })
                            .collect(),
                        Typing::Tuple(elems) => {
                            self.report(value.span, &format!("cannot destructure tuple of length {} into {} variables", elems.len(), names.len()));
                            vec![None; names.len()]
                        }
                        Typing::Unknown => vec![None; names.len()],
                        other => {
                            self.conflict("let tuple", &Typing::Tuple(vec![]), other, value.span);
                            vec![None; names.len()]
                        }
                    },
                };
                for (name, ety) in names.iter().zip(elem_tys) {
                    if let Some(vt) = &ety { self.record_type(name.span, vt.clone()); }
                    scope.mutable.remove(&name.name);
                    scope.symbols.insert(name.name.clone(), Symbol::variable(ety, name.span));
                }
            }
        }
    }

    fn for_stmt(&mut self, span: Span, counter: &Ident, source: &ForSource, body: &Block, scope: &Scope) {
        let counter_ty = match source {
            ForSource::Range { start, end } => self.range(span, start, end, scope),
            ForSource::Iterable(expr) => match self.within(scope).infer(expr) {
                Typing::Unknown | Typing::List(None) => None,
                Typing::List(Some(elem)) => elem.settled(),
                Typing::Tensor(Shape::Vector(_), dim) => Some(ValueType::Scalar(dim.unwrap_or_default())),
                other => {
                    self.conflict("for loop", &Typing::List(None), &other, expr.span);
                    None
                }
            },
        };
        if let Some(vt) = &counter_ty {
            self.record_type(counter.span, vt.clone());
        }
        let mut inner = scope.clone();
        inner.symbols.insert(counter.name.clone(), Symbol::variable(counter_ty, counter.span));
        inner.mutable.remove(&counter.name);
        let prev = self.in_loop;
        self.in_loop = true;
        self.effect_block(body, inner);
        self.in_loop = prev;
    }

    fn range(&mut self, span: Span, start: &Expr, end: &Expr, scope: &Scope) -> Option<ValueType> {
        let (s_ty, e_ty) = (self.within(scope).infer(start), self.within(scope).infer(end));
        let is_int = s_ty == Typing::Int
            || e_ty == Typing::Int
            || (matches!(s_ty, Typing::IntLit | Typing::ZeroLit)
                && matches!(e_ty, Typing::IntLit | Typing::ZeroLit));
        let expected = if is_int { Typing::Int } else { NUMBER };
        for (bound, found) in [(start, &s_ty), (end, &e_ty)] {
            if expected.unify(found).is_none() {
                self.conflict("for range", &expected, found, bound.span);
            }
            if literal_number(bound).is_some_and(|v| v.fract() != 0.0) {
                self.report(bound.span, "the bounds of a range must be integers");
            }
        }
        if let (Some(s), Some(e)) = (literal_number(start), literal_number(end)) {
            if e - s > MAX_STEPS as f64 {
                self.report(span, &format!("a loop can have at most {MAX_STEPS} iterations"));
            }
        }
        let bound_vt = if is_int { ValueType::Int } else { ValueType::Scalar(Dimension::DIMENSIONLESS) };
        self.concretize(start, &bound_vt);
        self.concretize(end, &bound_vt);
        Some(bound_vt)
    }

    pub fn within<'s>(&'s mut self, scope: &'s Scope) -> Inference<'s> {
        Inference {
            context: self.context,
            scope,
            geometry: self.geometry,
            report_undeclared: self.report_undeclared,
            returns: self.returns.as_mut().map(|r| r.reborrow()),
            in_loop: self.in_loop,
            diagnostics: self.diagnostics,
            type_table: self.type_table.as_deref_mut(),
        }
    }

    pub fn report(&mut self, span: Span, reason: &str) {
        let error = ArcheError::InvalidExpression {
            expression: span.slice(self.context.source).to_owned(),
            reason: reason.to_owned(),
        };
        self.diagnostics.push(Diagnostic::new(error, span));
    }
}
