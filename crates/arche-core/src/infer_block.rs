//! Typing of blocks, statements, and `if`: scoping, mutability, loop bounds, and return types.
//! Inputs: `&Block`, `&Stmt`, `&Expr`; outputs: `Typing` of block values and pushed `Diagnostic`s.

use crate::ast::{Block, Branches, Expr, ExprKind, Ident, Stmt, StmtKind, TypeExpr};
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::infer::Inference;
use crate::scope::{Scope, Symbol};
use crate::span::Span;
use crate::types::{Typing, ValueType};
use crate::units::Dimension;

/// Most steps a run may take: a step is a statement, a loop iteration, a call, or a computed component.
pub const MAX_STEPS: usize = 10_000_000;

const NUMBER: Typing = Typing::scalar(Some(Dimension::DIMENSIONLESS));

impl Inference<'_> {
    /// The type of a block that must have a value; `Unknown` if every path returns instead.
    pub fn value_block(&mut self, block: &Block) -> Typing {
        let mut scope = self.scope.clone();
        self.statements(&block.statements, &mut scope);
        if let Some(tail) = &block.tail {
            return self.within(&scope).tail(tail);
        }
        if !block.diverges() {
            let reason = "this block can end without a value; end it with an expression";
            self.report(block.span, reason);
        }
        Typing::Unknown
    }

    /// Checks a block that is only run for its effects, with `scope` as its own copy of the variables.
    fn effect_block(&mut self, block: &Block, mut scope: Scope) {
        self.statements(&block.statements, &mut scope);
        if let Some(tail) = &block.tail {
            self.within(&scope).infer(tail);
            self.report(tail.span, "this value is not used");
        }
    }

    /// Types `if`; a value requires both branches to agree.
    pub fn conditional(&mut self, expr: &Expr, branches: &Branches) -> Typing {
        self.condition("if", &branches.condition);
        let expected = self.value_block(&branches.then);
        let Some(otherwise) = &branches.otherwise else {
            return self.invalid(expr, "an `if` with a value needs an `else`".to_owned());
        };
        let found = self.value_block(otherwise);
        expected.unify(found).unwrap_or_else(|| {
            let tail = otherwise.tail.as_ref();
            let span = tail.map_or(otherwise.span, |tail| tail.span);
            self.conflict("if branches", expected, found, span);
            Typing::Unknown
        })
    }

    /// The value of a block, in which an `if` may still return.
    fn tail(&mut self, expr: &Expr) -> Typing {
        match &expr.kind {
            ExprKind::If(branches) => self.conditional(expr, branches),
            _ => self.infer(expr),
        }
    }

    fn statements(&mut self, statements: &[Stmt], scope: &mut Scope) {
        for statement in statements {
            match &statement.kind {
                StmtKind::Let {
                    name,
                    mutable,
                    ty,
                    value,
                } => {
                    let symbol = self.binding(name, ty.as_ref(), value, scope);
                    if *mutable {
                        scope.mutable.insert(name.name.clone());
                    } else {
                        scope.mutable.remove(&name.name);
                    }
                    scope.symbols.insert(name.name.clone(), symbol);
                }
                StmtKind::Assign { name, value } => self.assignment(name, value, scope),
                StmtKind::If(branches) => {
                    self.within(scope).condition("if", &branches.condition);
                    for block in branches.blocks() {
                        self.effect_block(block, scope.clone());
                    }
                }
                StmtKind::For {
                    counter,
                    start,
                    end,
                    body,
                } => {
                    self.range(statement.span, start, end, scope);
                    let mut inner = scope.clone();
                    let ty = ValueType::Scalar(Dimension::DIMENSIONLESS);
                    let symbol = Symbol::variable(Some(ty), counter.span);
                    inner.symbols.insert(counter.name.clone(), symbol);
                    inner.mutable.remove(&counter.name);
                    self.effect_block(body, inner);
                }
                StmtKind::Return(value) => {
                    let found = self.within(scope).infer(value);
                    match self.returns {
                        None => self.report(
                            statement.span,
                            "`return` is only possible as a statement of a function, not within an expression",
                        ),
                        Some(expected) if expected.unify(found).is_none() => {
                            self.conflict("return", expected, found, value.span);
                        }
                        Some(_) => {}
                    }
                }
            }
        }
    }

    fn binding(
        &mut self,
        name: &Ident,
        annotation: Option<&TypeExpr>,
        value: &Expr,
        scope: &Scope,
    ) -> Symbol {
        let found = self.within(scope).infer(value);
        let ty = match annotation {
            None => found.settled(),
            Some(annotation) => {
                let ty = ValueType::resolve(self.context.source, annotation, self.diagnostics);
                let expected = Typing::from(ty);
                if expected.unify(found).is_none() {
                    let operation = format!("let {}", name.name);
                    self.conflict(&operation, expected, found, value.span);
                }
                ty
            }
        };
        Symbol::variable(ty, name.span)
    }

    fn assignment(&mut self, name: &Ident, value: &Expr, scope: &Scope) {
        let found = self.within(scope).infer(value);
        let Some(symbol) = scope.symbols.get(&name.name) else {
            let error = unresolved(&name.name, "variable");
            self.diagnostics.push(Diagnostic::new(error, name.span));
            return;
        };
        if !scope.mutable.contains(&name.name) {
            let reason = "only variables declared with `let mut` can be assigned to";
            self.report(name.span, reason);
        }
        let expected = Typing::from(symbol.ty);
        if expected.unify(found).is_none() {
            let operation = format!("{} =", name.name);
            self.conflict(&operation, expected, found, value.span);
        }
    }

    fn range(&mut self, span: Span, start: &Expr, end: &Expr, scope: &Scope) {
        for bound in [start, end] {
            let found = self.within(scope).infer(bound);
            if NUMBER.unify(found).is_none() {
                self.conflict("for range", NUMBER, found, bound.span);
            }
        }
        let literal = |expr: &Expr| match expr.kind {
            ExprKind::Literal { value, unit: None } => Some(value),
            _ => None,
        };
        for bound in [start, end] {
            if literal(bound).is_some_and(|value| value.fract() != 0.0) {
                self.report(bound.span, "the bounds of a range must be integers");
            }
        }
        if let (Some(start), Some(end)) = (literal(start), literal(end)) {
            if end - start > MAX_STEPS as f64 {
                let reason = format!("a loop can have at most {MAX_STEPS} iterations");
                self.report(span, &reason);
            }
        }
    }

    /// The same inference with other variables visible.
    fn within<'s>(&'s mut self, scope: &'s Scope) -> Inference<'s> {
        Inference {
            context: self.context,
            scope,
            geometry: self.geometry,
            report_undeclared: self.report_undeclared,
            returns: self.returns,
            diagnostics: self.diagnostics,
        }
    }

    fn report(&mut self, span: Span, reason: &str) {
        let error = ArcheError::InvalidExpression {
            expression: span.slice(self.context.source).to_owned(),
            reason: reason.to_owned(),
        };
        self.diagnostics.push(Diagnostic::new(error, span));
    }
}
