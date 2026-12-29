//! Traversal and divergence analysis over executable AST nodes (`Block`, `Branches`, `Expr`).
//! Inputs: `&Block`, `&Expr`, and visitor callbacks; outputs: `bool` divergence and visited expressions/types.

use crate::ast::{
    AssignTarget, Block, Branches, DeriveStepKind, Expr, ExprKind, ForSource, StmtKind, TypeExpr,
};

impl Branches {
    pub(crate) fn walk<'a>(
        &'a self,
        visit: &mut dyn FnMut(&'a Expr),
        annotation: &mut dyn FnMut(&'a TypeExpr),
    ) {
        self.condition.walk(visit, annotation);
        for block in self.blocks() {
            block.walk(visit, annotation);
        }
    }
}

impl Block {
    /// Whether every path through the block ends in a `return`.
    pub fn diverges(&self) -> bool {
        self.statements
            .iter()
            .any(|statement| match &statement.kind {
                StmtKind::Return(_) => true,
                StmtKind::If(branches) => {
                    branches.otherwise.is_some() && branches.blocks().all(Self::diverges)
                }
                StmtKind::Match { arms, .. } => {
                    !arms.is_empty()
                        && arms.iter().all(|arm| match &arm.body.kind {
                            ExprKind::Block(b) => b.diverges(),
                            _ => false,
                        })
                }
                _ => false,
            })
    }

    /// Calls `visit` on every expression in the block, and `annotation` on every type annotation.
    pub fn walk<'a>(
        &'a self,
        visit: &mut dyn FnMut(&'a Expr),
        annotation: &mut dyn FnMut(&'a TypeExpr),
    ) {
        for statement in &self.statements {
            match &statement.kind {
                StmtKind::Let { ty, value, .. } => {
                    ty.iter().for_each(&mut *annotation);
                    value.walk(visit, annotation);
                }
                StmtKind::Assign { target, value, .. } => {
                    if let AssignTarget::Index { index, .. } = target {
                        index.walk(visit, annotation);
                    }
                    value.walk(visit, annotation);
                }
                StmtKind::Return(value) | StmtKind::Expr(value) => value.walk(visit, annotation),
                StmtKind::If(branches) => branches.walk(visit, annotation),
                StmtKind::While { condition, body } => {
                    condition.walk(visit, annotation);
                    body.walk(visit, annotation);
                }
                StmtKind::For { source, body, .. } => {
                    match source {
                        ForSource::Range { start, end } => {
                            start.walk(visit, annotation);
                            end.walk(visit, annotation);
                        }
                        ForSource::Iterable(expr) => expr.walk(visit, annotation),
                    }
                    body.walk(visit, annotation);
                }
                StmtKind::Match { scrutinee, arms } => {
                    scrutinee.walk(visit, annotation);
                    for arm in arms {
                        arm.body.walk(visit, annotation);
                    }
                }
                StmtKind::Break | StmtKind::Continue => {}
            }
        }
        if let Some(tail) = &self.tail {
            tail.walk(visit, annotation);
        }
    }
}

impl Expr {
    /// Calls `visit` on this expression and everything nested in it, and `annotation` on every type annotation.
    pub fn walk<'a>(
        &'a self,
        visit: &mut dyn FnMut(&'a Expr),
        annotation: &mut dyn FnMut(&'a TypeExpr),
    ) {
        visit(self);
        match &self.kind {
            ExprKind::Literal { .. } | ExprKind::Bool(_) | ExprKind::Symbol(_) => {}
            ExprKind::Neg(inner)
            | ExprKind::Not(inner)
            | ExprKind::TupleIndex { base: inner, .. } => inner.walk(visit, annotation),
            ExprKind::Field(f) => f.base.walk(visit, annotation),
            ExprKind::Binary { lhs, rhs, .. }
            | ExprKind::Pow {
                base: lhs,
                exponent: rhs,
            }
            | ExprKind::Compare { lhs, rhs, .. }
            | ExprKind::Logic { lhs, rhs, .. }
            | ExprKind::Index {
                base: lhs,
                index: rhs,
            } => {
                lhs.walk(visit, annotation);
                rhs.walk(visit, annotation);
            }
            ExprKind::Call { args: items, .. }
            | ExprKind::Vector(items)
            | ExprKind::Tuple(items) => {
                for item in items {
                    item.walk(visit, annotation);
                }
            }
            ExprKind::EnumVariant(ev) => {
                for item in &ev.args {
                    item.walk(visit, annotation);
                }
            }
            ExprKind::CallExpr(ce) => {
                ce.callee.walk(visit, annotation);
                for arg in &ce.args {
                    arg.walk(visit, annotation);
                }
            }
            ExprKind::Closure(cl) => {
                for p in &cl.params {
                    p.ty.iter().for_each(&mut *annotation);
                }
                cl.returns.iter().for_each(&mut *annotation);
                cl.body.walk(visit, annotation);
            }
            ExprKind::MethodCall(mc) => {
                mc.receiver.walk(visit, annotation);
                for arg in &mc.args {
                    arg.walk(visit, annotation);
                }
            }
            ExprKind::StructLit(sl) => {
                for (_, value) in &sl.fields {
                    value.walk(visit, annotation);
                }
            }
            ExprKind::If(branches) => branches.walk(visit, annotation),
            ExprKind::Match(m) => {
                m.scrutinee.walk(visit, annotation);
                for arm in &m.arms {
                    arm.body.walk(visit, annotation);
                }
            }
            ExprKind::Block(block) => block.walk(visit, annotation),
            ExprKind::Derive(body) => {
                for step in &body.steps {
                    match &step.kind {
                        DeriveStepKind::Bind { ty, expr, .. } => {
                            ty.iter().for_each(&mut *annotation);
                            expr.walk(visit, annotation);
                        }
                        DeriveStepKind::Chain { expr } => expr.walk(visit, annotation),
                        DeriveStepKind::Assert { lhs, rhs, .. } => {
                            lhs.walk(visit, annotation);
                            rhs.walk(visit, annotation);
                        }
                    }
                }
                body.conclude.walk(visit, annotation);
            }
        }
    }
}
