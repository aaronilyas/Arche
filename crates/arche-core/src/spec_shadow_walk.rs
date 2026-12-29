//! Recursive statement/expression walker detecting local bindings that shadow protected spec constants.
//! Inputs: `&Block`/`&Expr`, function name, protected constant set; outputs: `E0017` `Diagnostic`s on exact binding spans.

use crate::ast::{
    AssignTarget, Block, Branches, DeriveBody, DeriveStepKind, Expr, ExprKind, ForSource, Ident,
    LetTarget, MatchArm, Pattern, StmtKind,
};
use crate::ast_norm::spec_err;
use crate::diagnostic::Diagnostic;
use std::collections::BTreeSet;

fn check_local_ident(
    id: &Ident,
    fn_name: &str,
    protected: &BTreeSet<String>,
    spec_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    if protected.contains(id.name.as_str()) {
        let msg = format!(
            "local binding `{}` in `{fn_name}` shadows built-in constant `{}` referenced by spec",
            id.name, id.name
        );
        diagnostics.push(spec_err(spec_label, &id.name, msg, id.span));
    }
}

fn check_branches(
    b: &Branches,
    fn_name: &str,
    protected: &BTreeSet<String>,
    spec_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    check_expr_shadowing(&b.condition, fn_name, protected, spec_label, diagnostics);
    for blk in b.blocks() {
        check_block_shadowing(blk, fn_name, protected, spec_label, diagnostics);
    }
}

fn check_arms(
    arms: &[MatchArm],
    fn_name: &str,
    protected: &BTreeSet<String>,
    spec_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for arm in arms {
        match &arm.pattern {
            Pattern::Ident(id) => check_local_ident(id, fn_name, protected, spec_label, diagnostics),
            Pattern::EnumVariant { bindings, .. } => {
                for id in bindings {
                    check_local_ident(id, fn_name, protected, spec_label, diagnostics);
                }
            }
            _ => {}
        }
        check_expr_shadowing(&arm.body, fn_name, protected, spec_label, diagnostics);
    }
}

pub(crate) fn check_block_shadowing(
    block: &Block,
    fn_name: &str,
    protected: &BTreeSet<String>,
    spec_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for stmt in &block.statements {
        match &stmt.kind {
            StmtKind::Let { target, value, .. } => {
                match target {
                    LetTarget::Ident(id) => check_local_ident(id, fn_name, protected, spec_label, diagnostics),
                    LetTarget::Tuple(ids) => for id in ids { check_local_ident(id, fn_name, protected, spec_label, diagnostics); },
                }
                check_expr_shadowing(value, fn_name, protected, spec_label, diagnostics);
            }
            StmtKind::For { counter, source, body } => {
                check_local_ident(counter, fn_name, protected, spec_label, diagnostics);
                match source {
                    ForSource::Range { start, end } => {
                        check_expr_shadowing(start, fn_name, protected, spec_label, diagnostics);
                        check_expr_shadowing(end, fn_name, protected, spec_label, diagnostics);
                    }
                    ForSource::Iterable(e) => check_expr_shadowing(e, fn_name, protected, spec_label, diagnostics),
                }
                check_block_shadowing(body, fn_name, protected, spec_label, diagnostics);
            }
            StmtKind::If(b) => check_branches(b, fn_name, protected, spec_label, diagnostics),
            StmtKind::While { condition, body } => {
                check_expr_shadowing(condition, fn_name, protected, spec_label, diagnostics);
                check_block_shadowing(body, fn_name, protected, spec_label, diagnostics);
            }
            StmtKind::Match { scrutinee, arms } => {
                check_expr_shadowing(scrutinee, fn_name, protected, spec_label, diagnostics);
                check_arms(arms, fn_name, protected, spec_label, diagnostics);
            }
            StmtKind::Assign { target, value, .. } => {
                if let AssignTarget::Index { index, .. } = target {
                    check_expr_shadowing(index, fn_name, protected, spec_label, diagnostics);
                }
                check_expr_shadowing(value, fn_name, protected, spec_label, diagnostics);
            }
            StmtKind::Return(v) | StmtKind::Expr(v) => check_expr_shadowing(v, fn_name, protected, spec_label, diagnostics),
            StmtKind::Break | StmtKind::Continue => {}
        }
    }
    if let Some(tail) = &block.tail {
        check_expr_shadowing(tail, fn_name, protected, spec_label, diagnostics);
    }
}

fn check_expr_shadowing(
    expr: &Expr,
    fn_name: &str,
    protected: &BTreeSet<String>,
    spec_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    match &expr.kind {
        ExprKind::Literal { .. } | ExprKind::Bool(_) | ExprKind::Symbol(_) => {}
        ExprKind::Neg(e) | ExprKind::Not(e) | ExprKind::TupleIndex { base: e, .. } => {
            check_expr_shadowing(e, fn_name, protected, spec_label, diagnostics);
        }
        ExprKind::Field(f) => check_expr_shadowing(&f.base, fn_name, protected, spec_label, diagnostics),
        ExprKind::Binary { lhs: a, rhs: b, .. }
        | ExprKind::Pow { base: a, exponent: b }
        | ExprKind::Compare { lhs: a, rhs: b, .. }
        | ExprKind::Logic { lhs: a, rhs: b, .. }
        | ExprKind::Index { base: a, index: b } => {
            check_expr_shadowing(a, fn_name, protected, spec_label, diagnostics);
            check_expr_shadowing(b, fn_name, protected, spec_label, diagnostics);
        }
        ExprKind::Call { args: xs, .. } | ExprKind::Vector(xs) | ExprKind::Tuple(xs) => {
            for x in xs { check_expr_shadowing(x, fn_name, protected, spec_label, diagnostics); }
        }
        ExprKind::EnumVariant(ev) => for x in &ev.args { check_expr_shadowing(x, fn_name, protected, spec_label, diagnostics); },
        ExprKind::CallExpr(ce) => {
            check_expr_shadowing(&ce.callee, fn_name, protected, spec_label, diagnostics);
            for a in &ce.args { check_expr_shadowing(a, fn_name, protected, spec_label, diagnostics); }
        }
        ExprKind::MethodCall(mc) => {
            check_expr_shadowing(&mc.receiver, fn_name, protected, spec_label, diagnostics);
            for a in &mc.args { check_expr_shadowing(a, fn_name, protected, spec_label, diagnostics); }
        }
        ExprKind::StructLit(sl) => for (_, v) in &sl.fields { check_expr_shadowing(v, fn_name, protected, spec_label, diagnostics); },
        ExprKind::Closure(cl) => {
            for p in &cl.params {
                if protected.contains(p.name.name.as_str()) {
                    let msg = format!(
                        "closure parameter `{}` in `{fn_name}` shadows built-in constant `{}` referenced by spec",
                        p.name.name, p.name.name
                    );
                    diagnostics.push(spec_err(spec_label, &p.name.name, msg, p.name.span));
                }
            }
            check_expr_shadowing(&cl.body, fn_name, protected, spec_label, diagnostics);
        }
        ExprKind::If(b) => check_branches(b, fn_name, protected, spec_label, diagnostics),
        ExprKind::Match(m) => {
            check_expr_shadowing(&m.scrutinee, fn_name, protected, spec_label, diagnostics);
            check_arms(&m.arms, fn_name, protected, spec_label, diagnostics);
        }
        ExprKind::Block(blk) => check_block_shadowing(blk, fn_name, protected, spec_label, diagnostics),
        ExprKind::Derive(db) => {
            check_derive_shadowing(db, fn_name, protected, spec_label, diagnostics);
        }
    }
}

pub(crate) fn check_derive_shadowing(
    db: &DeriveBody,
    fn_name: &str,
    protected: &BTreeSet<String>,
    spec_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for step in &db.steps {
        match &step.kind {
            DeriveStepKind::Bind { name, expr, .. } => {
                check_expr_shadowing(expr, fn_name, protected, spec_label, diagnostics);
                if protected.contains(&name.name) {
                    let msg = format!(
                        "derive step `{}` in `{fn_name}` shadows built-in constant `{}` referenced by spec",
                        name.name, name.name
                    );
                    diagnostics.push(spec_err(spec_label, &name.name, msg, name.span));
                }
            }
            DeriveStepKind::Chain { expr } => {
                check_expr_shadowing(expr, fn_name, protected, spec_label, diagnostics);
            }
            DeriveStepKind::Assert { lhs, rhs, .. } => {
                check_expr_shadowing(lhs, fn_name, protected, spec_label, diagnostics);
                check_expr_shadowing(rhs, fn_name, protected, spec_label, diagnostics);
            }
        }
    }
    check_expr_shadowing(&db.conclude, fn_name, protected, spec_label, diagnostics);
}
