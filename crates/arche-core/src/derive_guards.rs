//! Domain-guard extraction, embedded `derive` scope walking, and tail-return checks for `derive` verification.
//! Inputs: `&Expr`, `&Block`, `&Scope`, `&TypeTable`; outputs: `Vec<DomainGuard>`, `bool`, and scoped embedded `DeriveBody` visits.

use crate::ast::{
    AssignTarget, BinaryOp, Block, CmpOp, DeriveBody, DeriveStepKind, Expr, ExprKind, FnDecl,
    ForSource, Ident, Justification, LetTarget, StmtKind,
};
use crate::ast_norm::norm_expr;
use std::collections::BTreeMap;
use crate::infer::static_rational_exp;
use crate::scope::{Scope, Symbol};
use crate::signature::Context;
use crate::span::Span;
use crate::type_table::TypeTable;
use crate::types::ValueType;

/// A synthetic domain guard (`lhs <op> rhs`) required for an expression to be well-defined.
pub(crate) struct DomainGuard {
    pub lhs: Expr,
    pub op: CmpOp,
    pub rhs: Expr,
    pub text: String,
}

fn lit_expr(value: f64, span: Span) -> Expr {
    Expr { kind: ExprKind::Literal { value, raw_int: None, unit: None }, span }
}

/// Extracts all domain guards (`denom != 0`, `radicand >= 0`, `log_arg > 0`, `tan`, `asin`/`acos`, `pow`) from `expr`.
pub(crate) fn extract_domain_guards(source: &str, expr: &Expr) -> Vec<DomainGuard> {
    let mut out = Vec::new();
    collect_guards(source, expr, &mut out);
    out
}

fn collect_guards(source: &str, expr: &Expr, out: &mut Vec<DomainGuard>) {
    match &expr.kind {
        ExprKind::Literal { .. } | ExprKind::Bool(_) | ExprKind::Symbol(_) | ExprKind::Derive(_) => {}
        ExprKind::Neg(e) | ExprKind::Not(e) | ExprKind::TupleIndex { base: e, .. } => collect_guards(source, e, out),
        ExprKind::Field(f) => collect_guards(source, &f.base, out),
        ExprKind::Binary { op, lhs, rhs } => {
            collect_guards(source, lhs, out);
            collect_guards(source, rhs, out);
            if matches!(op, BinaryOp::Div | BinaryOp::Mod) {
                let txt = format!("{} != 0", rhs.span.slice(source).trim());
                out.push(DomainGuard { lhs: (**rhs).clone(), op: CmpOp::Ne, rhs: lit_expr(0.0, rhs.span), text: txt });
            }
        }
        ExprKind::Pow { base, exponent } => {
            collect_guards(source, base, out);
            collect_guards(source, exponent, out);
            push_pow_guard(source, base, exponent, out);
        }
        ExprKind::Call { function, args } => {
            for a in args { collect_guards(source, a, out); }
            match (function.name.as_str(), args.as_slice()) {
                ("sqrt", [a]) => {
                    let txt = format!("{} >= 0", a.span.slice(source).trim());
                    out.push(DomainGuard { lhs: a.clone(), op: CmpOp::Ge, rhs: lit_expr(0.0, a.span), text: txt });
                }
                ("ln" | "log10" | "log2", [a]) => {
                    let txt = format!("{} > 0", a.span.slice(source).trim());
                    out.push(DomainGuard { lhs: a.clone(), op: CmpOp::Gt, rhs: lit_expr(0.0, a.span), text: txt });
                }
                ("tan", [a]) => {
                    let cos_a = Expr {
                        kind: ExprKind::Call { function: Ident { name: "cos".to_owned(), span: a.span }, args: vec![a.clone()] },
                        span: a.span,
                    };
                    let txt = format!("cos({}) != 0", a.span.slice(source).trim());
                    out.push(DomainGuard { lhs: cos_a, op: CmpOp::Ne, rhs: lit_expr(0.0, a.span), text: txt });
                }
                ("asin" | "acos", [a]) => {
                    let s = a.span.slice(source).trim();
                    out.push(DomainGuard { lhs: a.clone(), op: CmpOp::Ge, rhs: lit_expr(-1.0, a.span), text: format!("{s} >= -1") });
                    out.push(DomainGuard { lhs: a.clone(), op: CmpOp::Le, rhs: lit_expr(1.0, a.span), text: format!("{s} <= 1") });
                }
                ("pow", [b, e]) => push_pow_guard(source, b, e, out),
                _ => {}
            }
        }
        ExprKind::Compare { lhs, rhs, .. } | ExprKind::Logic { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
            collect_guards(source, lhs, out);
            collect_guards(source, rhs, out);
        }
        ExprKind::Vector(xs) | ExprKind::Tuple(xs) => for x in xs { collect_guards(source, x, out); },
        ExprKind::EnumVariant(ev) => for x in &ev.args { collect_guards(source, x, out); },
        ExprKind::CallExpr(ce) => { collect_guards(source, &ce.callee, out); for a in &ce.args { collect_guards(source, a, out); } }
        ExprKind::MethodCall(mc) => { collect_guards(source, &mc.receiver, out); for a in &mc.args { collect_guards(source, a, out); } }
        ExprKind::StructLit(sl) => for (_, v) in &sl.fields { collect_guards(source, v, out); },
        ExprKind::If(b) => { collect_guards(source, &b.condition, out); for blk in b.blocks() { if let Some(t) = &blk.tail { collect_guards(source, t, out); } } }
        ExprKind::Match(m) => { collect_guards(source, &m.scrutinee, out); for a in &m.arms { collect_guards(source, &a.body, out); } }
        ExprKind::Block(blk) => if let Some(t) = &blk.tail { collect_guards(source, t, out); },
        ExprKind::Closure(_) => {}
    }
}

fn push_pow_guard(source: &str, base: &Expr, exponent: &Expr, out: &mut Vec<DomainGuard>) {
    let btxt = base.span.slice(source).trim();
    if let Some(r) = static_rational_exp(exponent) {
        if r.den() == 1 && r.num() > 0 { return; }
        let (op, sym) = if r.den() == 1 { (CmpOp::Ne, "!=") } else if r.num() > 0 { (CmpOp::Ge, ">=") } else { (CmpOp::Gt, ">") };
        out.push(DomainGuard { lhs: base.clone(), op, rhs: lit_expr(0.0, base.span), text: format!("{btxt} {sym} 0") });
    } else {
        out.push(DomainGuard { lhs: base.clone(), op: CmpOp::Gt, rhs: lit_expr(0.0, base.span), text: format!("{btxt} > 0") });
    }
}

/// Returns true iff `block` returns a `derive { ... }` expression on all exit paths (not a dead `let _ = derive { ... };`).
pub(crate) fn block_returns_derive(block: &Block) -> bool {
    block_derives_match(block, &|_| true)
}

/// Returns true iff `cand`'s returned `derive` block(s) each contain at least one non-trivial deductive step.
pub(crate) fn fn_derives_are_nontrivial(source: &str, cand: &FnDecl) -> bool {
    cand.derive.as_ref().map_or_else(
        || block_derives_match(&cand.body, &|db| derive_has_nontrivial_step(source, db)),
        |db| derive_has_nontrivial_step(source, db),
    )
}

fn block_derives_match(block: &Block, pred: &impl Fn(&DeriveBody) -> bool) -> bool {
    !has_non_matching_return(block, pred) && block.tail.as_deref().is_some_and(|e| expr_derives_match(e, pred))
}

fn expr_derives_match(expr: &Expr, pred: &impl Fn(&DeriveBody) -> bool) -> bool {
    match &expr.kind {
        ExprKind::Derive(db) => pred(db),
        ExprKind::Block(b) => block_derives_match(b, pred),
        ExprKind::If(br) => block_derives_match(&br.then, pred) && br.otherwise.as_ref().is_some_and(|b| block_derives_match(b, pred)),
        ExprKind::Match(m) => !m.arms.is_empty() && m.arms.iter().all(|a| expr_derives_match(&a.body, pred)),
        _ => false,
    }
}

fn has_non_matching_return(block: &Block, pred: &impl Fn(&DeriveBody) -> bool) -> bool {
    block.statements.iter().any(|stmt| match &stmt.kind {
        StmtKind::Return(v) => !expr_derives_match(v, pred),
        StmtKind::If(br) => br.blocks().any(|b| has_non_matching_return(b, pred)),
        StmtKind::While { body, .. } | StmtKind::For { body, .. } => has_non_matching_return(body, pred),
        StmtKind::Match { arms, .. } => arms.iter().any(|a| matches!(&a.body.kind, ExprKind::Block(b) if has_non_matching_return(b, pred))),
        _ => false,
    })
}

fn derive_has_nontrivial_step(source: &str, body: &DeriveBody) -> bool {
    let (mut prev_norm, mut prev_bound) = (None::<String>, None::<String>);
    let mut bound_norms: BTreeMap<String, String> = BTreeMap::new();
    for step in &body.steps {
        let is_def = matches!(step.justification, Justification::Definition);
        match &step.kind {
            DeriveStepKind::Bind { name, expr, .. } => {
                let n = norm_expr(source, expr);
                let is_noop = matches!(&expr.kind, ExprKind::Symbol(s) if s == &name.name)
                    || bound_norms.get(&name.name).is_some_and(|prev| prev == &n);
                if !is_def && !is_noop { return true; }
                bound_norms.insert(name.name.clone(), n.clone());
                prev_norm = Some(n);
                prev_bound = Some(name.name.clone());
            }
            DeriveStepKind::Chain { expr } => {
                let n = norm_expr(source, expr);
                let same_prev = prev_norm.as_deref() == Some(n.as_str());
                let same_sym = matches!(&expr.kind, ExprKind::Symbol(s) if prev_bound.as_deref() == Some(s.as_str()));
                if !is_def && !same_prev && !same_sym { return true; }
                prev_norm = Some(n);
                prev_bound = None;
            }
            DeriveStepKind::Assert { lhs, op, rhs } => {
                let trivial_eq = *op == CmpOp::Eq && norm_expr(source, lhs) == norm_expr(source, rhs);
                if !is_def && !trivial_eq { return true; }
                if *op == CmpOp::Eq { prev_norm = Some(norm_expr(source, rhs)); prev_bound = None; }
            }
        }
    }
    false
}

/// Walks `block` in lexical order, propagating enclosing `let` bindings into every embedded `ExprKind::Derive`.
pub(crate) fn walk_block_derives<'a>(
    context: Context<'a>,
    block: &'a Block,
    scope: &Scope,
    bindings: &[(String, Expr)],
    expr_types: &TypeTable,
    visit: &mut impl FnMut(&'a DeriveBody, &Scope, &[(String, Expr)]),
) {
    let mut scope = scope.clone();
    let mut bindings = bindings.to_vec();
    for stmt in &block.statements {
        match &stmt.kind {
            StmtKind::Let { target, mutable, ty, value } => {
                walk_expr_derives(context, value, &scope, &bindings, expr_types, visit);
                match target {
                    LetTarget::Ident(id) => {
                        let resolved = ty.as_ref()
                            .and_then(|t| ValueType::resolve(context.source, t, context.types, &mut Vec::new()))
                            .or_else(|| expr_types.get(id.span).cloned())
                            .or_else(|| expr_types.get(value.span).cloned());
                        scope.symbols.insert(id.name.clone(), Symbol::variable(resolved, id.span));
                        bindings.retain(|(k, _)| k != &id.name);
                        if !*mutable { bindings.push((id.name.clone(), value.clone())); }
                    }
                    LetTarget::Tuple(ids) => for id in ids {
                        let resolved = expr_types.get(id.span).cloned();
                        scope.symbols.insert(id.name.clone(), Symbol::variable(resolved, id.span));
                        bindings.retain(|(k, _)| k != &id.name);
                    },
                }
            }
            StmtKind::Assign { target, value, .. } => {
                if let AssignTarget::Index { index, .. } = target {
                    walk_expr_derives(context, index, &scope, &bindings, expr_types, visit);
                }
                walk_expr_derives(context, value, &scope, &bindings, expr_types, visit);
                let assigned = &target.var_ident().name;
                bindings.retain(|(k, _)| k != assigned);
            }
            StmtKind::If(b) => {
                walk_expr_derives(context, &b.condition, &scope, &bindings, expr_types, visit);
                for blk in b.blocks() { walk_block_derives(context, blk, &scope, &bindings, expr_types, visit); }
            }
            StmtKind::While { condition, body } => {
                walk_expr_derives(context, condition, &scope, &bindings, expr_types, visit);
                walk_block_derives(context, body, &scope, &bindings, expr_types, visit);
            }
            StmtKind::For { counter, source, body } => {
                match source {
                    ForSource::Range { start, end } => {
                        walk_expr_derives(context, start, &scope, &bindings, expr_types, visit);
                        walk_expr_derives(context, end, &scope, &bindings, expr_types, visit);
                    }
                    ForSource::Iterable(e) => walk_expr_derives(context, e, &scope, &bindings, expr_types, visit),
                }
                let mut inner = scope.clone();
                inner.symbols.insert(counter.name.clone(), Symbol::variable(expr_types.get(counter.span).cloned(), counter.span));
                let mut inner_b = bindings.clone();
                inner_b.retain(|(k, _)| k != &counter.name);
                walk_block_derives(context, body, &inner, &inner_b, expr_types, visit);
            }
            StmtKind::Match { scrutinee, arms } => {
                walk_expr_derives(context, scrutinee, &scope, &bindings, expr_types, visit);
                for arm in arms { walk_expr_derives(context, &arm.body, &scope, &bindings, expr_types, visit); }
            }
            StmtKind::Return(v) | StmtKind::Expr(v) => walk_expr_derives(context, v, &scope, &bindings, expr_types, visit),
            StmtKind::Break | StmtKind::Continue => {}
        }
    }
    if let Some(tail) = &block.tail {
        walk_expr_derives(context, tail, &scope, &bindings, expr_types, visit);
    }
}

/// Walks `expr` in lexical order, invoking `visit` on every embedded `ExprKind::Derive`.
pub(crate) fn walk_expr_derives<'a>(
    context: Context<'a>,
    expr: &'a Expr,
    scope: &Scope,
    bindings: &[(String, Expr)],
    expr_types: &TypeTable,
    visit: &mut impl FnMut(&'a DeriveBody, &Scope, &[(String, Expr)]),
) {
    match &expr.kind {
        ExprKind::Derive(db) => visit(db, scope, bindings),
        ExprKind::Block(blk) => walk_block_derives(context, blk, scope, bindings, expr_types, visit),
        ExprKind::If(b) => {
            walk_expr_derives(context, &b.condition, scope, bindings, expr_types, visit);
            for blk in b.blocks() { walk_block_derives(context, blk, scope, bindings, expr_types, visit); }
        }
        ExprKind::Match(m) => {
            walk_expr_derives(context, &m.scrutinee, scope, bindings, expr_types, visit);
            for arm in &m.arms { walk_expr_derives(context, &arm.body, scope, bindings, expr_types, visit); }
        }
        ExprKind::Neg(e) | ExprKind::Not(e) | ExprKind::TupleIndex { base: e, .. } => walk_expr_derives(context, e, scope, bindings, expr_types, visit),
        ExprKind::Field(f) => walk_expr_derives(context, &f.base, scope, bindings, expr_types, visit),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Pow { base: lhs, exponent: rhs }
        | ExprKind::Compare { lhs, rhs, .. } | ExprKind::Logic { lhs, rhs, .. } | ExprKind::Index { base: lhs, index: rhs } => {
            walk_expr_derives(context, lhs, scope, bindings, expr_types, visit);
            walk_expr_derives(context, rhs, scope, bindings, expr_types, visit);
        }
        ExprKind::Call { args: xs, .. } | ExprKind::Vector(xs) | ExprKind::Tuple(xs) => for x in xs { walk_expr_derives(context, x, scope, bindings, expr_types, visit); },
        ExprKind::EnumVariant(ev) => for x in &ev.args { walk_expr_derives(context, x, scope, bindings, expr_types, visit); },
        ExprKind::CallExpr(ce) => { walk_expr_derives(context, &ce.callee, scope, bindings, expr_types, visit); for a in &ce.args { walk_expr_derives(context, a, scope, bindings, expr_types, visit); } }
        ExprKind::MethodCall(mc) => { walk_expr_derives(context, &mc.receiver, scope, bindings, expr_types, visit); for a in &mc.args { walk_expr_derives(context, a, scope, bindings, expr_types, visit); } }
        ExprKind::StructLit(sl) => for (_, v) in &sl.fields { walk_expr_derives(context, v, scope, bindings, expr_types, visit); },
        ExprKind::Closure(cl) => walk_expr_derives(context, &cl.body, scope, bindings, expr_types, visit),
        ExprKind::Literal { .. } | ExprKind::Bool(_) | ExprKind::Symbol(_) => {}
    }
}
