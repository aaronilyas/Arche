//! Whether an equation or function is about 1D or 3D space, which decides what `grad` returns.
//! Inputs: `&Expr`s or `&FnDecl`, `&Scope`, `&Functions`; output: `Geometry`.

use crate::ast::{
    AssignTarget, Block, Branches, Expr, ExprKind, FnDecl, ForSource, LetTarget, MatchArm,
    Pattern, Stmt, StmtKind, TypeExpr, TypeKind,
};
use crate::functions::{lookup, Function};
use crate::scope::Scope;
use crate::signature::Functions;
use crate::types::{Shape, ValueType};

/// The space in which the differential operators of one equation, constraint, parameter, or function act.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Geometry {
    #[default]
    Line,
    Space,
}

impl Geometry {
    fn of(space: bool) -> Self { if space { Self::Space } else { Self::Line } }

    pub fn of_exprs(exprs: &[&Expr], declared: Option<&ValueType>, scope: &Scope, functions: &Functions) -> Self {
        let mut detector = Detector { scope, functions, locals: Vec::new(), return_list_depth: 0 };
        let mut space = declared.is_some_and(is_tensor);
        let exp_list = declared.map_or(0, value_list_depth);
        for expr in exprs { space |= detector.expr(expr, exp_list); }
        Self::of(space)
    }

    pub fn of_function(decl: &FnDecl, functions: &Functions) -> Self {
        let scope = Scope::default();
        let mut detector = Detector {
            scope: &scope,
            functions,
            locals: Vec::with_capacity(decl.params.len()),
            return_list_depth: type_list_depth(&decl.returns),
        };
        let mut space = decl.params.iter().map(|p| &p.ty).chain([&decl.returns]).any(has_tensor_annotation);
        for param in &decl.params { detector.bind_type_expr(&param.name.name, &param.ty); }
        for c in &decl.contracts {
            space |= detector.expr(&c.lhs, 0) | detector.expr(&c.rhs, 0);
        }
        space |= detector.block(&decl.body, detector.return_list_depth);
        Self::of(space)
    }
}

struct Detector<'a> {
    scope: &'a Scope,
    functions: &'a Functions<'a>,
    /// Scoped local bindings `(name, list_depth, is_non_tensor)`; shadowed by reverse scan.
    locals: Vec<(&'a str, usize, bool)>,
    return_list_depth: usize,
}

impl<'a> Detector<'a> {
    fn lookup_list_depth(&self, name: &str) -> usize {
        if let Some(&(_, depth, _)) = self.locals.iter().rev().find(|&&(n, _, _)| n == name) {
            return depth;
        }
        self.scope.symbols.get(name).and_then(|s| s.ty.as_ref()).map_or(0, value_list_depth)
    }

    fn lookup_non_tensor(&self, name: &str) -> bool {
        if let Some(&(_, _, non_t)) = self.locals.iter().rev().find(|&&(n, _, _)| n == name) {
            return non_t;
        }
        self.scope.symbols.get(name).and_then(|s| s.ty.as_ref()).is_some_and(is_non_tensor_value)
    }

    fn push_binding(&mut self, name: &'a str, depth: usize, non_tensor: bool) {
        self.locals.push((name, depth, non_tensor || depth > 0));
    }

    fn bind_type_expr(&mut self, name: &'a str, ty: &TypeExpr) {
        self.push_binding(name, type_list_depth(ty), is_non_tensor_type_expr(ty));
    }

    fn with_scope(&mut self, f: impl FnOnce(&mut Self) -> bool) -> bool {
        let saved = self.locals.len();
        let space = f(self);
        self.locals.truncate(saved);
        space
    }

    fn block(&mut self, block: &'a Block, expected_list_depth: usize) -> bool {
        self.with_scope(|this| {
            let mut space = block.statements.iter().fold(false, |s, st| s | this.stmt(st));
            if let Some(tail) = &block.tail { space |= this.expr(tail, expected_list_depth); }
            space
        })
    }

    fn stmt(&mut self, stmt: &'a Stmt) -> bool {
        match &stmt.kind {
            StmtKind::Let { target, ty, value, .. } => {
                let mut space = ty.as_ref().is_some_and(has_tensor_annotation);
                let exp_depth = ty.as_ref().map_or(0, type_list_depth);
                space |= self.expr(value, exp_depth);
                let inferred_depth = exp_depth.max(self.expr_list_depth(value));
                match target {
                    LetTarget::Ident(id) => match ty {
                        Some(t) => self.bind_type_expr(&id.name, t),
                        None => self.push_binding(&id.name, inferred_depth, self.expr_is_non_tensor(value)),
                    },
                    LetTarget::Tuple(ids) => {
                        let ts = match ty.as_ref().map(|t| &t.kind) {
                            Some(TypeKind::Tuple(ts)) => Some(ts.as_slice()),
                            _ => None,
                        };
                        for (i, id) in ids.iter().enumerate() {
                            match ts.and_then(|ts| ts.get(i)) {
                                Some(t) => self.bind_type_expr(&id.name, t),
                                None => self.push_binding(&id.name, 0, false),
                            }
                        }
                    }
                }
                space
            }
            StmtKind::Assign { target, value, .. } => {
                let mut space = match target {
                    AssignTarget::Index { index, .. } => self.expr(index, 0),
                    _ => false,
                };
                let exp_depth = match target {
                    AssignTarget::Var(id) => self.lookup_list_depth(&id.name),
                    AssignTarget::Index { name, .. } => self.lookup_list_depth(&name.name).saturating_sub(1),
                    AssignTarget::Field { .. } => 0,
                };
                space |= self.expr(value, exp_depth);
                space
            }
            StmtKind::If(br) => self.branches(br, 0),
            StmtKind::While { condition, body } => self.expr(condition, 0) | self.block(body, 0),
            StmtKind::For { counter, source, body } => self.with_scope(|this| {
                let (space, item_depth) = match source {
                    ForSource::Range { start, end } => (this.expr(start, 0) | this.expr(end, 0), 0),
                    ForSource::Iterable(it) => (this.expr(it, 0), this.expr_list_depth(it).saturating_sub(1)),
                };
                this.push_binding(&counter.name, item_depth, item_depth > 0);
                space | this.block(body, 0)
            }),
            StmtKind::Match { scrutinee, arms } => self.match_arms(scrutinee, arms, 0),
            StmtKind::Expr(e) => self.expr(e, 0),
            StmtKind::Return(e) => self.expr(e, self.return_list_depth),
            StmtKind::Break | StmtKind::Continue => false,
        }
    }

    fn branches(&mut self, br: &'a Branches, expected_list_depth: usize) -> bool {
        let mut space = self.expr(&br.condition, 0) | self.block(&br.then, expected_list_depth);
        if let Some(other) = &br.otherwise { space |= self.block(other, expected_list_depth); }
        space
    }

    fn match_arms(&mut self, scrutinee: &'a Expr, arms: &'a [MatchArm], expected_list_depth: usize) -> bool {
        let mut space = self.expr(scrutinee, 0);
        let s_depth = self.expr_list_depth(scrutinee);
        for arm in arms {
            space |= self.with_scope(|this| {
                if let Pattern::Ident(id) = &arm.pattern {
                    this.push_binding(&id.name, s_depth, s_depth > 0);
                }
                this.expr(&arm.body, expected_list_depth)
            });
        }
        space
    }

    fn expr(&mut self, expr: &'a Expr, expected_list_depth: usize) -> bool {
        match &expr.kind {
            ExprKind::Literal { .. } | ExprKind::Bool(_) => false,
            ExprKind::Symbol(name) => self.scope.symbols.get(name).and_then(|s| s.ty.as_ref()).is_some_and(is_tensor),
            ExprKind::Neg(e) | ExprKind::Not(e) | ExprKind::TupleIndex { base: e, .. } => self.expr(e, 0),
            ExprKind::Field(f) => self.expr(&f.base, 0),
            ExprKind::Binary { lhs, rhs, .. }
            | ExprKind::Pow { base: lhs, exponent: rhs }
            | ExprKind::Compare { lhs, rhs, .. }
            | ExprKind::Logic { lhs, rhs, .. } => self.expr(lhs, 0) | self.expr(rhs, 0),
            ExprKind::Vector(items) => {
                if items.is_empty() { return false; }
                let is_list = expected_list_depth > 0
                    || items.iter().any(|i| self.expr_is_non_tensor(i) || self.expr_list_depth(i) > 0);
                let child = expected_list_depth.saturating_sub(1);
                items.iter().fold(!is_list, |s, item| s | self.expr(item, child))
            }
            ExprKind::Tuple(items) => items.iter().fold(false, |s, i| s | self.expr(i, 0)),
            ExprKind::Index { base, index } => {
                let is_list = self.expr_list_depth(base) > 0;
                self.expr(base, 0) | self.expr(index, 0) | !is_list
            }
            ExprKind::Call { function, args } => {
                let mut space = matches!(lookup(&function.name), Some(Function::Dot | Function::Cross | Function::Norm));
                if let Some(sig) = self.functions.get(function.name.as_str()) {
                    space |= sig.params.iter().chain([&sig.returns]).flatten().any(is_tensor);
                    for (arg, ty) in args.iter().zip(&sig.params) {
                        space |= self.expr(arg, ty.as_ref().map_or(0, value_list_depth));
                    }
                    return space;
                }
                let push_d = if function.name == "push" { args.first().map_or(0, |r| self.expr_list_depth(r).saturating_sub(1)) } else { 0 };
                args.iter().enumerate().fold(space, |s, (i, a)| s | self.expr(a, if i == 1 { push_d } else { 0 }))
            }
            ExprKind::CallExpr(ce) => {
                let space = self.expr(&ce.callee, 0);
                ce.args.iter().fold(space, |s, a| s | self.expr(a, 0))
            }
            ExprKind::Closure(cl) => self.with_scope(|this| {
                let mut space = cl.returns.as_ref().is_some_and(has_tensor_annotation);
                for p in &cl.params {
                    if let Some(ty) = &p.ty {
                        space |= has_tensor_annotation(ty);
                        this.bind_type_expr(&p.name.name, ty);
                    } else {
                        this.push_binding(&p.name.name, 0, false);
                    }
                }
                space | this.expr(&cl.body, cl.returns.as_ref().map_or(0, type_list_depth))
            }),
            ExprKind::MethodCall(mc) => {
                let space = self.expr(&mc.receiver, 0);
                let d = if mc.method.name == "push" { self.expr_list_depth(&mc.receiver).saturating_sub(1) } else { 0 };
                mc.args.iter().fold(space, |s, a| s | self.expr(a, d))
            }
            ExprKind::StructLit(sl) => sl.fields.iter().fold(false, |s, (_, v)| s | self.expr(v, 0)),
            ExprKind::EnumVariant(ev) => ev.args.iter().fold(false, |s, a| s | self.expr(a, 0)),
            ExprKind::If(br) => self.branches(br, expected_list_depth),
            ExprKind::Match(m) => self.match_arms(&m.scrutinee, &m.arms, expected_list_depth),
            ExprKind::Block(b) => self.block(b, expected_list_depth),
            ExprKind::Derive(db) => {
                let mut space = false;
                for step in &db.steps {
                    match &step.kind {
                        crate::ast::DeriveStepKind::Bind { expr, .. }
                        | crate::ast::DeriveStepKind::Chain { expr } => space |= self.expr(expr, 0),
                        crate::ast::DeriveStepKind::Assert { lhs, rhs, .. } => {
                            space |= self.expr(lhs, 0) | self.expr(rhs, 0);
                        }
                    }
                }
                space | self.expr(&db.conclude, expected_list_depth)
            }
        }
    }

    fn expr_list_depth(&self, expr: &Expr) -> usize {
        match &expr.kind {
            ExprKind::Symbol(name) => self.lookup_list_depth(name),
            ExprKind::Vector(items) => {
                if items.is_empty() { 1 }
                else if let Some(d) = items.iter().map(|i| self.expr_list_depth(i)).max().filter(|&d| d > 0) { d + 1 }
                else if items.iter().any(|i| self.expr_is_non_tensor(i)) { 1 }
                else { 0 }
            }
            ExprKind::Index { base, .. } => self.expr_list_depth(base).saturating_sub(1),
            ExprKind::Call { function, .. } => self.functions.get(function.name.as_str()).and_then(|f| f.returns.as_ref()).map_or(0, value_list_depth),
            ExprKind::If(br) => br.then.tail.as_deref().map_or(0, |t| self.expr_list_depth(t))
                .max(br.otherwise.as_ref().and_then(|b| b.tail.as_deref()).map_or(0, |t| self.expr_list_depth(t))),
            ExprKind::Match(m) => m.arms.iter().map(|a| self.expr_list_depth(&a.body)).max().unwrap_or(0),
            ExprKind::Block(b) => b.tail.as_deref().map_or(0, |t| self.expr_list_depth(t)),
            ExprKind::Derive(db) => self.expr_list_depth(&db.conclude),
            _ => 0,
        }
    }

    fn expr_is_non_tensor(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Bool(_) | ExprKind::Tuple(_) | ExprKind::StructLit(_) | ExprKind::EnumVariant(_) => true,
            ExprKind::Symbol(name) => self.lookup_non_tensor(name),
            ExprKind::Call { function, .. } => matches!(function.name.as_str(), "int" | "rat" | "complex" | "numer" | "denom" | "len")
                || self.functions.get(function.name.as_str()).and_then(|f| f.returns.as_ref()).is_some_and(is_non_tensor_value),
            ExprKind::Vector(items) => items.is_empty() || items.iter().any(|i| self.expr_is_non_tensor(i)),
            _ => false,
        }
    }
}

fn is_tensor(ty: &ValueType) -> bool { ty.shape() != Shape::Scalar }
fn value_list_depth(ty: &ValueType) -> usize { match ty { ValueType::List(e) => 1 + value_list_depth(e), _ => 0 } }
fn type_list_depth(ty: &TypeExpr) -> usize { match &ty.kind { TypeKind::List(e) => 1 + type_list_depth(e), _ => 0 } }
fn is_non_tensor_value(ty: &ValueType) -> bool { !matches!(ty, ValueType::Scalar(_) | ValueType::Vector(..) | ValueType::Matrix(..)) }
fn is_non_tensor_type_expr(ty: &TypeExpr) -> bool { !matches!(ty.kind, TypeKind::Scalar(_) | TypeKind::Vector { .. } | TypeKind::Matrix { .. }) }
fn has_tensor_annotation(ty: &TypeExpr) -> bool {
    match &ty.kind {
        TypeKind::Vector { .. } | TypeKind::Matrix { .. } => true,
        TypeKind::List(elem) => has_tensor_annotation(elem),
        TypeKind::Tuple(items) => items.iter().any(has_tensor_annotation),
        TypeKind::Fn { params, returns } => {
            params.iter().any(has_tensor_annotation) || has_tensor_annotation(returns)
        }
        _ => false,
    }
}
