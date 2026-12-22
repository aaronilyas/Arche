//! Syntax nodes of the executable part of the language: imports, type annotations, functions, blocks, and statements.
//! Inputs: constructed by `parser::parse`; outputs: `ImportDecl`, `TypeExpr`, `FnDecl`, `Block`, `Stmt`, and node walks.

use crate::ast::{Expr, ExprKind, Ident, UnitExpr};
use crate::span::Span;
use serde::{Deserialize, Serialize};

/// `import a::b;` — makes all declarations of the module `a/b.arc` visible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportDecl {
    /// Non-empty.
    pub path: Vec<Ident>,
    pub span: Span,
}

impl ImportDecl {
    /// The module's name as written: `a::b`.
    pub fn module(&self) -> String {
        let names: Vec<_> = self.path.iter().map(|ident| ident.name.as_str()).collect();
        names.join("::")
    }
}

/// `m/s`, `vec3<m/s>`, `vec<4, m>`, `mat3<1>`, `mat<2, 3, m>` or `bool`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeExpr {
    pub kind: TypeKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TypeKind {
    Scalar(UnitExpr),
    Vector {
        length: usize,
        unit: UnitExpr,
    },
    Matrix {
        rows: usize,
        cols: usize,
        unit: UnitExpr,
    },
    Bool,
}

/// `fn name(param: type, ...) -> type { ... }` — a pure function.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FnDecl {
    pub name: Ident,
    pub params: Vec<FnParam>,
    pub returns: TypeExpr,
    pub body: Block,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FnParam {
    pub name: Ident,
    pub ty: TypeExpr,
}

/// `{ statement* tail? }`; the block's value is that of `tail`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub statements: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

/// The parts of an `if`, which is a statement or an expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Branches {
    pub condition: Expr,
    pub then: Block,
    pub otherwise: Option<Block>,
}

impl Branches {
    /// Both blocks, or just the first without an `else`.
    pub fn blocks(&self) -> impl Iterator<Item = &Block> {
        std::iter::once(&self.then).chain(&self.otherwise)
    }

    fn walk<'a>(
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StmtKind {
    /// `let mut? name (: type)? = value;`
    Let {
        name: Ident,
        mutable: bool,
        ty: Option<TypeExpr>,
        value: Expr,
    },
    /// `name = value;`
    Assign { name: Ident, value: Expr },
    /// `if condition { ... } else { ... }` without a value.
    If(Box<Branches>),
    /// `for counter in start..end { ... }`
    For {
        counter: Ident,
        start: Expr,
        end: Expr,
        body: Block,
    },
    /// `return value;`
    Return(Expr),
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
                StmtKind::Assign { value, .. } | StmtKind::Return(value) => {
                    value.walk(visit, annotation);
                }
                StmtKind::If(branches) => branches.walk(visit, annotation),
                StmtKind::For {
                    start, end, body, ..
                } => {
                    start.walk(visit, annotation);
                    end.walk(visit, annotation);
                    body.walk(visit, annotation);
                }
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
            ExprKind::Neg(inner) | ExprKind::Not(inner) | ExprKind::Pow { base: inner, .. } => {
                inner.walk(visit, annotation);
            }
            ExprKind::Binary { lhs, rhs, .. }
            | ExprKind::Compare { lhs, rhs, .. }
            | ExprKind::Logic { lhs, rhs, .. }
            | ExprKind::Index {
                base: lhs,
                index: rhs,
            } => {
                lhs.walk(visit, annotation);
                rhs.walk(visit, annotation);
            }
            ExprKind::Call { args: items, .. } | ExprKind::Vector(items) => {
                for item in items {
                    item.walk(visit, annotation);
                }
            }
            ExprKind::If(branches) => branches.walk(visit, annotation),
        }
    }
}
