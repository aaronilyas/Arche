//! Syntax nodes of the executable language: imports, types, structs, enums, functions, patterns, blocks, statements.
//! Inputs: constructed by parser modules; outputs: `ImportDecl`, `TypeExpr`, `StructDecl`, `EnumDecl`, `FnDecl`, `Block`, `Stmt`.

use crate::ast::{BinaryOp, Constraint, DeriveBody, Expr, Ident, UnitExpr};
use crate::span::Span;
use serde::{Deserialize, Serialize};

/// `import a::b;` — makes all declarations of the module `a/b.arc` visible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportDecl {
    pub path: Vec<Ident>,
    pub span: Span,
}

impl ImportDecl {
    pub fn module(&self) -> String {
        let names: Vec<_> = self.path.iter().map(|ident| ident.name.as_str()).collect();
        names.join("::")
    }
}

/// Type annotations: units, `vec3<m/s>`, `mat<2, 3, m>`, `bool`, `int`, `rat`, `complex<U>`, `(T1, T2)`, `List<T>`, or named struct/enum.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TypeExpr {
    pub kind: TypeKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TypeKind {
    /// Unit expression, or a single bare identifier that may resolve to a declared `struct`/`enum`.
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
    Int,
    Rat,
    Complex(UnitExpr),
    Tuple(Vec<TypeExpr>),
    List(Box<TypeExpr>),
    Fn {
        params: Vec<TypeExpr>,
        returns: Box<TypeExpr>,
    },
}

/// `struct Name { field: type, ... }`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructDecl {
    pub name: Ident,
    pub fields: Vec<StructField>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructField {
    pub name: Ident,
    pub ty: TypeExpr,
    pub span: Span,
}

/// `enum Name { Variant, Variant(T1, T2), ... }`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumDecl {
    pub name: Ident,
    pub variants: Vec<EnumVariantDecl>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnumVariantDecl {
    pub name: Ident,
    pub fields: Vec<TypeExpr>,
    pub span: Span,
}

/// `fn name(param: type, ...) -> type [in Field] [requires: ...;] [assume: ...;] { ... }`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FnDecl {
    pub name: Ident,
    pub params: Vec<FnParam>,
    pub returns: TypeExpr,
    #[serde(default)]
    pub field: Option<Ident>,
    #[serde(default)]
    pub contracts: Vec<Constraint>,
    pub body: Block,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derive: Option<Box<DeriveBody>>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FnParam {
    pub name: Ident,
    pub ty: TypeExpr,
}

/// One parameter of a closure literal `|x: m, y| ...`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClosureParam {
    pub name: Ident,
    pub ty: Option<TypeExpr>,
}

/// Closure literal `|params...| [-> RetType] body`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClosureExpr {
    pub params: Vec<ClosureParam>,
    pub returns: Option<TypeExpr>,
    pub body: Expr,
}

/// Indirect call `callee(args...)` on a closure, function-typed expression, or indexed/field callable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallExprNode {
    pub callee: Expr,
    pub args: Vec<Expr>,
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
    pub fn blocks(&self) -> impl Iterator<Item = &Block> {
        std::iter::once(&self.then).chain(&self.otherwise)
    }
}

/// Binding target of a `let` statement: a single name or a tuple destructuring `(a, b, ...)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LetTarget {
    Ident(Ident),
    Tuple(Vec<Ident>),
}

/// L-value of an assignment statement: `x`, `xs[i]`, or `s.field`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum AssignTarget {
    Var(Ident),
    Index { name: Ident, index: Box<Expr> },
    Field { name: Ident, field: Ident },
}

impl AssignTarget {
    pub fn var_ident(&self) -> &Ident {
        match self {
            Self::Var(id) | Self::Index { name: id, .. } | Self::Field { name: id, .. } => id,
        }
    }
}

/// Source iterated by a `for` loop: integer/scalar range `start..end` or a list/vector collection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ForSource {
    Range { start: Box<Expr>, end: Box<Expr> },
    Iterable(Box<Expr>),
}

/// Match arm pattern on enums, ints, bools, or wildcard/catch-all binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pattern {
    Wildcard,
    Int(i64),
    Bool(bool),
    Ident(Ident),
    EnumVariant {
        enum_name: Ident,
        variant: Ident,
        bindings: Vec<Ident>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchArm {
    pub pattern: Pattern,
    pub body: Expr,
    pub span: Span,
}

/// Boxed payload for `receiver.method(args)` to keep `ExprKind` stack-compact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MethodCallExpr {
    pub receiver: Expr,
    pub method: Ident,
    pub args: Vec<Expr>,
}

/// Boxed payload for `Name { field: expr, ... }` to keep `ExprKind` stack-compact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructLitExpr {
    pub name: Ident,
    pub fields: Vec<(Ident, Expr)>,
}

/// Boxed payload for `Enum::Variant(args...)` to keep `ExprKind` stack-compact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnumVariantExpr {
    pub enum_name: Ident,
    pub variant: Ident,
    pub args: Vec<Expr>,
}

/// Boxed payload for `match scrutinee { arms... }` to keep `ExprKind` stack-compact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatchExpr {
    pub scrutinee: Expr,
    pub arms: Vec<MatchArm>,
}

/// Boxed payload for `base.field` to keep `ExprKind` stack-compact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldExpr {
    pub base: Expr,
    pub field: Ident,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StmtKind {
    Let {
        target: LetTarget,
        mutable: bool,
        ty: Option<TypeExpr>,
        value: Expr,
    },
    Assign {
        target: AssignTarget,
        op: Option<BinaryOp>,
        value: Expr,
    },
    If(Box<Branches>),
    While {
        condition: Expr,
        body: Block,
    },
    For {
        counter: Ident,
        source: ForSource,
        body: Block,
    },
    Match {
        scrutinee: Expr,
        arms: Vec<MatchArm>,
    },
    /// Effectful call statement such as `xs.push(v);` or `push(xs, v);`.
    Expr(Expr),
    Break,
    Continue,
    Return(Expr),
}
