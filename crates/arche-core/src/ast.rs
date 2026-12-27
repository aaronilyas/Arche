//! Flat, enum-driven syntax tree for `.arc` source; every node carries its `Span`.
//! Inputs: constructed by `parser::parse`; outputs: `Program` and its serializable node types.

pub use crate::ast_chem::{
    AtomDecl, BondDecl, FormulaSpec, MoleculeDecl, NetworkDecl, NetworkReqKind,
    NetworkRequirement, RateSpec, ReactionDecl, ReactionIR, ReactionNetworkIR, SpeciesDecl,
    SpeciesDef, SpeciesIR, StoichTerm,
};
pub use crate::ast_lang::{
    Block, Branches, FnDecl, FnParam, ImportDecl, Stmt, StmtKind, TypeExpr, TypeKind,
};
use crate::span::Span;
use serde::{Deserialize, Serialize};

/// A parsed `.arc` file: top-level items in source order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Item {
    Import(ImportDecl),
    Function(FnDecl),
    Trait(TraitDecl),
    Field(FieldDecl),
    System(SystemDecl),
    Diagram(DiagramDecl),
    Molecule(MoleculeDecl),
    Network(NetworkDecl),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

/// `trait Name { quantity: unit; ... }` — an atomic mechanism and the quantities it introduces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraitDecl {
    pub name: Ident,
    pub quantities: Vec<QuantityDecl>,
    pub span: Span,
}

/// `field Name : TraitA + TraitB { regime: ...; assume: ...; quantity: unit; ... }` — a bundle with a validity envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDecl {
    pub name: Ident,
    pub traits: Vec<Ident>,
    pub quantities: Vec<QuantityDecl>,
    /// Conjunction of all `regime:` and `assume:` clauses; `&&` and chained comparisons are already split.
    pub regimes: Vec<Constraint>,
    pub span: Span,
}

/// `system Name : Field { params: ...; eq: ...; }` — a concrete instance of a field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemDecl {
    pub name: Ident,
    pub field: Ident,
    pub params: Vec<Param>,
    pub equations: Vec<Equation>,
    pub span: Span,
}

/// `diagram Name { node ...; wire ...; ... }` — an open system: a hypergraph of typed ports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramDecl {
    pub name: Ident,
    pub nodes: Vec<NodeDecl>,
    pub wires: Vec<WireDecl>,
    pub span: Span,
}

/// `node Name : TraitA + TraitB (port, ...)` — a component, the traits it carries and its ports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeDecl {
    pub name: Ident,
    pub traits: Vec<Ident>,
    pub ports: Vec<PortDecl>,
    pub span: Span,
}

/// `in name: tag` or `optional out name: tag`; an unnamed port is named `in` or `out`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortDecl {
    /// For an unnamed port, the span is that of its direction keyword.
    pub name: Ident,
    pub direction: PortDirection,
    /// `false` if marked `optional`: the port may be left unconnected.
    pub required: bool,
    /// A unit, or a single symbol naming a dimension (`Voltage`); the parser does not tell them apart.
    pub tag: UnitExpr,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortDirection {
    Input,
    Output,
}

/// `wire a.x, b.y -> c.z, d.w` — one hyperedge joining all listed ports; both sides are non-empty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireDecl {
    pub sources: Vec<PortRef>,
    pub targets: Vec<PortRef>,
    pub span: Span,
}

/// `node.port`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortRef {
    pub node: Ident,
    pub port: Ident,
    pub span: Span,
}

/// `name: type` — declares a quantity's dimension and shape without a value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantityDecl {
    pub name: Ident,
    pub ty: TypeExpr,
    pub span: Span,
}

/// `name = value`, `name: type`, or `name: type = value`; at least one of `ty`/`value` is `Some`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Param {
    pub name: Ident,
    pub ty: Option<TypeExpr>,
    /// `None` marks the parameter as symbolic.
    pub value: Option<Expr>,
    pub span: Span,
}

/// `lhs = rhs`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Equation {
    pub lhs: Expr,
    pub rhs: Expr,
    pub span: Span,
}

/// Distinguishes hard physical regime laws (`regime:`), modeling idealizations (`assume:`),
/// Wegscheider detailed-balance obligations, and undecided stoichiometry/valence rules.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstraintKind {
    #[default]
    Regime,
    Assumption,
    DetailedBalance,
    StoichiometryUnknown,
}

/// A single comparison; `span` covers exactly `lhs op rhs`. A condition that is no comparison, such as
/// `f(x)` or `a || b`, is the constraint `condition == true`, whose sides both have the condition's span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Constraint {
    pub lhs: Expr,
    pub op: CmpOp,
    pub rhs: Expr,
    #[serde(default)]
    pub kind: ConstraintKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl CmpOp {
    /// The operator as written.
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Eq => "==",
            Self::Ne => "!=",
        }
    }
}

/// A product of unit powers: `m^2/s` is `[(m, 2), (s, -1)]`; empty means dimensionless (`1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitExpr {
    pub factors: Vec<UnitFactor>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitFactor {
    pub symbol: Ident,
    pub exponent: i8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExprKind {
    /// Finite number with an optional unit; `None` is a bare number.
    Literal {
        value: f64,
        unit: Option<UnitExpr>,
    },
    Symbol(String),
    Neg(Box<Expr>),
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Pow {
        base: Box<Expr>,
        exponent: i8,
    },
    Call {
        function: Ident,
        args: Vec<Expr>,
    },
    /// `true` or `false`
    Bool(bool),
    Not(Box<Expr>),
    /// `lhs op rhs` as a condition; `a < b < c` is `a < b && b < c`.
    Compare {
        op: CmpOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Logic {
        op: LogicOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// `[a, b, c]`; a vector of vectors is a matrix, given by its rows.
    Vector(Vec<Expr>),
    /// `base[index]`; `v.x` is `v[0]`. Indexing a matrix gives a row.
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    /// `if condition { ... } else { ... }` with a value.
    If(Box<Branches>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogicOp {
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}
