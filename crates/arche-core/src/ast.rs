//! Flat, enum-driven syntax tree for `.arc` source; every node carries its `Span`.
//! Inputs: constructed by `parser::parse`; outputs: `Program` and its serializable node types.

pub use crate::ast_chem::{
    AtomDecl, BondDecl, FormulaSpec, MoleculeDecl, NetworkDecl, NetworkReqKind,
    NetworkRequirement, RateSpec, ReactionDecl, ReactionIR, ReactionNetworkIR, SpeciesDecl,
    SpeciesDef, SpeciesIR, StoichTerm,
};
pub use crate::ast_derive::{
    Counterexample, DeriveBody, DeriveStep, DeriveStepKind, DeriveStepReport, Justification,
    StepStatus,
};
pub use crate::ast_lang::{
    AssignTarget, Block, Branches, CallExprNode, ClosureExpr, ClosureParam, EnumDecl,
    EnumVariantDecl, EnumVariantExpr, FieldExpr, FnDecl, FnParam, ForSource, ImportDecl, LetTarget,
    MatchArm, MatchExpr, MethodCallExpr, Pattern, Stmt, StmtKind, StructDecl, StructField,
    StructLitExpr, TypeExpr, TypeKind,
};
pub use crate::ast_spec::{
    ConservationLaw, ImplementsDecl, QuantifiedVar, SpecDecl, SpecDomainIR, SpecFnDecl,
    SpecProperty, SpecPropertyIR, SpecSystemDecl,
};
use crate::span::Span;
use serde::{Deserialize, Serialize};

fn default_den() -> u8 {
    1
}

/// A parsed `.arc` file: top-level items in source order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Item {
    Import(ImportDecl),
    Function(FnDecl),
    Struct(StructDecl),
    Enum(EnumDecl),
    Trait(TraitDecl),
    Field(FieldDecl),
    System(SystemDecl),
    Diagram(DiagramDecl),
    Molecule(MoleculeDecl),
    Network(NetworkDecl),
    Spec(SpecDecl),
    Implements(ImplementsDecl),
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
    pub name: Ident,
    pub direction: PortDirection,
    pub required: bool,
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

/// Distinguishes hard physical regime laws (`regime:`), function preconditions (`requires:`),
/// modeling idealizations (`assume:`), detailed-balance obligations, and undecided stoichiometry rules.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstraintKind {
    #[default]
    Regime,
    Precondition,
    Assumption,
    Ensures,
    Invariant,
    DeriveStep,
    DetailedBalance,
    StoichiometryUnknown,
}

/// A single comparison; `span` covers exactly `lhs op rhs`.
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

/// A product of unit powers: `m^2/s` is `[(m, 2/1), (s, -1/1)]`; empty means dimensionless (`1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitExpr {
    pub factors: Vec<UnitFactor>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitFactor {
    pub symbol: Ident,
    pub exponent: i8,
    #[serde(default = "default_den")]
    pub den: u8,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExprKind {
    Literal {
        value: f64,
        #[serde(default)]
        raw_int: Option<i64>,
        unit: Option<UnitExpr>,
    },
    Symbol(String),
    Neg(Box<Expr>),
    Binary { op: BinaryOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Pow { base: Box<Expr>, exponent: Box<Expr> },
    Call { function: Ident, args: Vec<Expr> },
    CallExpr(Box<CallExprNode>),
    MethodCall(Box<MethodCallExpr>),
    Closure(Box<ClosureExpr>),
    Bool(bool),
    Not(Box<Expr>),
    Compare { op: CmpOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Logic { op: LogicOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Vector(Vec<Expr>),
    Tuple(Vec<Expr>),
    Index { base: Box<Expr>, index: Box<Expr> },
    TupleIndex { base: Box<Expr>, index: usize },
    Field(Box<FieldExpr>),
    StructLit(Box<StructLitExpr>),
    EnumVariant(Box<EnumVariantExpr>),
    If(Box<Branches>),
    Match(Box<MatchExpr>),
    Block(Box<Block>),
    Derive(Box<DeriveBody>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogicOp { And, Or }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryOp { Add, Sub, Mul, Div, Mod }

impl BinaryOp {
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+", Self::Sub => "-", Self::Mul => "*", Self::Div => "/", Self::Mod => "%",
        }
    }
}
