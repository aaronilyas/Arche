//! Syntax nodes and serializable IR for locked `spec` declarations, `implements`, and `property:`/`forall` domains.
//! Inputs: constructed by `parse_spec` and `spec_check`; outputs: `SpecDecl`, `ImplementsDecl`, `SpecPropertyIR`.

use crate::ast::{
    Constraint, DiagramDecl, Equation, Expr, FieldDecl, FnParam, Ident, NetworkDecl, Param,
    TypeExpr,
};
use crate::span::Span;
use crate::units::Dimension;
use serde::{Deserialize, Serialize};

/// `implements SpecName;` — declares that a candidate module implements the named specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImplementsDecl {
    pub spec: Ident,
    pub span: Span,
}

/// `spec Name { ... }` — an immutable problem specification declaring interfaces, laws, and properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecDecl {
    pub name: Ident,
    pub functions: Vec<SpecFnDecl>,
    pub fields: Vec<FieldDecl>,
    pub systems: Vec<SpecSystemDecl>,
    pub diagrams: Vec<DiagramDecl>,
    pub networks: Vec<NetworkDecl>,
    /// Spec-level `invariant:`, `regime:`, and `assume:` constraints.
    pub laws: Vec<Constraint>,
    /// Spec-level `conservation:` declarations.
    pub conservations: Vec<ConservationLaw>,
    /// Spec-level `property:` and `forall` test domains / universal assertions.
    pub properties: Vec<SpecProperty>,
    pub span: Span,
}

/// Required `fn` or `derive` signature inside a `spec` block (no body).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecFnDecl {
    pub name: Ident,
    pub params: Vec<FnParam>,
    pub returns: TypeExpr,
    pub field: Option<Ident>,
    pub contracts: Vec<Constraint>,
    #[serde(default)]
    pub is_derive: bool,
    pub span: Span,
}

/// Required `system` interface inside a `spec` block; `: Field` and body are optional.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecSystemDecl {
    pub name: Ident,
    pub field: Option<Ident>,
    pub params: Vec<Param>,
    pub equations: Vec<Equation>,
    pub span: Span,
}

/// `conservation: mass;` or `conservation: ddt(E) == 0 J/s;`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConservationLaw {
    Quantity(Ident),
    Constraint(Box<Constraint>),
}

impl ConservationLaw {
    pub fn span(&self) -> Span {
        match self {
            Self::Quantity(ident) => ident.span,
            Self::Constraint(constraint) => constraint.span,
        }
    }
}

/// One bound variable in `forall x in lower .. upper`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantifiedVar {
    pub name: Ident,
    pub lower: Expr,
    pub upper: Expr,
    pub span: Span,
}

/// `forall x in lo .. hi;` or `property: forall x in lo .. hi => expr;` or `property: expr;`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecProperty {
    pub bindings: Vec<QuantifiedVar>,
    pub assertion: Option<Expr>,
    pub span: Span,
}

/// Resolved SI interval domain of a quantified variable preserved in `VerificationReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecDomainIR {
    pub name: String,
    pub lower_si: f64,
    pub upper_si: f64,
    pub dimension: Dimension,
    pub lower_text: String,
    pub upper_text: String,
    pub span: Span,
}

/// Typechecked `property:` / `forall` test domain preserved in `VerificationReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpecPropertyIR {
    pub spec: String,
    pub domains: Vec<SpecDomainIR>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assertion: Option<String>,
    pub span: Span,
}
