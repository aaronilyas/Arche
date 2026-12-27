//! Chemistry syntax tree and public IR types for `molecule` and `network` declarations.
//! Inputs: constructed by `parse_chem` and `chem_network`; outputs: serializable AST nodes and `ReactionNetworkIR`.

use crate::ast::{Equation, Expr, Ident, Param};
use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// `molecule Name { formula: ...; charge: ...; atom ...; bond ...; }`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoleculeDecl {
    pub name: Ident,
    pub formula: Option<FormulaSpec>,
    pub charge: Option<(i32, Span)>,
    pub atoms: Vec<AtomDecl>,
    pub bonds: Vec<BondDecl>,
    pub span: Span,
}

/// Raw chemical formula text and source span, parsed against the IUPAC table during checking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormulaSpec {
    pub raw: String,
    pub span: Span,
}

/// `name: Element [charge = q, radical = r]`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtomDecl {
    pub name: Ident,
    pub element: Ident,
    pub charge: i32,
    pub radical: u8,
    pub span: Span,
}

/// `from-to` or `from-to:order`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BondDecl {
    pub from: Ident,
    pub to: Ident,
    pub order: u32,
    pub span: Span,
}

/// `network Name { species ...; params: ...; eq: ...; rxn ...; exchange ...; require: ...; }`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NetworkDecl {
    pub name: Ident,
    pub species: Vec<SpeciesDecl>,
    pub params: Vec<Param>,
    pub equations: Vec<Equation>,
    pub reactions: Vec<ReactionDecl>,
    pub requires: Vec<NetworkRequirement>,
    pub span: Span,
}

/// One species declared inside a `network` body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeciesDecl {
    pub name: Ident,
    pub def: SpeciesDef,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpeciesDef {
    Formula { formula: FormulaSpec, charge: i32 },
    MoleculeRef(Ident),
    Abstract,
}

/// `rxn name: reactants -> products [kf = ..., kr = ...];` or `exchange name: ...;`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReactionDecl {
    pub name: Ident,
    pub is_exchange: bool,
    pub reversible: bool,
    pub reactants: Vec<StoichTerm>,
    pub products: Vec<StoichTerm>,
    pub rates: Option<RateSpec>,
    pub span: Span,
}

/// `coeff_num(/coeff_den)? species`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoichTerm {
    pub coeff_num: u64,
    pub coeff_den: u64,
    pub species: Ident,
    pub span: Span,
}

/// `[kf = expr, kr = expr]`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RateSpec {
    pub kf: Option<(Expr, Span)>,
    pub kr: Option<(Expr, Span)>,
    pub span: Span,
}

/// One `require:` target inside a `network`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetworkRequirement {
    pub kind: NetworkReqKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NetworkReqKind {
    ElementBalance,
    ChargeBalance,
    DetailedBalance,
}

/// Resolved species entry exported in `VerificationReport::reaction_networks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeciesIR {
    pub name: String,
    pub formula: Option<BTreeMap<String, u32>>,
    pub charge: Option<i32>,
}

/// Resolved reaction entry exported in `VerificationReport::reaction_networks`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactionIR {
    pub name: String,
    pub is_exchange: bool,
    pub reversible: bool,
    pub span: Span,
}

/// Exact stoichiometry IR for one reaction network, exported to Python/FBA consumers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReactionNetworkIR {
    pub name: String,
    pub species: Vec<SpeciesIR>,
    pub reactions: Vec<ReactionIR>,
    /// `n_species x n_reactions` matrix of exact rational `(numerator, denominator)` entries.
    pub stoichiometry_matrix: Vec<Vec<(i64, i64)>>,
    /// Exact canonical integer cycle basis for `ker(S_int)`, or `None` if rational RREF overflowed.
    pub internal_cycle_basis: Option<Vec<Vec<i64>>>,
    pub span: Span,
}
