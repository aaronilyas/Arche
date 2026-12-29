//! AST nodes and verification-report IR for first-class `derive` blocks and counterexamples.
//! Inputs: constructed by `parse_derive`, `prop_test`, and `derive_check`; outputs: `DeriveBody`, `DeriveStepReport`, `Counterexample`.

use crate::ast::{CmpOp, Expr, Ident, TypeExpr};
use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Justification tag attached to a `derive` step via `by: <justification>;`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Justification {
    Definition,
    Algebra,
    Simplify,
    Substitution,
    Identity,
    Units,
    Calculus,
    Named(Ident),
}

impl Justification {
    /// Returns the canonical lowercase/source name of this justification.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Definition => "definition",
            Self::Algebra => "algebra",
            Self::Simplify => "simplify",
            Self::Substitution => "substitution",
            Self::Identity => "identity",
            Self::Units => "units",
            Self::Calculus => "calculus",
            Self::Named(id) => id.name.as_str(),
        }
    }

    /// Parses a justification identifier into a structured `Justification`.
    pub fn from_ident(ident: Ident) -> Self {
        match ident.name.as_str() {
            "definition" => Self::Definition,
            "algebra" => Self::Algebra,
            "simplify" => Self::Simplify,
            "substitution" => Self::Substitution,
            "identity" => Self::Identity,
            "units" => Self::Units,
            "calculus" | "ode" | "pde" | "differentiation" => Self::Calculus,
            _ => Self::Named(ident),
        }
    }
}

/// One step inside a `derive { ... }` body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DeriveStepKind {
    /// `step name [: Type] = expr by: justification;`
    Bind {
        name: Ident,
        ty: Option<TypeExpr>,
        expr: Expr,
    },
    /// `step = expr by: justification;` (chained equality with the preceding step's RHS).
    Chain { expr: Expr },
    /// `step lhs <op> rhs by: justification;` (equality or inequality assertion).
    Assert { lhs: Expr, op: CmpOp, rhs: Expr },
}

/// A located derivation step with its justification and source span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeriveStep {
    pub kind: DeriveStepKind,
    pub justification: Justification,
    pub span: Span,
}

/// The body of a top-level `derive` declaration or an embedded `derive { ... }` expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeriveBody {
    pub steps: Vec<DeriveStep>,
    pub conclude: Expr,
    pub conclude_span: Span,
    pub span: Span,
}

/// Verification status of one `derive` step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepStatus {
    Proved,
    Refuted,
    Undecided,
}

/// Concrete shrunk counterexample falsifying an `ensures:`, `property:`, or `derive` step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Counterexample {
    pub inputs: BTreeMap<String, f64>,
    pub clause: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    pub reason: String,
    pub span: Span,
}

/// Structured per-step verdict emitted in `VerificationReport.derive_steps`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeriveStepReport {
    pub derive_name: String,
    pub step_index: usize,
    pub label: String,
    pub text: String,
    pub justification: String,
    /// Verification tier that produced this status (`"tier0"`, `"tier1_algebra"`, `"tier1_prop"`, `"tier2_sympy"`, `"tier2_z3"`).
    pub tier: String,
    pub status: StepStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<Counterexample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub obligation_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<usize>,
    pub span: Span,
}
