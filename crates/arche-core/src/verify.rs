//! End-to-end static verification of `.arc` source: parse, then check.
//! Input: `&str` source; output: `VerificationReport` (`Status`, `Vec<Diagnostic>`, `ErrorMetrics`, `Vec<OracleObligation>`, `Vec<ConservationObligation>`).

use crate::checker::{check, CheckOutcome};
use crate::diagnostic::Diagnostic;
use crate::diagram::ConservationObligation;
use crate::metrics::ErrorMetrics;
use crate::parser::{parse, ParseOutcome};
use crate::regime::{OracleObligation, SystemEquations};
use serde::{Deserialize, Serialize};

/// The overall verdict on a source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    /// Names resolve, dimensions agree, every system is statically inside its field's regime, and every
    /// diagram is well wired without conservation claims.
    Verified,
    /// No errors, but some regime constraints or conservation claims await an oracle.
    Conditional,
    /// At least one error.
    Rejected,
}

/// The result of verifying a source file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub status: Status,
    /// Errors in source order. Syntax errors suppress semantic ones, which would be spurious.
    pub diagnostics: Vec<Diagnostic>,
    /// Quantitative per-category severity summary of `diagnostics`.
    pub metrics: ErrorMetrics,
    /// Regime constraints that could not be decided statically.
    pub obligations: Vec<OracleObligation>,
    /// Balances claimed by diagram nodes, which are never decided statically.
    pub conservation: Vec<ConservationObligation>,
    /// Lowered equations and constraints of every system, for consistency checking and simulation.
    #[serde(default)]
    pub system_equations: Vec<SystemEquations>,
}

/// Parses and statically checks `source`.
pub fn verify_source(source: &str) -> VerificationReport {
    let ParseOutcome {
        program,
        diagnostics,
    } = parse(source);
    let outcome = if diagnostics.is_empty() {
        check(source, &program)
    } else {
        CheckOutcome {
            diagnostics,
            ..CheckOutcome::default()
        }
    };
    let status = if !outcome.diagnostics.is_empty() {
        Status::Rejected
    } else if !(outcome.obligations.is_empty() && outcome.conservation.is_empty()) {
        Status::Conditional
    } else {
        Status::Verified
    };
    let metrics = ErrorMetrics::from_diagnostics(&outcome.diagnostics);
    VerificationReport {
        status,
        diagnostics: outcome.diagnostics,
        metrics,
        obligations: outcome.obligations,
        conservation: outcome.conservation,
        system_equations: outcome.system_equations,
    }
}
