//! End-to-end static verification of `.arc` source: parse, then check.
//! Input: `&str` source; output: `VerificationReport` (`Status`, `Vec<Diagnostic>`, `Vec<OracleObligation>`).

use crate::checker::{check, CheckOutcome};
use crate::diagnostic::Diagnostic;
use crate::parser::{parse, ParseOutcome};
use crate::regime::OracleObligation;
use serde::{Deserialize, Serialize};

/// The overall verdict on a source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    /// Names resolve, dimensions agree, and every system is statically inside its field's regime.
    Verified,
    /// No errors, but some regime constraints await an oracle.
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
    pub obligations: Vec<OracleObligation>,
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
    } else if !outcome.obligations.is_empty() {
        Status::Conditional
    } else {
        Status::Verified
    };
    VerificationReport {
        status,
        diagnostics: outcome.diagnostics,
        obligations: outcome.obligations,
    }
}
