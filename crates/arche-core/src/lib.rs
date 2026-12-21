//! Pure-Rust Arche kernel: `.arc` parsing, SI dimensional checking, and static validity envelopes.
//! Inputs: `.arc` source `&str` via `verify_source`; outputs: `VerificationReport` of located diagnostics and oracle obligations.

#![forbid(unsafe_code)]

pub mod ast;
pub mod checker;
mod cursor;
mod declarations;
pub mod diagnostic;
pub mod error;
mod eval;
mod functions;
mod infer;
mod lexer;
mod params;
mod parse_clause;
mod parse_expr;
mod parse_unit;
pub mod parser;
pub mod quantity;
pub mod regime;
pub mod scope;
pub mod span;
pub mod units;
pub mod verify;

pub use checker::{check, CheckOutcome};
pub use diagnostic::Diagnostic;
pub use error::{ArcheError, ERROR_SCHEMA_VERSION};
pub use parser::{parse, ParseOutcome};
pub use quantity::Quantity;
pub use regime::{OracleObligation, ValidityEnvelope};
pub use span::{Position, Span};
pub use units::Dimension;
pub use verify::{verify_source, Status, VerificationReport};

/// Crate version string exposed across the Rust/Python boundary.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns the current `arche-core` version string.
pub fn version() -> &'static str {
    VERSION
}
