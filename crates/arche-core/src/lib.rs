//! Pure-Rust Arche kernel: `.arc` parsing, SI dimensional checking, static validity envelopes, and diagram validation.
//! Inputs: `.arc` source `&str` via `verify_source`; outputs: `VerificationReport` of located diagnostics, oracle and conservation obligations.

#![forbid(unsafe_code)]

pub mod ast;
pub mod checker;
mod conservation;
mod cursor;
mod declarations;
pub mod diagnostic;
pub mod diagram;
pub mod dimension_tags;
pub mod error;
mod eval;
mod functions;
mod infer;
mod lexer;
mod lowering;
pub mod metrics;
mod params;
mod parse_clause;
mod parse_diagram;
mod parse_expr;
mod parse_unit;
pub mod parser;
pub mod quantity;
pub mod regime;
pub mod relation;
pub mod scope;
pub mod span;
pub mod units;
pub mod verify;

pub use ast::ConstraintKind;
pub use checker::{check, CheckOutcome};
pub use diagnostic::Diagnostic;
pub use diagram::ConservationObligation;
pub use error::{ArcheError, ERROR_SCHEMA_VERSION};
pub use metrics::{error_severity, CategoryMetric, ErrorMetrics};
pub use parser::{parse, ParseOutcome};
pub use quantity::Quantity;
pub use regime::{
    OracleObligation, ParamDefinition, SystemConstraint, SystemEquations, ValidityEnvelope,
};
pub use relation::{Instruction, Relation};
pub use span::{Position, Span};
pub use units::Dimension;
pub use verify::{verify_source, Status, VerificationReport};

/// Crate version string exposed across the Rust/Python boundary.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns the current `arche-core` version string.
pub fn version() -> &'static str {
    VERSION
}
