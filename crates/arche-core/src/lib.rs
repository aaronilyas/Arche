//! Pure-Rust Arche kernel: `.arc` parsing, imports, shape and SI dimension checking, validity envelopes, diagrams, and a runtime.
//! Inputs: `.arc` source `&str` via `verify_source` or `run_function`; outputs: `VerificationReport`, `RunOutcome`.

#![forbid(unsafe_code)]

mod algebra;
pub mod ast;
mod ast_chem;
mod ast_lang;
pub mod checker;
mod chem_balance;
mod chem_network;
mod chem_rate_lower;
mod chem_valence;
mod chem_wegscheider;
mod conservation;
mod cursor;
mod declarations;
pub mod diagnostic;
pub mod diagram;
pub mod dimension_tags;
mod elements;
pub mod error;
mod eval;
mod functions;
pub mod geometry;
mod infer;
mod infer_block;
mod infer_call;
mod interp;
mod interp_block;
mod interp_call;
mod lexer;
mod lowering;
pub mod metrics;
mod numeric;
mod params;
mod parse_clause;
mod parse_condition;
mod parse_diagram;
mod parse_expr;
mod parse_fn;
mod parse_molecule;
mod parse_network;
mod parse_type;
mod parse_unit;
pub mod parser;
pub mod quantity;
pub mod rational;
pub mod regime;
pub mod relation;
pub mod resolver;
pub mod runtime;
pub mod runtime_value;
pub mod scope;
pub mod signature;
pub mod span;
mod symbolic;
pub mod types;
pub mod units;
pub mod verify;

pub use ast::{ConstraintKind, ReactionIR, ReactionNetworkIR, SpeciesIR};
pub use checker::{check, CheckOutcome};
pub use diagnostic::{Diagnostic, Origin};
pub use diagram::{ConservationObligation, DiagramWire};
pub use error::{ArcheError, ERROR_SCHEMA_VERSION};
pub use metrics::{error_severity, CategoryMetric, ErrorMetrics};
pub use parser::{parse, ParseOutcome};
pub use quantity::Quantity;
pub use regime::{
    OracleObligation, ParamDefinition, SystemConstraint, SystemEquations, ValidityEnvelope,
};
pub use relation::{Instruction, Relation};
pub use runtime::{run_function, RunOutcome};
pub use runtime_value::{parse_inputs, RuntimeValue};
pub use span::{Position, Span};
pub use types::ValueType;
pub use units::Dimension;
pub use verify::{
    verify_file, verify_source, verify_source_with_paths, Status, VerificationReport,
};

/// Crate version string exposed across the Rust/Python boundary.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns the current `arche-core` version string.
pub fn version() -> &'static str {
    VERSION
}
