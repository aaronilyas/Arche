//! Pure-Rust Arche kernel: `.arc` parsing, imports, types, rational SI dimensions, validity envelopes, diagrams, and runtime.
//! Inputs: `.arc` source `&str` via `verify_source` or `run_function`; outputs: `VerificationReport`, `RunOutcome`.

#![forbid(unsafe_code)]

mod algebra;
pub mod ast;
mod ast_chem;
mod ast_derive;
mod ast_lang;
pub mod ast_norm;
mod ast_spec;
mod ast_walk;
mod atomic_mass;
pub mod checker;
mod chem_balance;
mod chem_network;
mod chem_rate_lower;
mod chem_valence;
mod chem_wegscheider;
mod conservation;
pub mod constants;
mod contract_check;
pub mod contract_ir;
mod cursor;
mod declarations;
mod derive_check;
mod derive_emit;
mod derive_guards;
pub mod diagnostic;
pub mod diagram;
pub mod dim_exp;
pub mod dimension_tags;
mod elements;
mod equiv;
mod equiv_sign;
pub mod error;
mod eval;
mod fn_contracts;
mod functions;
pub mod geometry;
mod infer;
mod infer_block;
mod infer_builtins;
mod infer_call;
mod infer_closure;
mod infer_data;
mod infer_match;
mod infer_models;
mod infer_ops;
mod infer_solvers;
mod infer_stmt;
mod interp;
mod interp_assign;
mod interp_block;
mod interp_call;
mod interp_callable;
mod interp_cast;
mod interp_chem;
mod interp_cmp;
mod interp_complex;
mod interp_expr;
mod interp_loop;
mod interp_models;
mod interp_ops;
mod interp_sim;
mod lexer;
mod lowering;
pub mod metrics;
mod models;
mod models_chem;
mod num_integrate;
mod num_linalg;
mod num_ode;
mod num_root;
mod numeric;
mod params;
mod parse_clause;
mod parse_closure;
mod parse_condition;
mod parse_derive;
mod parse_diagram;
mod parse_expr;
mod parse_fn;
mod parse_match;
mod parse_molecule;
mod parse_network;
mod parse_spec;
mod parse_spec_laws;
mod parse_stmt;
mod parse_type;
mod parse_unit;
pub mod parser;
mod prop_sample;
mod prop_test;
pub mod quantity;
pub mod rational;
pub mod regime;
pub mod relation;
pub mod resolver;
pub mod runtime;
mod runtime_conv;
mod runtime_json;
pub mod runtime_value;
pub mod scope;
pub mod signature;
pub mod span;
pub mod spec_check;
mod spec_ensures;
mod spec_iface;
mod spec_iface_graph;
mod spec_laws;
mod spec_props;
mod spec_shadow;
mod spec_shadow_walk;
mod symbolic;
pub mod type_defs;
mod type_table;
pub mod types;
mod typing;
mod unit_table;
pub mod units;
pub mod verify;

pub use ast::{
    ConstraintKind, Counterexample, DeriveBody, DeriveStep, DeriveStepKind, DeriveStepReport,
    Justification, ReactionIR, ReactionNetworkIR, SpecDomainIR, SpecPropertyIR, SpeciesIR,
    StepStatus,
};
pub use contract_ir::{check_contract, extract_contract_ir, ClauseIR, ContractIR};
pub use checker::{check, CheckOutcome};
pub use constants::Constant;
pub use diagnostic::{Diagnostic, Origin};
pub use diagram::{ConservationObligation, DiagramWire};
pub use dim_exp::DimExp;
pub use error::{ArcheError, ERROR_SCHEMA_VERSION};
pub use metrics::{error_severity, CategoryMetric, ErrorMetrics};
pub use parser::{parse, ParseOutcome};
pub use quantity::{Quantity, UnitScale};
pub use rational::Rat;
pub use regime::{
    OracleObligation, ParamDefinition, SystemConstraint, SystemEquations, ValidityEnvelope,
};
pub use relation::{Instruction, Relation};
pub use runtime::{run_function, run_function_with_fuel, RunOutcome};
pub use runtime_value::{parse_inputs, RuntimeValue};
pub use span::{Position, Span};
pub use spec_check::verify_against_spec;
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
