//! Pure-Rust core crate exporting SI dimensional algebra (`units`) and versioned diagnostics (`error`).
//! Inputs: `()`, `[i8; 7]`, `Dimension`, JSON `&str`; outputs: `&'static str`, `Dimension`, `Result<Dimension, ArcheError>`, `ArcheError`.

#![forbid(unsafe_code)]

pub mod error;
pub mod units;

pub use error::{ArcheError, ERROR_SCHEMA_VERSION};
pub use units::Dimension;

/// Crate version string exposed across the Rust/Python boundary.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Returns the current `arche-core` version string.
pub fn version() -> &'static str {
    VERSION
}
