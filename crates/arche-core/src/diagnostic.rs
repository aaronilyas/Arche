//! Located diagnostics: an `ArcheError` paired with its source `Span` and quantitative `severity`.
//! Inputs: `ArcheError`, `Span`; outputs: `Diagnostic` (serializable, displayable as `line:col: code: message`).

use crate::error::ArcheError;
use crate::metrics::error_severity;
use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Where in an imported module an error is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Origin {
    /// The module's name, e.g. `core::traits`.
    pub module: String,
    /// The location in the module's own file.
    pub span: Span,
}

/// A structured error at a source location. The error code is `error.code()`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub error: ArcheError,
    /// Always in the main file: for an error in an imported module, the `import` that led to it.
    pub span: Span,
    /// Secondary location, e.g. the regime clause a parameter violates or a first definition.
    pub related: Option<Span>,
    /// Quantitative severity magnitude derived from `error` (finite and strictly positive).
    pub severity: f64,
    /// The actual location of an error in an imported module.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Origin>,
}

impl Diagnostic {
    /// Creates a diagnostic with no secondary location and computed quantitative severity.
    pub fn new(error: ArcheError, span: Span) -> Self {
        let severity = error_severity(&error);
        Self {
            error,
            span,
            related: None,
            severity,
            origin: None,
        }
    }

    /// Creates a syntax diagnostic, mirroring the byte range into `ArcheError::SyntaxError`.
    pub fn syntax(message: impl Into<String>, span: Span) -> Self {
        let error = ArcheError::SyntaxError {
            message: message.into(),
            span: Some((span.start.offset, span.end.offset)),
        };
        Self::new(error, span)
    }

    /// Attaches a secondary location.
    pub const fn with_related(mut self, related: Span) -> Self {
        self.related = Some(related);
        self
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}: {}", self.span, self.error.code(), self.error)?;
        match &self.origin {
            Some(origin) => write!(f, " (at {} in module `{}`)", origin.span, origin.module),
            None => Ok(()),
        }
    }
}
