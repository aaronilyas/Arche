//! Located diagnostics: an `ArcheError` paired with the source `Span` it applies to.
//! Inputs: `ArcheError`, `Span`; outputs: `Diagnostic` (serializable, displayable as `line:col: code: message`).

use crate::error::ArcheError;
use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::fmt;

/// A structured error at a source location. The error code is `error.code()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub error: ArcheError,
    pub span: Span,
    /// Secondary location, e.g. the regime clause a parameter violates or a first definition.
    pub related: Option<Span>,
}

impl Diagnostic {
    /// Creates a diagnostic with no secondary location.
    pub const fn new(error: ArcheError, span: Span) -> Self {
        Self {
            error,
            span,
            related: None,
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
        write!(f, "{}: {}: {}", self.span, self.error.code(), self.error)
    }
}
