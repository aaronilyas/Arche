//! Source locations: `Position` (byte offset plus 1-based line/column) and half-open `Span`.
//! Inputs: `&str` source and byte offsets; outputs: `Position`, `Span`, `&str` source slices.

use serde::{Deserialize, Serialize};
use std::fmt;

/// A point in the source: byte offset, 1-based line, 1-based column counted in Unicode scalar values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Position {
    pub offset: usize,
    pub line: usize,
    pub column: usize,
}

/// A half-open source range `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Span {
    pub start: Position,
    pub end: Position,
}

impl Position {
    /// The first position of any source.
    pub const START: Self = Self {
        offset: 0,
        line: 1,
        column: 1,
    };

    /// Returns the position reached after consuming `text` from `self`.
    #[inline(always)]
    pub fn advance(mut self, text: &str) -> Self {
        if text.is_ascii() {
            self.offset += text.len();
            for &b in text.as_bytes() {
                if b == b'\n' {
                    self.line += 1;
                    self.column = 1;
                } else {
                    self.column += 1;
                }
            }
            return self;
        }
        for ch in text.chars() {
            self.offset += ch.len_utf8();
            if ch == '\n' {
                self.line += 1;
                self.column = 1;
            } else {
                self.column += 1;
            }
        }
        self
    }
}

impl Span {
    /// Returns the span from the start of `self` to the end of `other`.
    #[inline(always)]
    pub const fn to(self, other: Self) -> Self {
        Self {
            start: self.start,
            end: other.end,
        }
    }

    /// Returns the text covered by this span, or `""` if it does not lie within `source`.
    #[inline(always)]
    pub fn slice(self, source: &str) -> &str {
        source
            .get(self.start.offset..self.end.offset)
            .unwrap_or_default()
    }
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.start.line, self.start.column)
    }
}
