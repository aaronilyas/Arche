//! Type annotation parsing: units, `vec3<m/s>`, `vec<4, m>`, `mat3<1>`, `mat<2, 3, m>`, and `bool`.
//! Input: tokens from a `Parser`; output: `Parsed<TypeExpr>`.

use crate::ast::{TypeExpr, TypeKind};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

/// Largest vector length and matrix side.
const MAX_LENGTH: usize = 64;

/// Most components of a vector or matrix, which bounds the work done per operation.
pub(crate) const MAX_COMPONENTS: usize = 256;

impl Parser<'_> {
    /// Parses a type annotation; anything but a vector, matrix, or `bool` is a scalar given by its unit.
    pub fn type_expr(&mut self) -> Parsed<TypeExpr> {
        let token = self.peek();
        let name = self.text(token);
        if token.kind == TokenKind::Ident && self.next_is(TokenKind::Lt) {
            if let Some(length) = name.strip_prefix("vec") {
                return self.tensor_type(length, false);
            }
            if let Some(length) = name.strip_prefix("mat") {
                return self.tensor_type(length, true);
            }
        }
        if self.at_word("bool") {
            self.bump();
            return Ok(TypeExpr {
                kind: TypeKind::Bool,
                span: token.span,
            });
        }
        let unit = self.unit()?;
        Ok(TypeExpr {
            span: unit.span,
            kind: TypeKind::Scalar(unit),
        })
    }

    /// Parses `vecN<unit>`, `vec<N, unit>`, `matN<unit>` or `mat<R, C, unit>`; `suffix` is the `N` in the name.
    fn tensor_type(&mut self, suffix: &str, matrix: bool) -> Parsed<TypeExpr> {
        let name = self.bump().span;
        self.bump(); // `<`, checked by `type_expr`
        let (rows, cols) = if suffix.is_empty() {
            let rows = self.length()?;
            let cols = if matrix { self.length()? } else { 1 };
            (rows, cols)
        } else {
            let Some(length) = self.checked_length(suffix) else {
                return self.fail(length_message(suffix), name);
            };
            (length, if matrix { length } else { 1 })
        };
        let unit = self.unit()?;
        self.expect_closing_angle()?;
        let span = self.span_from(name);
        if rows * cols > MAX_COMPONENTS {
            let message = format!("a matrix can have at most {MAX_COMPONENTS} components");
            return self.fail(message, span);
        }
        let kind = if matrix {
            TypeKind::Matrix { rows, cols, unit }
        } else {
            TypeKind::Vector { length: rows, unit }
        };
        Ok(TypeExpr { kind, span })
    }

    /// Parses `N,`.
    fn length(&mut self) -> Parsed<usize> {
        let token = self.expect(TokenKind::Number, "a length such as `3`")?;
        let text = self.text(token);
        let Some(length) = self.checked_length(text) else {
            return self.fail(length_message(text), token.span);
        };
        self.expect(TokenKind::Comma, "`,` after the length")?;
        Ok(length)
    }

    fn checked_length(&self, text: &str) -> Option<usize> {
        let length = text.parse().ok()?;
        (1..=MAX_LENGTH).contains(&length).then_some(length)
    }
}

fn length_message(text: &str) -> String {
    format!("`{text}` is not a length; it must be an integer from 1 to {MAX_LENGTH}")
}
