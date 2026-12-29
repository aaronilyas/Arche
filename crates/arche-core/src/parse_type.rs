//! Parsing of type annotations (`int`, `rat`, `bool`, `complex<U>`, `List<T>`, tuples, tensors, units) and `struct`/`enum` items.
//! Input: tokens from a `Parser`; outputs: `Parsed<TypeExpr>`, `Parsed<StructDecl>`, `Parsed<EnumDecl>`.

use crate::ast::{
    EnumDecl, EnumVariantDecl, StructDecl, StructField, TypeExpr, TypeKind, UnitExpr,
};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

/// Largest vector length and matrix side.
const MAX_LENGTH: usize = 64;

/// Most components of a vector or matrix, which bounds the work done per operation.
pub(crate) const MAX_COMPONENTS: usize = 256;

impl Parser<'_> {
    /// Parses a type annotation: primitive, `complex<U>`, `List<T>`, tuple `(T1, T2)`, tensor, unit, or struct/enum name.
    pub fn type_expr(&mut self) -> Parsed<TypeExpr> {
        let token = self.peek();
        let name = self.text(token);
        if token.kind == TokenKind::LParen && self.paren_has_comma() {
            return self.tuple_type();
        }
        if self.at_word("fn") && self.next_is(TokenKind::LParen) {
            return self.fn_type();
        }
        if token.kind == TokenKind::Ident && self.next_is(TokenKind::Lt) {
            if let Some(length) = name.strip_prefix("vec") {
                return self.tensor_type(length, false);
            }
            if let Some(length) = name.strip_prefix("mat") {
                return self.tensor_type(length, true);
            }
            if name == "complex" {
                return self.complex_type();
            }
            if name == "List" || name == "list" {
                return self.list_type();
            }
        }
        if self.at_word("bool") {
            self.bump();
            return Ok(TypeExpr { kind: TypeKind::Bool, span: token.span });
        }
        if self.at_word("int") {
            self.bump();
            return Ok(TypeExpr { kind: TypeKind::Int, span: token.span });
        }
        if self.at_word("rat") {
            self.bump();
            return Ok(TypeExpr { kind: TypeKind::Rat, span: token.span });
        }
        if self.at_word("complex") && !self.next_is_unit_op() {
            self.bump();
            let unit = UnitExpr { factors: Vec::new(), span: token.span };
            return Ok(TypeExpr { kind: TypeKind::Complex(unit), span: token.span });
        }
        let unit = self.unit()?;
        Ok(TypeExpr {
            span: unit.span,
            kind: TypeKind::Scalar(unit),
        })
    }

    fn next_is_unit_op(&self) -> bool {
        matches!(
            self.peek_at(1).kind,
            TokenKind::Star | TokenKind::Slash | TokenKind::Caret
        )
    }

    /// Whether a `(...)` at the cursor contains a top-level `,` (distinguishing tuple types from unit groups `(m/s)`).
    fn paren_has_comma(&self) -> bool {
        let mut depth = 0usize;
        for ahead in 0.. {
            match self.peek_at(ahead).kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return false;
                    }
                }
                TokenKind::Comma if depth == 1 => return true,
                TokenKind::Eof => return false,
                _ => {}
            }
        }
        false
    }

    fn fn_type(&mut self) -> Parsed<TypeExpr> {
        self.nested(|p| {
            let start = p.bump().span;
            p.bump(); // `(`
            let mut params = Vec::new();
            while !p.at(TokenKind::RParen) && !p.at(TokenKind::Eof) {
                params.push(p.type_expr()?);
                if !p.eat(TokenKind::Comma) {
                    break;
                }
            }
            p.expect(TokenKind::RParen, "`,` or `)` in `fn(...)` type")?;
            p.expect(TokenKind::Arrow, "`->` and return type in `fn(...)` type")?;
            let returns = Box::new(p.type_expr()?);
            let span = p.span_from(start);
            Ok(TypeExpr { kind: TypeKind::Fn { params, returns }, span })
        })
    }

    fn tuple_type(&mut self) -> Parsed<TypeExpr> {
        self.nested(|p| {
            let open = p.bump().span;
            let mut items = Vec::new();
            while !p.at(TokenKind::RParen) {
                items.push(p.type_expr()?);
                if !p.eat(TokenKind::Comma) {
                    break;
                }
            }
            p.expect(TokenKind::RParen, "`,` or `)` in tuple type")?;
            let span = p.span_from(open);
            Ok(TypeExpr {
                kind: TypeKind::Tuple(items),
                span,
            })
        })
    }

    fn complex_type(&mut self) -> Parsed<TypeExpr> {
        let start = self.bump().span;
        self.bump(); // `<`
        let unit = self.unit()?;
        self.expect_closing_angle()?;
        Ok(TypeExpr {
            kind: TypeKind::Complex(unit),
            span: self.span_from(start),
        })
    }

    fn list_type(&mut self) -> Parsed<TypeExpr> {
        self.nested(|p| {
            let start = p.bump().span;
            p.bump(); // `<`
            let elem = p.type_expr()?;
            p.expect_closing_angle()?;
            Ok(TypeExpr {
                kind: TypeKind::List(Box::new(elem)),
                span: p.span_from(start),
            })
        })
    }

    /// Parses `vecN<unit>`, `vec<N, unit>`, `matN<unit>` or `mat<R, C, unit>`.
    fn tensor_type(&mut self, suffix: &str, matrix: bool) -> Parsed<TypeExpr> {
        let name = self.bump().span;
        self.bump(); // `<`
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

    /// Parses `struct Name { field: type, ... }` (accepting `,` or `;` between fields).
    pub fn struct_decl(&mut self) -> Parsed<StructDecl> {
        let start = self.bump().span;
        let name = self.ident("a struct name")?;
        self.expect(TokenKind::LBrace, "`{` after struct name")?;
        let mut fields = Vec::new();
        while !self.at(TokenKind::RBrace) && !self.at(TokenKind::Eof) {
            let f_start = self.peek().span;
            let f_name = self.ident("a field name or `}`")?;
            self.expect(TokenKind::Colon, "`:` and a field type")?;
            let ty = self.type_expr()?;
            fields.push(StructField {
                name: f_name,
                ty,
                span: self.span_from(f_start),
            });
            if !self.eat(TokenKind::Comma) && !self.eat(TokenKind::Semi) {
                break;
            }
        }
        self.expect(TokenKind::RBrace, "`,` or `}` in struct definition")?;
        Ok(StructDecl {
            name,
            fields,
            span: self.span_from(start),
        })
    }

    /// Parses `enum Name { Variant, Variant(T1, T2), ... }` (accepting `,` or `;` between variants).
    pub fn enum_decl(&mut self) -> Parsed<EnumDecl> {
        let start = self.bump().span;
        let name = self.ident("an enum name")?;
        self.expect(TokenKind::LBrace, "`{` after enum name")?;
        let mut variants = Vec::new();
        while !self.at(TokenKind::RBrace) && !self.at(TokenKind::Eof) {
            let v_start = self.peek().span;
            let v_name = self.ident("a variant name or `}`")?;
            let mut fields = Vec::new();
            if self.eat(TokenKind::LParen) {
                while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                    fields.push(self.type_expr()?);
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(TokenKind::RParen, "`,` or `)` in enum variant")?;
            }
            variants.push(EnumVariantDecl {
                name: v_name,
                fields,
                span: self.span_from(v_start),
            });
            if !self.eat(TokenKind::Comma) && !self.eat(TokenKind::Semi) {
                break;
            }
        }
        self.expect(TokenKind::RBrace, "`,` or `}` in enum definition")?;
        Ok(EnumDecl {
            name,
            variants,
            span: self.span_from(start),
        })
    }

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
