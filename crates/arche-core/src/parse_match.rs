//! Parsing of `match` expressions, patterns, struct literals, and enum variant constructors.
//! Input: tokens from a `Parser`; outputs: `Parsed<Expr>`, `Parsed<Vec<MatchArm>>`, `Parsed<Pattern>`.

use crate::ast::{
    EnumVariantExpr, Expr, ExprKind, FieldExpr, MatchArm, MatchExpr, MethodCallExpr, Pattern,
    StructLitExpr,
};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

impl Parser<'_> {
    pub(crate) fn dot_access(&mut self, mut base: Expr) -> Parsed<Expr> {
        let token = self.peek();
        if token.kind == TokenKind::Ident {
            self.bump();
            let member = self.to_ident(token);
            if self.eat(TokenKind::LParen) {
                let args = self.nested(Self::call_args)?;
                let span = self.span_from(base.span);
                return self.node(
                    ExprKind::MethodCall(Box::new(MethodCallExpr { receiver: base, method: member, args })),
                    span,
                );
            }
            let span = self.span_from(base.span);
            return self.node(ExprKind::Field(Box::new(FieldExpr { base, field: member })), span);
        }
        if token.kind == TokenKind::Number {
            let text = self.text(token);
            if text.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
                self.bump();
                for part in text.split('.') {
                    let Ok(index) = part.parse::<usize>() else {
                        return self.fail("invalid tuple index", token.span);
                    };
                    let span = self.span_from(base.span);
                    base = self.node(ExprKind::TupleIndex { base: Box::new(base), index }, span)?;
                }
                return Ok(base);
            }
        }
        self.unexpected("a field name, method call, or tuple index")
    }

    pub(crate) fn call_args(&mut self) -> Parsed<Vec<Expr>> {
        let prev = self.struct_lit_allowed;
        self.struct_lit_allowed = true;
        let mut args = Vec::new();
        if !self.at(TokenKind::RParen) {
            match self.disjunction() {
                Ok(a) => args.push(a),
                Err(e) => { self.struct_lit_allowed = prev; return Err(e); }
            }
            while self.eat(TokenKind::Comma) && !self.at(TokenKind::RParen) {
                match self.disjunction() {
                    Ok(a) => args.push(a),
                    Err(e) => { self.struct_lit_allowed = prev; return Err(e); }
                }
            }
        }
        self.struct_lit_allowed = prev;
        self.expect(TokenKind::RParen, "an operator, `,` or `)`")?;
        Ok(args)
    }

    /// Whether `Ident { ... }` looks like a struct literal (`Ident {}` or `Ident { field: ... }`).
    pub(crate) fn looks_like_struct_lit(&self) -> bool {
        if !self.next_is(TokenKind::LBrace) {
            return false;
        }
        let after = self.peek_at(2).kind;
        after == TokenKind::RBrace
            || (after == TokenKind::Ident && self.peek_at(3).kind == TokenKind::Colon)
    }

    /// Parses `Name { field: expr, ... }` at `Name`.
    pub(crate) fn struct_lit(&mut self) -> Parsed<Expr> {
        self.nested(|p| {
            let name_tok = p.bump();
            let name = p.to_ident(name_tok);
            p.bump(); // `{`
            let mut fields = Vec::new();
            p.with_struct_lit(|p| {
                while !p.at(TokenKind::RBrace) && !p.at(TokenKind::Eof) {
                    let field = p.ident("a field name or `}`")?;
                    p.expect(TokenKind::Colon, "`:` and field value")?;
                    let value = p.disjunction()?;
                    fields.push((field, value));
                    if !p.eat(TokenKind::Comma) {
                        break;
                    }
                }
                Ok(())
            })?;
            p.expect(TokenKind::RBrace, "`,` or `}` in struct literal")?;
            let span = p.span_from(name_tok.span);
            p.node(ExprKind::StructLit(Box::new(StructLitExpr { name, fields })), span)
        })
    }

    /// Parses `Enum::Variant` or `Enum::Variant(args...)` at `Enum`.
    pub(crate) fn enum_variant(&mut self) -> Parsed<Expr> {
        self.nested(|p| {
            let enum_tok = p.bump();
            let enum_name = p.to_ident(enum_tok);
            p.bump(); // `::`
            let variant = p.ident("an enum variant name after `::`")?;
            let args = if p.eat(TokenKind::LParen) {
                p.call_args()?
            } else {
                Vec::new()
            };
            let span = p.span_from(enum_tok.span);
            p.node(
                ExprKind::EnumVariant(Box::new(EnumVariantExpr {
                    enum_name,
                    variant,
                    args,
                })),
                span,
            )
        })
    }

    /// Parses `match scrutinee { pat => body, ... }` at the word `match`.
    pub(crate) fn match_expr(&mut self) -> Parsed<Expr> {
        let start = self.peek().span;
        let (scrutinee, arms) = self.match_parts()?;
        let span = self.span_from(start);
        self.node(ExprKind::Match(Box::new(MatchExpr { scrutinee, arms })), span)
    }

    /// Parses the scrutinee and arms of a `match`, usable as either expression or statement.
    pub(crate) fn match_parts(&mut self) -> Parsed<(Expr, Vec<MatchArm>)> {
        self.nested(|p| {
            p.bump(); // `match`
            let scrutinee = p.without_struct_lit(Self::disjunction)?;
            p.expect(TokenKind::LBrace, "`{` after `match` target")?;
            let mut arms = Vec::new();
            p.with_struct_lit(|p| {
                while !p.at(TokenKind::RBrace) && !p.at(TokenKind::Eof) {
                    let arm_start = p.peek().span;
                    let pattern = p.pattern()?;
                    p.expect(TokenKind::FatArrow, "`=>` after match pattern")?;
                    let is_block = p.at(TokenKind::LBrace);
                    let body = if is_block {
                        let block = p.block()?;
                        let span = block.span;
                        p.node(ExprKind::Block(Box::new(block)), span)?
                    } else {
                        p.disjunction()?
                    };
                    let span = p.span_from(arm_start);
                    arms.push(MatchArm { pattern, body, span });
                    if !p.eat(TokenKind::Comma) && !is_block && !p.at(TokenKind::RBrace) {
                        return p.unexpected("`,` or `}` after match arm");
                    }
                }
                Ok(())
            })?;
            p.expect(TokenKind::RBrace, "`}` after match arms")?;
            Ok((scrutinee, arms))
        })
    }

    fn pattern(&mut self) -> Parsed<Pattern> {
        let token = self.peek();
        if self.at_word("_") {
            self.bump();
            return Ok(Pattern::Wildcard);
        }
        if self.at_word("true") || self.at_word("false") {
            let val = self.at_word("true");
            self.bump();
            return Ok(Pattern::Bool(val));
        }
        if token.kind == TokenKind::Minus || token.kind == TokenKind::Number {
            let neg = self.eat(TokenKind::Minus);
            let num_tok = self.expect(TokenKind::Number, "an integer pattern")?;
            let text = self.text(num_tok);
            let raw = if neg { format!("-{text}") } else { text.to_owned() };
            let Ok(val) = raw.parse::<i64>() else {
                return self.fail("pattern must be a valid 64-bit integer", num_tok.span);
            };
            return Ok(Pattern::Int(val));
        }
        if token.kind == TokenKind::Ident && self.next_is(TokenKind::ColonColon) {
            let tok = self.bump();
            let enum_name = self.to_ident(tok);
            self.bump(); // `::`
            let variant = self.ident("an enum variant name after `::`")?;
            let mut bindings = Vec::new();
            if self.eat(TokenKind::LParen) {
                while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                    bindings.push(self.ident("a binding name or `_`")?);
                    if !self.eat(TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(TokenKind::RParen, "`,` or `)` in enum pattern")?;
            }
            return Ok(Pattern::EnumVariant {
                enum_name,
                variant,
                bindings,
            });
        }
        if token.kind == TokenKind::Ident {
            let tok = self.bump();
            let ident = self.to_ident(tok);
            return Ok(Pattern::Ident(ident));
        }
        self.unexpected("a match pattern (`_`, integer, `true`/`false`, or `Enum::Variant`)")
    }
}
