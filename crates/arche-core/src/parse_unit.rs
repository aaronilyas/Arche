//! Unit-expression parsing for declarations (`: m^2/s`) and for suffixes on number literals (`8.3 J/(mol*K)`).
//! Input: tokens from a `Parser`; outputs: `Parsed<UnitExpr>` and `Parsed<i8>` integer exponents.

use crate::ast::{UnitExpr, UnitFactor};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

impl Parser<'_> {
    /// Parses a declared unit: `factor (('*' | '/') factor)*`, where whitespace is insignificant.
    pub fn unit(&mut self) -> Parsed<UnitExpr> {
        let start = self.peek().span;
        let mut factors = Vec::new();
        self.unit_product(1, &mut factors)?;
        if self.at_juxtaposed() {
            return self.unexpected("`*` or `/` between units");
        }
        Ok(UnitExpr {
            factors,
            span: self.span_from(start),
        })
    }

    /// Parses the optional unit after a number literal.
    ///
    /// The first symbol is any identifier following the number, with or without whitespace, and may
    /// carry an `^int` power. The unit then extends across `*` or `/` only when the operator touches
    /// both neighbours and is followed by an identifier or `(`:
    ///
    /// - `1e-9 m^2/s` and `8.3 J/(mol*K)` are single literals;
    /// - `2 m / L` is the literal `2 m` divided by the symbol `L`, whereas in `2 m/L` `L` is a unit;
    /// - `2 m/3` is the literal `2 m` divided by `3`.
    ///
    /// An identifier followed by `:` is never a unit: it labels the next clause or parameter.
    pub fn unit_suffix(&mut self) -> Parsed<Option<UnitExpr>> {
        if !self.at(TokenKind::Ident) || self.at_label() {
            return Ok(None);
        }
        let start = self.peek().span;
        let mut factors = Vec::new();
        self.unit_factor(1, &mut factors)?;
        while let Some(sign) = self.unit_operator().filter(|_| self.unit_continues()) {
            self.bump();
            self.unit_factor(sign, &mut factors)?;
        }
        Ok(Some(UnitExpr {
            factors,
            span: self.span_from(start),
        }))
    }

    /// Whether the operator at the cursor touches both neighbours and is followed by a unit symbol or group.
    fn unit_continues(&self) -> bool {
        let operator = self.peek().span;
        let next = self.peek_at(1);
        self.previous()
            .is_some_and(|t| t.span.end == operator.start)
            && operator.end == next.span.start
            && matches!(next.kind, TokenKind::Ident | TokenKind::LParen)
    }

    /// Returns the exponent sign applied by a `*` or `/` at the cursor.
    fn unit_operator(&self) -> Option<i32> {
        match self.peek().kind {
            TokenKind::Star => Some(1),
            TokenKind::Slash => Some(-1),
            _ => None,
        }
    }

    fn unit_product(&mut self, sign: i32, factors: &mut Vec<UnitFactor>) -> Parsed<()> {
        self.unit_factor(sign, factors)?;
        while let Some(operator) = self.unit_operator() {
            self.bump();
            self.unit_factor(sign * operator, factors)?;
        }
        Ok(())
    }

    /// Parses `symbol`, `symbol^int`, `1` or `(product)`; `sign` is -1 inside a denominator.
    fn unit_factor(&mut self, sign: i32, factors: &mut Vec<UnitFactor>) -> Parsed<()> {
        let token = self.peek();
        match token.kind {
            TokenKind::Ident if !self.at_label() => {
                self.bump();
                let exponent = match self.at(TokenKind::Caret) {
                    true => self.exponent(sign)?,
                    false => {
                        if sign < 0 {
                            -1
                        } else {
                            1
                        }
                    }
                };
                let symbol = self.to_ident(token);
                factors.push(UnitFactor { symbol, exponent });
                Ok(())
            }
            TokenKind::LParen => {
                self.nested(|p| {
                    p.bump();
                    p.unit_product(sign, factors)?;
                    p.close_unit_group()
                })?;
                if self.at(TokenKind::Caret) {
                    let message = "a unit group cannot be raised to a power; \
                                   put the exponent on each symbol, e.g. `m^2/s^2`";
                    return self.fail(message, self.peek().span);
                }
                Ok(())
            }
            TokenKind::Number if self.text(token) == "1" => {
                self.bump();
                Ok(())
            }
            TokenKind::Number => self.fail(
                format!(
                    "expected a unit, found {}; the only number allowed in a unit is `1`",
                    self.describe(token)
                ),
                token.span,
            ),
            _ => self.unexpected("a unit such as `m/s` or `1`"),
        }
    }

    fn close_unit_group(&mut self) -> Parsed<()> {
        if self.at(TokenKind::Plus) || self.at(TokenKind::Minus) {
            let message = "units cannot be added or subtracted; to multiply a literal by an \
                           expression, put spaces around the operator, e.g. `2 m * (a + b)`";
            return self.fail(message, self.peek().span);
        }
        self.expect(TokenKind::RParen, "`*`, `/` or `)` in unit group")?;
        Ok(())
    }

    /// Parses `^int` or `^-int` at the cursor and multiplies it by `sign`.
    pub fn exponent(&mut self, sign: i32) -> Parsed<i8> {
        let caret = self.bump();
        let negated = self.eat(TokenKind::Minus);
        let token = self.peek();
        let text = self.text(token);
        if token.kind != TokenKind::Number || !text.bytes().all(|b| b.is_ascii_digit()) {
            return self.unexpected("an integer literal exponent such as `^2` or `^-1`");
        }
        self.bump();
        let sign = if negated { -sign } else { sign };
        let value = text.parse::<i32>().ok().map(|n| n * sign);
        let Some(value) = value.and_then(|n| i8::try_from(n).ok()) else {
            let message = "exponent is out of range; it must lie between -128 and 127";
            return self.fail(message, self.span_from(caret.span));
        };
        if self.at(TokenKind::Caret) {
            let message = "`^` cannot be chained; write a single exponent or add parentheses";
            return self.fail(message, self.peek().span);
        }
        Ok(value)
    }
}
