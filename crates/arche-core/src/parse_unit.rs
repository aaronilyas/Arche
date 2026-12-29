//! Unit-expression parsing for declarations (`: m^2/s`, `m^(3/2)`) and suffixes on number literals (`8.3 J/(mol*K)`).
//! Input: tokens from a `Parser`; outputs: `Parsed<UnitExpr>` and `Parsed<(i8, u8)>` rational unit exponents.

use crate::ast::{UnitExpr, UnitFactor};
use crate::cursor::{Parsed, Parser};
use crate::dim_exp::DimExp;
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

    /// Parses the optional unit after a number literal (`1e-9 m^2/s`, `8.3 J/(mol*K)`, `25 degC`).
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

    fn unit_continues(&self) -> bool {
        let operator = self.peek().span;
        let next = self.peek_at(1);
        self.previous()
            .is_some_and(|t| t.span.end == operator.start)
            && operator.end == next.span.start
            && matches!(next.kind, TokenKind::Ident | TokenKind::LParen)
    }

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

    /// Parses `symbol`, `symbol^int`, `symbol^(p/q)`, `1` or `(product)`; `sign` is -1 inside a denominator.
    fn unit_factor(&mut self, sign: i32, factors: &mut Vec<UnitFactor>) -> Parsed<()> {
        let token = self.peek();
        match token.kind {
            TokenKind::Ident if !self.at_label() => {
                self.bump();
                let (exponent, den) = match self.at(TokenKind::Caret) {
                    true => self.unit_exponent(sign)?,
                    false => (if sign < 0 { -1 } else { 1 }, 1),
                };
                let symbol = self.to_ident(token);
                factors.push(UnitFactor { symbol, exponent, den });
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

    /// Parses `^int`, `^-int`, `^(int)`, or `^(-?int/int)` at the cursor and multiplies by `sign`.
    fn unit_exponent(&mut self, sign: i32) -> Parsed<(i8, u8)> {
        let caret = self.bump();
        let (num, den) = if self.eat(TokenKind::LParen) {
            let negated = self.eat(TokenKind::Minus);
            let n = self.parse_uint_digits("an integer numerator such as `3`")?;
            let d = if self.eat(TokenKind::Slash) {
                self.parse_uint_digits("a positive integer denominator such as `2`")?
            } else {
                1
            };
            self.expect(TokenKind::RParen, "`)` after unit exponent")?;
            let eff_sign = if negated { -sign } else { sign };
            (n.checked_mul(eff_sign), d)
        } else {
            let negated = self.eat(TokenKind::Minus);
            let n = self.parse_uint_digits("an integer literal exponent such as `^2` or `^-1`")?;
            let eff_sign = if negated { -sign } else { sign };
            (n.checked_mul(eff_sign), 1)
        };
        let Some(exp) = num.and_then(|n| DimExp::new(n, den)) else {
            let message = "unit exponent is invalid or out of range";
            return self.fail(message, self.span_from(caret.span));
        };
        if self.at(TokenKind::Caret) {
            let message = "`^` cannot be chained; write a single exponent or add parentheses";
            return self.fail(message, self.peek().span);
        }
        Ok((exp.num(), exp.den()))
    }

    fn parse_uint_digits(&mut self, expected: &str) -> Parsed<i32> {
        let token = self.peek();
        let text = self.text(token);
        if token.kind != TokenKind::Number || !text.bytes().all(|b| b.is_ascii_digit()) {
            return self.unexpected(expected);
        }
        self.bump();
        match text.parse::<i32>() {
            Ok(n) => Ok(n),
            Err(_) => self.fail("exponent is out of range", token.span),
        }
    }
}
