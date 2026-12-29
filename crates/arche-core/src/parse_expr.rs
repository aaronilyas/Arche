//! Expression parsing with bounded nesting (`MAX_NESTING`) and size (`MAX_NODES`).
//! Input: tokens from a `Parser`; output: `Parsed<Expr>`.

use crate::ast::{BinaryOp, Expr, ExprKind};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::quantity::is_affine_unit_expr;
use crate::span::Span;

const MAX_NODES: usize = 512;

impl Parser<'_> {
    pub fn expression(&mut self) -> Parsed<Expr> {
        self.budgeted(Self::disjunction)
    }

    pub fn arithmetic(&mut self) -> Parsed<Expr> {
        self.budgeted(Self::sum)
    }

    pub(crate) fn budgeted(&mut self, parse: impl FnOnce(&mut Self) -> Parsed<Expr>) -> Parsed<Expr> {
        if self.expressions == 0 {
            self.nodes = 0;
        }
        self.expressions += 1;
        let result = parse(self);
        self.expressions -= 1;
        result
    }

    pub fn at_juxtaposed(&self) -> bool {
        let tok = self.peek();
        match tok.kind {
            TokenKind::Number | TokenKind::LParen => true,
            TokenKind::Ident => {
                let next = self.peek_at(1).kind;
                if matches!(next, TokenKind::Colon | TokenKind::Assign) {
                    return false;
                }
                !matches!(self.text(tok), "else" | "in")
            }
            _ => false,
        }
    }

    pub fn sum(&mut self) -> Parsed<Expr> {
        let mut lhs = self.product()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ if self.at_juxtaposed() => {
                    let found = self.describe(self.peek());
                    return self.fail(
                        format!("expected an operator, found {found}; use `*` to multiply"),
                        self.peek().span,
                    );
                }
                _ => return Ok(lhs),
            };
            self.bump();
            let rhs = self.product()?;
            lhs = self.binary(op, lhs, rhs)?;
        }
    }

    fn product(&mut self) -> Parsed<Expr> {
        let mut lhs = self.unary()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                TokenKind::Percent => BinaryOp::Mod,
                _ => return Ok(lhs),
            };
            self.bump();
            let rhs = self.unary()?;
            lhs = self.binary(op, lhs, rhs)?;
        }
    }

    fn binary(&mut self, op: BinaryOp, lhs: Expr, rhs: Expr) -> Parsed<Expr> {
        let span = lhs.span.to(rhs.span);
        self.node(ExprKind::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) }, span)
    }

    fn unary(&mut self) -> Parsed<Expr> {
        let is_neg = match self.peek().kind {
            TokenKind::Minus => true,
            TokenKind::Bang => false,
            _ => return self.power(),
        };
        self.nested(|p| {
            let operator = p.bump();
            let operand = p.unary()?;
            let span = operator.span.to(operand.span);
            if is_neg && !p.slice(operand.span).starts_with(['(', '-']) {
                match &operand.kind {
                    ExprKind::Literal { value, unit: Some(unit), .. } if is_affine_unit_expr(unit) => {
                        return p.node(ExprKind::Literal { value: -*value, raw_int: None, unit: Some(unit.clone()) }, span);
                    }
                    ExprKind::Literal { unit: None, raw_int: None, .. }
                        if p.slice(operand.span) == "9223372036854775808" =>
                    {
                        return p.node(ExprKind::Literal { value: i64::MIN as f64, raw_int: Some(i64::MIN), unit: None }, span);
                    }
                    _ => {}
                }
            }
            let kind = if is_neg { ExprKind::Neg(Box::new(operand)) } else { ExprKind::Not(Box::new(operand)) };
            p.node(kind, span)
        })
    }

    fn power(&mut self) -> Parsed<Expr> {
        let base = self.postfix()?;
        if !self.eat(TokenKind::Caret) {
            return Ok(base);
        }
        let exponent = self.nested(Self::unary)?;
        let span = base.span.to(exponent.span);
        self.node(ExprKind::Pow { base: Box::new(base), exponent: Box::new(exponent) }, span)
    }

    fn postfix(&mut self) -> Parsed<Expr> {
        let mut base = self.primary()?;
        if matches!(base.kind, ExprKind::Literal { .. }) {
            return Ok(base);
        }
        loop {
            if self.eat(TokenKind::LBracket) {
                let index = self.nested(Self::bracket_index)?;
                let span = self.span_from(base.span);
                base = self.node(ExprKind::Index { base: Box::new(base), index: Box::new(index) }, span)?;
            } else if self.eat(TokenKind::Dot) {
                base = self.dot_access(base)?;
            } else if self.at(TokenKind::LParen) && is_callable_base(&base.kind) {
                base = self.postfix_call(base)?;
            } else {
                return Ok(base);
            }
        }
    }

    fn bracket_index(&mut self) -> Parsed<Expr> {
        let prev = self.struct_lit_allowed;
        self.struct_lit_allowed = true;
        let index = self.disjunction();
        self.struct_lit_allowed = prev;
        let index = index?;
        self.expect(TokenKind::RBracket, "an operator or `]`")?;
        Ok(index)
    }

    fn primary(&mut self) -> Parsed<Expr> {
        let token = self.peek();
        match token.kind {
            TokenKind::Number => self.literal(),
            TokenKind::LParen => self.nested(Self::group),
            TokenKind::LBracket => self.nested(Self::vector),
            TokenKind::Pipe | TokenKind::OrOr => self.closure_expr(),
            TokenKind::Ident => {
                let word = self.text(token);
                if word == "if" {
                    let branches = Box::new(self.branches()?);
                    let span = self.span_from(token.span);
                    return self.node(ExprKind::If(branches), span);
                }
                if word == "match" {
                    return self.match_expr();
                }
                if word == "derive" && self.peek_at(1).kind == TokenKind::LBrace {
                    return self.derive_expr();
                }
                if word == "true" || word == "false" {
                    let value = word == "true";
                    self.bump();
                    return self.node(ExprKind::Bool(value), token.span);
                }
                match self.peek_at(1).kind {
                    TokenKind::LParen => self.call(),
                    TokenKind::ColonColon => self.enum_variant(),
                    TokenKind::LBrace if self.struct_lit_allowed && self.looks_like_struct_lit() => {
                        self.struct_lit()
                    }
                    TokenKind::Colon => self.unexpected("an expression"),
                    _ => {
                        self.bump();
                        self.node(ExprKind::Symbol(word.to_owned()), token.span)
                    }
                }
            }
            _ => self.unexpected("an expression"),
        }
    }

    fn group(&mut self) -> Parsed<Expr> {
        let open = self.bump().span;
        let prev = self.struct_lit_allowed;
        self.struct_lit_allowed = true;
        let first = self.disjunction();
        if let Ok(mut first) = first {
            if self.eat(TokenKind::Comma) {
                let mut items = vec![first];
                while !self.at(TokenKind::RParen) {
                    match self.disjunction() {
                        Ok(item) => items.push(item),
                        Err(e) => { self.struct_lit_allowed = prev; return Err(e); }
                    }
                    if !self.eat(TokenKind::Comma) { break; }
                }
                self.struct_lit_allowed = prev;
                self.expect(TokenKind::RParen, "`,` or `)` in tuple")?;
                let span = self.span_from(open);
                return self.node(ExprKind::Tuple(items), span);
            }
            self.struct_lit_allowed = prev;
            self.expect(TokenKind::RParen, "an operator or `)`")?;
            first.span = self.span_from(open);
            Ok(first)
        } else {
            self.struct_lit_allowed = prev;
            first
        }
    }

    fn vector(&mut self) -> Parsed<Expr> {
        let open = self.bump().span;
        let prev = self.struct_lit_allowed;
        self.struct_lit_allowed = true;
        let mut items = Vec::new();
        if !self.at(TokenKind::RBracket) {
            match self.disjunction() {
                Ok(first) => items.push(first),
                Err(e) => { self.struct_lit_allowed = prev; return Err(e); }
            }
            while self.eat(TokenKind::Comma) && !self.at(TokenKind::RBracket) {
                match self.disjunction() {
                    Ok(item) => items.push(item),
                    Err(e) => { self.struct_lit_allowed = prev; return Err(e); }
                }
            }
        }
        self.struct_lit_allowed = prev;
        self.expect(TokenKind::RBracket, "an operator, `,` or `]`")?;
        let span = self.span_from(open);
        self.node(ExprKind::Vector(items), span)
    }

    fn literal(&mut self) -> Parsed<Expr> {
        let token = self.bump();
        let text = self.text(token);
        let value = text.parse().unwrap_or(f64::INFINITY);
        if !value.is_finite() {
            let number = self.describe(token);
            return self.fail(format!("number {number} is too large to represent"), token.span);
        }
        let unit = self.unit_suffix()?;
        let raw_int = if unit.is_none() && text.bytes().all(|b| b.is_ascii_digit()) {
            text.parse::<i64>().ok()
        } else {
            None
        };
        let span = self.span_from(token.span);
        self.node(ExprKind::Literal { value, raw_int, unit }, span)
    }

    fn call(&mut self) -> Parsed<Expr> {
        self.nested(|p| {
            let name = p.bump();
            p.bump(); // `(`
            let args = p.call_args()?;
            let function = p.to_ident(name);
            let span = p.span_from(name.span);
            p.node(ExprKind::Call { function, args }, span)
        })
    }

    pub fn node(&mut self, kind: ExprKind, span: Span) -> Parsed<Expr> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            let last = self.previous().map_or(span, |token| token.span);
            return self.fail(format!("expression has more than {MAX_NODES} operands and operators; split it up"), last);
        }
        Ok(Expr { kind, span })
    }
}

fn is_callable_base(kind: &ExprKind) -> bool {
    !matches!(kind, ExprKind::Binary { .. } | ExprKind::Neg(_) | ExprKind::Pow { .. })
}
