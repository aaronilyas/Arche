//! Expression parsing with bounded nesting (`MAX_NESTING`) and size (`MAX_NODES`).
//! Input: tokens from a `Parser`; output: `Parsed<Expr>`.

use crate::ast::{BinaryOp, Expr, ExprKind};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::span::Span;

/// Most nodes allowed in one expression, which also bounds the depth of `a + a + ...` trees.
const MAX_NODES: usize = 512;

impl Parser<'_> {
    /// Parses a complete expression of any type with a fresh node budget.
    pub fn expression(&mut self) -> Parsed<Expr> {
        self.budgeted(Self::disjunction)
    }

    /// Like `expression`, but stops at comparison and logical operators.
    pub fn arithmetic(&mut self) -> Parsed<Expr> {
        self.budgeted(Self::sum)
    }

    /// An expression in a block that is itself inside an expression shares the budget of the outer one.
    pub(crate) fn budgeted(&mut self, parse: impl FnOnce(&mut Self) -> Parsed<Expr>) -> Parsed<Expr> {
        if self.expressions == 0 {
            self.nodes = 0;
        }
        self.expressions += 1;
        let result = parse(self);
        self.expressions -= 1;
        result
    }

    /// Whether an operand directly follows another one, as in `2 (x)` or `a b`.
    /// `name:` and `name =` are left to the caller: they start the next clause or parameter.
    pub fn at_juxtaposed(&self) -> bool {
        match self.peek().kind {
            TokenKind::Number | TokenKind::LParen => true,
            TokenKind::Ident => !self.at_label() && !self.next_is(TokenKind::Assign),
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
                    let message =
                        format!("expected an operator, found {found}; use `*` to multiply");
                    return self.fail(message, self.peek().span);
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
                _ => return Ok(lhs),
            };
            self.bump();
            let rhs = self.unary()?;
            lhs = self.binary(op, lhs, rhs)?;
        }
    }

    fn binary(&mut self, op: BinaryOp, lhs: Expr, rhs: Expr) -> Parsed<Expr> {
        let span = lhs.span.to(rhs.span);
        let (lhs, rhs) = (Box::new(lhs), Box::new(rhs));
        self.node(ExprKind::Binary { op, lhs, rhs }, span)
    }

    /// Unary minus binds looser than `^`, so `-x^2` is `-(x^2)`.
    fn unary(&mut self) -> Parsed<Expr> {
        let wrap = match self.peek().kind {
            TokenKind::Minus => ExprKind::Neg,
            TokenKind::Bang => ExprKind::Not,
            _ => return self.power(),
        };
        self.nested(|p| {
            let operator = p.bump();
            let operand = p.unary()?;
            let span = operator.span.to(operand.span);
            p.node(wrap(Box::new(operand)), span)
        })
    }

    fn power(&mut self) -> Parsed<Expr> {
        let base = self.postfix()?;
        if !self.at(TokenKind::Caret) {
            return Ok(base);
        }
        let exponent = self.exponent(1)?;
        let span = self.span_from(base.span);
        let base = Box::new(base);
        self.node(ExprKind::Pow { base, exponent }, span)
    }

    /// Parses `primary ('.' ('x' | 'y' | 'z') | '[' index ']')*`.
    fn postfix(&mut self) -> Parsed<Expr> {
        let mut base = self.primary()?;
        if matches!(base.kind, ExprKind::Literal { .. }) {
            return Ok(base);
        }
        loop {
            let index = if self.eat(TokenKind::LBracket) {
                let index = self.nested(Self::sum)?;
                self.expect(TokenKind::RBracket, "an operator or `]`")?;
                index
            } else if self.eat(TokenKind::Dot) {
                let token = self.peek();
                let value = match self.text(token) {
                    "x" => 0.0,
                    "y" => 1.0,
                    "z" => 2.0,
                    _ => return self.unexpected("a component `x`, `y` or `z`"),
                };
                self.bump();
                let kind = ExprKind::Literal { value, unit: None };
                self.node(kind, token.span)?
            } else {
                return Ok(base);
            };
            let span = self.span_from(base.span);
            let (inner, index) = (Box::new(base), Box::new(index));
            base = self.node(ExprKind::Index { base: inner, index }, span)?;
        }
    }

    fn primary(&mut self) -> Parsed<Expr> {
        let token = self.peek();
        match token.kind {
            TokenKind::Ident if self.at_word("if") => {
                let branches = Box::new(self.branches()?);
                let span = self.span_from(token.span);
                self.node(ExprKind::If(branches), span)
            }
            TokenKind::Ident if self.at_word("true") || self.at_word("false") => {
                let value = self.at_word("true");
                self.bump();
                self.node(ExprKind::Bool(value), token.span)
            }
            TokenKind::LBracket => self.nested(Self::vector),
            TokenKind::Number => self.literal(),
            TokenKind::Ident if self.next_is(TokenKind::LParen) => self.call(),
            TokenKind::Ident if !self.at_label() => {
                self.bump();
                let name = self.text(token).to_owned();
                self.node(ExprKind::Symbol(name), token.span)
            }
            TokenKind::LParen => self.nested(Self::group),
            _ => self.unexpected("an expression"),
        }
    }

    /// Parses `'(' expression ')'`.
    fn group(&mut self) -> Parsed<Expr> {
        let open = self.bump().span;
        let mut inner = self.disjunction()?;
        self.expect(TokenKind::RParen, "an operator or `)`")?;
        // The parentheses belong to the span, so that source slices stay balanced.
        inner.span = self.span_from(open);
        Ok(inner)
    }

    /// Parses `'[' element (',' element)* ','? ']'`.
    fn vector(&mut self) -> Parsed<Expr> {
        let open = self.bump().span;
        let mut items = vec![self.sum()?];
        while self.eat(TokenKind::Comma) && !self.at(TokenKind::RBracket) {
            items.push(self.sum()?);
        }
        self.expect(TokenKind::RBracket, "an operator, `,` or `]`")?;
        let span = self.span_from(open);
        self.node(ExprKind::Vector(items), span)
    }

    fn literal(&mut self) -> Parsed<Expr> {
        let token = self.bump();
        let value = self.text(token).parse().unwrap_or(f64::INFINITY);
        if !value.is_finite() {
            let number = self.describe(token);
            let message = format!("number {number} is too large to represent");
            return self.fail(message, token.span);
        }
        let unit = self.unit_suffix()?;
        let span = self.span_from(token.span);
        self.node(ExprKind::Literal { value, unit }, span)
    }

    fn call(&mut self) -> Parsed<Expr> {
        self.nested(|p| {
            let name = p.bump();
            p.bump(); // `(`, checked by `primary`
            let mut args = Vec::new();
            if !p.at(TokenKind::RParen) {
                args.push(p.disjunction()?);
                while p.eat(TokenKind::Comma) {
                    args.push(p.disjunction()?);
                }
            }
            p.expect(TokenKind::RParen, "an operator, `,` or `)`")?;
            let function = p.to_ident(name);
            let span = p.span_from(name.span);
            p.node(ExprKind::Call { function, args }, span)
        })
    }

    /// Builds a node, charging it to the budget of the current expression.
    pub fn node(&mut self, kind: ExprKind, span: Span) -> Parsed<Expr> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            let last = self.previous().map_or(span, |token| token.span);
            let message =
                format!("expression has more than {MAX_NODES} operands and operators; split it up");
            return self.fail(message, last);
        }
        Ok(Expr { kind, span })
    }
}
