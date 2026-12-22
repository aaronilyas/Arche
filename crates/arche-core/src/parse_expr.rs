//! Expression and comparison parsing with bounded nesting (`MAX_NESTING`) and size (`MAX_NODES`).
//! Input: tokens from a `Parser`; outputs: `Parsed<Expr>` and `Parsed<Vec<Constraint>>`.

use crate::ast::{BinaryOp, CmpOp, Constraint, ConstraintKind, Expr, ExprKind};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::span::Span;

/// Most nodes allowed in one expression, which also bounds the depth of `a + a + ...` trees.
const MAX_NODES: usize = 512;

impl Parser<'_> {
    /// Parses `chain ('&&' chain)*` tagged with `kind`, flattened into single comparisons in source order.
    pub fn constraints(&mut self, kind: ConstraintKind) -> Parsed<Vec<Constraint>> {
        let mut constraints = Vec::new();
        self.comparison_chain(kind, &mut constraints)?;
        while self.eat(TokenKind::AndAnd) {
            self.comparison_chain(kind, &mut constraints)?;
        }
        Ok(constraints)
    }

    /// Parses `a < b < c` into the constraints `a < b` and `b < c`.
    fn comparison_chain(
        &mut self,
        kind: ConstraintKind,
        constraints: &mut Vec<Constraint>,
    ) -> Parsed<()> {
        let mut lhs = self.expression()?;
        if self.at(TokenKind::Assign) {
            let message = "expected a comparison, found `=`; use `==` to compare in a regime";
            return self.fail(message, self.peek().span);
        }
        if self.comparison_operator().is_none() {
            return self.unexpected("a comparison operator such as `<` or `>=`");
        }
        while let Some(op) = self.comparison_operator() {
            self.bump();
            let rhs = self.expression()?;
            let next_lhs = rhs.clone();
            let span = lhs.span.to(rhs.span);
            constraints.push(Constraint {
                lhs,
                op,
                rhs,
                kind,
                span,
            });
            lhs = next_lhs;
        }
        Ok(())
    }

    fn comparison_operator(&self) -> Option<CmpOp> {
        Some(match self.peek().kind {
            TokenKind::Lt => CmpOp::Lt,
            TokenKind::Le => CmpOp::Le,
            TokenKind::Gt => CmpOp::Gt,
            TokenKind::Ge => CmpOp::Ge,
            TokenKind::EqEq => CmpOp::Eq,
            TokenKind::NotEq => CmpOp::Ne,
            _ => return None,
        })
    }

    /// Parses a complete expression with a fresh node budget.
    pub fn expression(&mut self) -> Parsed<Expr> {
        self.nodes = 0;
        self.sum()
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

    fn sum(&mut self) -> Parsed<Expr> {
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
        if !self.at(TokenKind::Minus) {
            return self.power();
        }
        self.nested(|p| {
            let minus = p.bump();
            let operand = p.unary()?;
            let span = minus.span.to(operand.span);
            p.node(ExprKind::Neg(Box::new(operand)), span)
        })
    }

    fn power(&mut self) -> Parsed<Expr> {
        let base = self.primary()?;
        if !self.at(TokenKind::Caret) {
            return Ok(base);
        }
        let exponent = self.exponent(1)?;
        let span = self.span_from(base.span);
        let base = Box::new(base);
        self.node(ExprKind::Pow { base, exponent }, span)
    }

    fn primary(&mut self) -> Parsed<Expr> {
        let token = self.peek();
        match token.kind {
            TokenKind::Number => self.literal(),
            TokenKind::Ident if self.next_is(TokenKind::LParen) => self.call(),
            TokenKind::Ident if !self.at_label() => {
                self.bump();
                let name = self.text(token).to_owned();
                self.node(ExprKind::Symbol(name), token.span)
            }
            TokenKind::LParen => self.nested(|p| {
                p.bump();
                let inner = p.sum()?;
                if p.comparison_operator().is_some() || p.at(TokenKind::AndAnd) {
                    let message = "expected `)`; conditions cannot be parenthesised, \
                                   write `a < b && c < d`";
                    return p.fail(message, p.peek().span);
                }
                p.expect(TokenKind::RParen, "an operator or `)`")?;
                // The parentheses belong to the span, so that source slices stay balanced.
                let span = p.span_from(token.span);
                Ok(Expr { span, ..inner })
            }),
            _ => self.unexpected("an expression"),
        }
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
            let mut args = vec![p.sum()?];
            while p.eat(TokenKind::Comma) {
                args.push(p.sum()?);
            }
            p.expect(TokenKind::RParen, "an operator, `,` or `)`")?;
            let function = p.to_ident(name);
            let span = p.span_from(name.span);
            p.node(ExprKind::Call { function, args }, span)
        })
    }

    /// Builds a node, charging it to the budget of the current expression.
    fn node(&mut self, kind: ExprKind, span: Span) -> Parsed<Expr> {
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
