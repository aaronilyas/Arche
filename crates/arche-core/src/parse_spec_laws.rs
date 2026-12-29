//! Parsing of `conservation:`, `property:`, and `forall` clauses inside `spec Name { ... }` blocks.
//! Input: tokens from a `Parser`; outputs: `Parsed<ConservationLaw>` and `Parsed<SpecProperty>`.

use crate::ast::{
    CmpOp, ConservationLaw, Constraint, ConstraintKind, Expr, ExprKind, Ident, QuantifiedVar,
    SpecProperty,
};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::span::Span;

impl Parser<'_> {
    pub(crate) fn spec_conservation_clause(&mut self) -> Parsed<ConservationLaw> {
        if self.at(TokenKind::Ident) && self.next_is(TokenKind::Semi) {
            let ident = self.ident("a conserved quantity name")?;
            self.bump();
            return Ok(ConservationLaw::Quantity(ident));
        }
        let expr = self.expression()?;
        let law = if self.eat(TokenKind::Assign) {
            let rhs = self.arithmetic()?;
            let span = expr.span.to(rhs.span);
            ConservationLaw::Constraint(Box::new(Constraint {
                lhs: expr,
                op: CmpOp::Eq,
                rhs,
                kind: ConstraintKind::Invariant,
                span,
            }))
        } else if let ExprKind::Compare { op, lhs, rhs } = expr.kind {
            ConservationLaw::Constraint(Box::new(Constraint {
                lhs: *lhs,
                op,
                rhs: *rhs,
                kind: ConstraintKind::Invariant,
                span: expr.span,
            }))
        } else if let ExprKind::Symbol(name) = expr.kind {
            ConservationLaw::Quantity(Ident { name, span: expr.span })
        } else {
            let span = expr.span;
            ConservationLaw::Constraint(Box::new(Constraint {
                lhs: expr,
                op: CmpOp::Eq,
                rhs: Expr { kind: ExprKind::Bool(true), span },
                kind: ConstraintKind::Invariant,
                span,
            }))
        };
        self.expect(TokenKind::Semi, "`;` after `conservation:` clause")?;
        Ok(law)
    }

    pub(crate) fn spec_property_clause(&mut self) -> Parsed<SpecProperty> {
        let start = self.previous().map_or(self.peek().span, |t| t.span);
        if self.at_word("forall") {
            return self.spec_forall_clause(Some(start));
        }
        let expr = self.expression()?;
        let span = start.to(expr.span);
        self.expect(TokenKind::Semi, "`;` after `property:` clause")?;
        Ok(SpecProperty { bindings: Vec::new(), assertion: Some(expr), span })
    }

    pub(crate) fn spec_forall_clause(&mut self, prefix_start: Option<Span>) -> Parsed<SpecProperty> {
        let kw = self.bump().span;
        let start = prefix_start.unwrap_or(kw);
        let mut bindings = Vec::new();
        loop {
            let var = self.ident("a quantified variable name")?;
            if !self.at_word("in") {
                return self.unexpected("`in` after quantified variable");
            }
            self.bump();
            let lower = self.without_struct_lit(Self::arithmetic)?;
            self.expect(TokenKind::DotDot, "`..` in `forall` range")?;
            let upper = self.without_struct_lit(Self::arithmetic)?;
            let span = var.span.to(upper.span);
            bindings.push(QuantifiedVar { name: var, lower, upper, span });
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        let assertion = if self.eat(TokenKind::FatArrow) { Some(self.expression()?) } else { None };
        let span = self.span_from(start);
        self.expect(TokenKind::Semi, "`;` after `forall` clause")?;
        Ok(SpecProperty { bindings, assertion, span })
    }
}
