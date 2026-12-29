//! Parsing of closure literals (`|x: m| -> m^2 { x^2 }`, `|x| x^2`, `|| 1`) and `fn` contracts.
//! Input: tokens from a `Parser`; outputs: `Parsed<Expr>` (closure) and `Parsed<Vec<Constraint>>`.

use crate::ast::{
    CallExprNode, ClosureExpr, ClosureParam, Constraint, ConstraintKind, Expr, ExprKind, Ident,
};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

impl Parser<'_> {
    #[inline(never)]
    pub(crate) fn postfix_call(&mut self, base: Expr) -> Parsed<Expr> {
        self.bump();
        let args = self.nested(Self::call_args)?;
        let span = self.span_from(base.span);
        self.node(ExprKind::CallExpr(Box::new(CallExprNode { callee: base, args })), span)
    }

    /// Parses `|x: T, y| [-> Ret] body` or `|| [-> Ret] body`.
    #[inline(never)]
    pub(crate) fn closure_expr(&mut self) -> Parsed<Expr> {
        self.nested(|p| {
            let start = p.peek().span;
            let mut params = Vec::new();
            if p.eat(TokenKind::OrOr) {
                // Zero-parameter closure `|| ...`.
            } else {
                p.expect(TokenKind::Pipe, "`|` to start closure")?;
                while !p.eat(TokenKind::Pipe) {
                    let name = p.ident("a closure parameter name or `|`")?;
                    let ty = if p.eat(TokenKind::Colon) {
                        Some(p.type_expr()?)
                    } else {
                        None
                    };
                    params.push(ClosureParam { name, ty });
                    if !p.eat(TokenKind::Comma) {
                        p.expect(TokenKind::Pipe, "`,` or `|` after closure parameter")?;
                        break;
                    }
                }
            }
            let returns = if p.eat(TokenKind::Arrow) {
                Some(p.type_expr()?)
            } else {
                None
            };
            let body = if p.at(TokenKind::LBrace) {
                let block = p.block()?;
                let bspan = block.span;
                p.node(ExprKind::Block(Box::new(block)), bspan)?
            } else {
                p.expression()?
            };
            let span = p.span_from(start);
            p.node(
                ExprKind::Closure(Box::new(ClosureExpr {
                    params,
                    returns,
                    body,
                })),
                span,
            )
        })
    }

    /// Parses optional `in Field` and `requires:` / `assume:` clauses on a `fn` header.
    pub(crate) fn fn_header_contracts(
        &mut self,
    ) -> Parsed<(Option<Ident>, Vec<Constraint>)> {
        let mut field = None;
        let mut contracts = Vec::new();
        loop {
            if field.is_none() && self.at_word("in") {
                self.bump();
                field = Some(self.ident("a field name after `in`")?);
                continue;
            }
            if self.at_word("requires") && self.next_is(TokenKind::Colon) {
                self.bump();
                self.bump();
                contracts.extend(self.constraints(ConstraintKind::Precondition)?);
                self.eat(TokenKind::Semi);
                continue;
            }
            if self.at_word("assume") && self.next_is(TokenKind::Colon) {
                self.bump();
                self.bump();
                contracts.extend(self.constraints(ConstraintKind::Assumption)?);
                self.eat(TokenKind::Semi);
                continue;
            }
            if self.at_word("ensures") && self.next_is(TokenKind::Colon) {
                self.bump();
                self.bump();
                contracts.extend(self.constraints(ConstraintKind::Ensures)?);
                self.eat(TokenKind::Semi);
                continue;
            }
            break;
        }
        Ok((field, contracts))
    }

    /// Parses any leading `requires:` / `assume:` clauses placed at the top of a `fn` body `{ ... }`.
    pub(crate) fn fn_body_leading_contracts(
        &mut self,
        contracts: &mut Vec<Constraint>,
    ) -> Parsed<()> {
        loop {
            if self.at_word("requires") && self.next_is(TokenKind::Colon) {
                self.bump();
                self.bump();
                contracts.extend(self.constraints(ConstraintKind::Precondition)?);
                self.expect(TokenKind::Semi, "`;` after `requires:` clause")?;
                continue;
            }
            if self.at_word("assume") && self.next_is(TokenKind::Colon) {
                self.bump();
                self.bump();
                contracts.extend(self.constraints(ConstraintKind::Assumption)?);
                self.expect(TokenKind::Semi, "`;` after `assume:` clause")?;
                continue;
            }
            if self.at_word("ensures") && self.next_is(TokenKind::Colon) {
                self.bump();
                self.bump();
                contracts.extend(self.constraints(ConstraintKind::Ensures)?);
                self.expect(TokenKind::Semi, "`;` after `ensures:` clause")?;
                continue;
            }
            break;
        }
        Ok(())
    }
}
