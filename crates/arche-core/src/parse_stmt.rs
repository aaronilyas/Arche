//! Parsing of `let` bindings (including tuple destructuring), compound assignments, and effect calls (`push`).
//! Input: tokens from a `Parser`; outputs: `Parsed<StmtKind>` and `Parsed<Option<Expr>>`.

use crate::ast::{AssignTarget, BinaryOp, Expr, ExprKind, Ident, LetTarget, Stmt, StmtKind};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::span::Span;

impl Parser<'_> {
    pub(crate) fn expr_or_assign_step(
        &mut self,
        start: Span,
        statements: &mut Vec<Stmt>,
    ) -> Parsed<Option<Expr>> {
        let expr = self.expression()?;
        if let Some(op) = self.assign_op() {
            let target = self.assign_target(expr)?;
            self.bump();
            let value = self.expression()?;
            self.expect(TokenKind::Semi, "an operator or `;` after assignment")?;
            let span = self.span_from(start);
            statements.push(Stmt {
                kind: StmtKind::Assign { target, op, value },
                span,
            });
            return Ok(None);
        }
        if self.at(TokenKind::Semi) {
            if is_effect_expr(&expr) {
                self.bump();
                let span = self.span_from(start);
                statements.push(Stmt {
                    kind: StmtKind::Expr(expr),
                    span,
                });
                return Ok(None);
            }
            let message = "an expression has no effect as a statement; drop the `;` to make it \
                           the block's value, or use `let` or `return`";
            return self.fail(message, self.peek().span);
        }
        Ok(Some(expr))
    }

    pub(crate) fn let_statement(&mut self) -> Parsed<StmtKind> {
        self.bump();
        let mutable = self.at_word("mut") && self.next_is(TokenKind::Ident);
        if mutable {
            self.bump();
        }
        let target = if !mutable && self.eat(TokenKind::LParen) {
            let mut names = Vec::new();
            while !self.at(TokenKind::RParen) && !self.at(TokenKind::Eof) {
                names.push(self.ident("a variable name")?);
                if !self.eat(TokenKind::Comma) {
                    break;
                }
            }
            self.expect(TokenKind::RParen, "`,` or `)` in tuple binding")?;
            LetTarget::Tuple(names)
        } else {
            LetTarget::Ident(self.ident("a variable name")?)
        };
        let ty = match self.eat(TokenKind::Colon) {
            true => Some(self.type_expr()?),
            false => None,
        };
        self.expect(TokenKind::Assign, "`=` and the variable's value")?;
        let value = self.expression()?;
        self.expect(TokenKind::Semi, "an operator or `;` after `let`")?;
        Ok(StmtKind::Let {
            target,
            mutable,
            ty,
            value,
        })
    }

    fn assign_op(&self) -> Option<Option<BinaryOp>> {
        Some(match self.peek().kind {
            TokenKind::Assign => None,
            TokenKind::PlusEq => Some(BinaryOp::Add),
            TokenKind::MinusEq => Some(BinaryOp::Sub),
            TokenKind::StarEq => Some(BinaryOp::Mul),
            TokenKind::SlashEq => Some(BinaryOp::Div),
            TokenKind::PercentEq => Some(BinaryOp::Mod),
            _ => return None,
        })
    }

    fn assign_target(&mut self, expr: Expr) -> Parsed<AssignTarget> {
        let span = expr.span;
        match expr.kind {
            ExprKind::Symbol(name) => Ok(AssignTarget::Var(Ident { name, span })),
            ExprKind::Index { base, index } => match base.kind {
                ExprKind::Symbol(name) => Ok(AssignTarget::Index {
                    name: Ident { name, span: base.span },
                    index,
                }),
                _ => self.fail("assignment target must be a variable, `var[i]`, or `var.field`", span),
            },
            ExprKind::Field(field_expr) => match field_expr.base.kind {
                ExprKind::Symbol(name) => Ok(AssignTarget::Field {
                    name: Ident { name, span: field_expr.base.span },
                    field: field_expr.field,
                }),
                _ => self.fail("assignment target must be a variable, `var[i]`, or `var.field`", span),
            },
            _ => self.fail("cannot assign to this expression", span),
        }
    }
}

fn is_effect_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::MethodCall(mc) => mc.method.name == "push",
        ExprKind::Call { function, .. } => function.name == "push",
        _ => false,
    }
}
