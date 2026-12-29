//! Parsing of conditions: comparisons, `&&`, `||`, and the constraints of `regime:` and `assume:` clauses.
//! Input: tokens from a `Parser`; outputs: `Parsed<Expr>` and `Parsed<Vec<Constraint>>`.

use crate::ast::{CmpOp, Constraint, ConstraintKind, Expr, ExprKind, LogicOp};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

impl Parser<'_> {
    /// Parses `condition ('&&' condition)*` tagged with `kind`, flattened into single comparisons in source
    /// order. A clause with an `||` outside parentheses is one constraint.
    pub fn constraints(&mut self, kind: ConstraintKind) -> Parsed<Vec<Constraint>> {
        let mut constraints = Vec::new();
        if self.clause_has_alternatives() {
            let condition = self.expression()?;
            flatten(condition, kind, &mut constraints);
            return Ok(constraints);
        }
        self.comparison_chain(kind, &mut constraints)?;
        while self.eat(TokenKind::AndAnd) || self.eat(TokenKind::Comma) {
            self.comparison_chain(kind, &mut constraints)?;
        }
        Ok(constraints)
    }

    /// Whether an `||` occurs outside parentheses before the end of the clause.
    fn clause_has_alternatives(&self) -> bool {
        let mut depth = 0usize;
        for ahead in 0.. {
            let tok = self.peek_at(ahead);
            match tok.kind {
                TokenKind::OrOr if depth == 0 => return true,
                TokenKind::Semi | TokenKind::LBrace | TokenKind::Comma if depth == 0 => return false,
                TokenKind::Ident
                    if depth == 0
                        && ahead > 0
                        && self.peek_at(ahead + 1).kind == TokenKind::Colon
                        && matches!(self.text(tok), "requires" | "assume" | "ensures") =>
                {
                    return false;
                }
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace if depth > 0 => {
                    depth -= 1;
                }
                TokenKind::RBrace | TokenKind::Eof => return false,
                _ => {}
            }
        }
        false
    }

    /// Parses `a < b < c`, `a < b == c < d`, or a condition such as `f(x)` into constraints.
    fn comparison_chain(
        &mut self,
        kind: ConstraintKind,
        constraints: &mut Vec<Constraint>,
    ) -> Parsed<()> {
        let expr = self.budgeted(Self::equality)?;
        if self.at(TokenKind::Assign) {
            let message = "expected a comparison, found `=`; use `==` to compare in a regime";
            return self.fail(message, self.peek().span);
        }
        if matches!(expr.kind, ExprKind::Compare { .. } | ExprKind::Logic { .. }) {
            flatten(expr, kind, constraints);
            return Ok(());
        }
        let complete = matches!(
            self.peek().kind,
            TokenKind::Semi | TokenKind::AndAnd | TokenKind::Comma | TokenKind::RBrace | TokenKind::LBrace
        );
        if complete && may_be_condition(&expr) {
            flatten(expr, kind, constraints);
            return Ok(());
        }
        self.unexpected("a comparison operator such as `<` or `>=`")
    }

    fn ordering_operator(&self) -> Option<CmpOp> {
        Some(match self.peek().kind {
            TokenKind::Lt => CmpOp::Lt,
            TokenKind::Le => CmpOp::Le,
            TokenKind::Gt => CmpOp::Gt,
            TokenKind::Ge => CmpOp::Ge,
            _ => return None,
        })
    }

    fn equality_operator(&self) -> Option<CmpOp> {
        Some(match self.peek().kind {
            TokenKind::EqEq => CmpOp::Eq,
            TokenKind::NotEq => CmpOp::Ne,
            _ => return None,
        })
    }

    /// Parses `conjunction ('||' conjunction)*`.
    pub fn disjunction(&mut self) -> Parsed<Expr> {
        let mut lhs = self.conjunction()?;
        while self.eat(TokenKind::OrOr) {
            let rhs = self.conjunction()?;
            lhs = self.logic(LogicOp::Or, lhs, rhs)?;
        }
        Ok(lhs)
    }

    fn conjunction(&mut self) -> Parsed<Expr> {
        let mut lhs = self.equality()?;
        while self.eat(TokenKind::AndAnd) {
            let rhs = self.equality()?;
            lhs = self.logic(LogicOp::And, lhs, rhs)?;
        }
        Ok(lhs)
    }

    /// Parses `comparison (('==' | '!=') comparison)*`, so `a < b == true` is `(a < b) == true`.
    fn equality(&mut self) -> Parsed<Expr> {
        let mut lhs = self.comparison()?;
        while let Some(op) = self.equality_operator() {
            self.bump();
            let rhs = self.comparison()?;
            let span = lhs.span.to(rhs.span);
            let kind = ExprKind::Compare {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
            lhs = self.node(kind, span)?;
        }
        Ok(lhs)
    }

    /// Parses `sum (('<' | '<=' | '>' | '>=') sum)*`, reading `a < b < c` as `a < b && b < c`.
    fn comparison(&mut self) -> Parsed<Expr> {
        let mut lhs = self.sum()?;
        let mut chain = None;
        while let Some(op) = self.ordering_operator() {
            self.bump();
            let rhs = self.sum()?;
            let next_lhs = rhs.clone();
            let span = lhs.span.to(rhs.span);
            let (left, right) = (Box::new(lhs), Box::new(rhs));
            let kind = ExprKind::Compare {
                op,
                lhs: left,
                rhs: right,
            };
            let link = self.node(kind, span)?;
            chain = Some(match chain {
                Some(previous) => self.logic(LogicOp::And, previous, link)?,
                None => link,
            });
            lhs = next_lhs;
        }
        Ok(chain.unwrap_or(lhs))
    }

    fn logic(&mut self, op: LogicOp, lhs: Expr, rhs: Expr) -> Parsed<Expr> {
        let span = lhs.span.to(rhs.span);
        let (lhs, rhs) = (Box::new(lhs), Box::new(rhs));
        self.node(ExprKind::Logic { op, lhs, rhs }, span)
    }
}

/// Whether `expr` can be true or false, judging by its syntax.
fn may_be_condition(expr: &Expr) -> bool {
    matches!(
        expr.kind,
        ExprKind::Bool(_)
            | ExprKind::Symbol(_)
            | ExprKind::Call { .. }
            | ExprKind::MethodCall(_)
            | ExprKind::Field(_)
            | ExprKind::TupleIndex { .. }
            | ExprKind::Not(_)
            | ExprKind::Compare { .. }
            | ExprKind::Logic { .. }
            | ExprKind::If(_)
            | ExprKind::Match(_)
            | ExprKind::Block(_)
            | ExprKind::Derive(_)
    )
}

/// Splits a condition at `&&` into constraints.
fn flatten(condition: Expr, kind: ConstraintKind, constraints: &mut Vec<Constraint>) {
    let span = condition.span;
    let (lhs, op, rhs) = match condition.kind {
        ExprKind::Logic {
            op: LogicOp::And,
            lhs,
            rhs,
        } => {
            flatten(*lhs, kind, constraints);
            flatten(*rhs, kind, constraints);
            return;
        }
        ExprKind::Compare { op, lhs, rhs } => (*lhs, op, *rhs),
        condition => {
            let holds = ExprKind::Bool(true);
            let lhs = Expr {
                kind: condition,
                span,
            };
            (lhs, CmpOp::Eq, Expr { kind: holds, span })
        }
    };
    constraints.push(Constraint {
        lhs,
        op,
        rhs,
        kind,
        span,
    });
}
