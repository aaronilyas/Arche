//! Parsing of `import` and `fn` items, blocks, `if`, `match`, `while`, and `for` statements.
//! Input: tokens from a `Parser`; outputs: `Parsed<ImportDecl>`, `Parsed<FnDecl>`, and `Parsed<Block>`.

use crate::ast::{
    Block, Branches, Expr, ExprKind, FnDecl, FnParam, ForSource, ImportDecl, MatchArm, MatchExpr,
    Stmt, StmtKind,
};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

impl Parser<'_> {
    pub fn import_decl(&mut self) -> Parsed<ImportDecl> {
        let start = self.bump().span;
        let mut path = vec![self.ident("a module path such as `core::traits`")?];
        while self.eat(TokenKind::ColonColon) {
            path.push(self.ident("a module name after `::`")?);
        }
        let span = self.span_from(start);
        self.expect(TokenKind::Semi, "`::` or `;` after module name")?;
        Ok(ImportDecl { path, span })
    }

    pub fn fn_decl(&mut self) -> Parsed<FnDecl> {
        let start = self.bump().span;
        let name = self.ident("a function name")?;
        self.expect(TokenKind::LParen, "`(` after function name")?;
        let mut params = Vec::new();
        while !self.eat(TokenKind::RParen) {
            let name = self.ident("a parameter name or `)`")?;
            self.expect(TokenKind::Colon, "`:` and a type after parameter name")?;
            let ty = self.type_expr()?;
            params.push(FnParam { name, ty });
            if !self.eat(TokenKind::Comma) {
                self.expect(TokenKind::RParen, "`,` or `)` after parameter")?;
                break;
            }
        }
        self.expect(TokenKind::Arrow, "`->` and a return type")?;
        let returns = self.type_expr()?;
        let (field, mut contracts) = self.fn_header_contracts()?;
        let body = self.fn_block(&mut contracts)?;
        Ok(FnDecl {
            name,
            params,
            returns,
            field,
            contracts,
            body,
            derive: None,
            span: self.span_from(start),
        })
    }

    fn fn_block(&mut self, contracts: &mut Vec<crate::ast::Constraint>) -> Parsed<Block> {
        self.nested(|p| {
            let start = p.expect(TokenKind::LBrace, "`{`")?.span;
            p.fn_body_leading_contracts(contracts)?;
            let mut statements = Vec::new();
            let mut tail = None;
            let prev = p.struct_lit_allowed;
            p.struct_lit_allowed = true;
            while tail.is_none() && !p.at(TokenKind::RBrace) {
                match p.step(&mut statements) {
                    Ok(t) => tail = t.map(Box::new),
                    Err(e) => {
                        p.struct_lit_allowed = prev;
                        return Err(e);
                    }
                }
            }
            p.struct_lit_allowed = prev;
            p.expect(TokenKind::RBrace, "`}`")?;
            Ok(Block {
                statements,
                tail,
                span: p.span_from(start),
            })
        })
    }

    pub(crate) fn block(&mut self) -> Parsed<Block> {
        self.nested(|p| {
            let start = p.expect(TokenKind::LBrace, "`{`")?.span;
            let mut statements = Vec::new();
            let mut tail = None;
            let prev = p.struct_lit_allowed;
            p.struct_lit_allowed = true;
            while tail.is_none() && !p.at(TokenKind::RBrace) {
                match p.step(&mut statements) {
                    Ok(t) => tail = t.map(Box::new),
                    Err(e) => {
                        p.struct_lit_allowed = prev;
                        return Err(e);
                    }
                }
            }
            p.struct_lit_allowed = prev;
            p.expect(TokenKind::RBrace, "`}`")?;
            Ok(Block {
                statements,
                tail,
                span: p.span_from(start),
            })
        })
    }

    fn step(&mut self, statements: &mut Vec<Stmt>) -> Parsed<Option<Expr>> {
        let start = self.peek().span;
        let kind = if self.at_word("let") {
            self.let_statement()?
        } else if self.at_word("while") {
            self.while_statement()?
        } else if self.at_word("for") {
            self.for_statement()?
        } else if self.at_word("break") {
            self.bump();
            self.expect(TokenKind::Semi, "`;` after `break`")?;
            StmtKind::Break
        } else if self.at_word("continue") {
            self.bump();
            self.expect(TokenKind::Semi, "`;` after `continue`")?;
            StmtKind::Continue
        } else if self.at_word("return") {
            self.bump();
            let value = self.expression()?;
            self.expect(TokenKind::Semi, "an operator or `;` after `return` value")?;
            StmtKind::Return(value)
        } else if self.at_word("if") {
            return self.if_step(statements);
        } else if self.at_word("match") {
            return self.match_step(statements);
        } else {
            return self.expr_or_assign_step(start, statements);
        };
        statements.push(Stmt { kind, span: self.span_from(start) });
        Ok(None)
    }

    fn while_statement(&mut self) -> Parsed<StmtKind> {
        self.bump();
        let condition = self.without_struct_lit(Self::expression)?;
        let body = self.block()?;
        Ok(StmtKind::While { condition, body })
    }

    fn for_statement(&mut self) -> Parsed<StmtKind> {
        self.bump();
        let counter = self.ident("a counter name")?;
        if !self.at_word("in") {
            return self.unexpected("`in` after counter name");
        }
        self.bump();
        let first = self.without_struct_lit(Self::arithmetic)?;
        let source = if self.eat(TokenKind::DotDot) {
            let end = self.without_struct_lit(Self::arithmetic)?;
            ForSource::Range { start: Box::new(first), end: Box::new(end) }
        } else {
            ForSource::Iterable(Box::new(first))
        };
        let body = self.block()?;
        Ok(StmtKind::For { counter, source, body })
    }

    fn if_step(&mut self, statements: &mut Vec<Stmt>) -> Parsed<Option<Expr>> {
        let start = self.peek().span;
        let branches = Box::new(self.branches()?);
        let span = self.span_from(start);
        if has_value(&branches) && self.at(TokenKind::RBrace) {
            return Ok(Some(Expr { kind: ExprKind::If(branches), span }));
        }
        statements.push(Stmt { kind: StmtKind::If(branches), span });
        Ok(None)
    }

    fn match_step(&mut self, statements: &mut Vec<Stmt>) -> Parsed<Option<Expr>> {
        let start = self.peek().span;
        let (scrutinee, arms) = self.match_parts()?;
        let span = self.span_from(start);
        if match_has_value(&arms) && self.at(TokenKind::RBrace) {
            return Ok(Some(Expr { kind: ExprKind::Match(Box::new(MatchExpr { scrutinee, arms })), span }));
        }
        self.eat(TokenKind::Semi);
        statements.push(Stmt { kind: StmtKind::Match { scrutinee, arms }, span });
        Ok(None)
    }

    pub fn branches(&mut self) -> Parsed<Branches> {
        self.nested(|p| {
            p.bump();
            let condition = p.without_struct_lit(Self::expression)?;
            let then = p.block()?;
            let otherwise = if !p.at_word("else") {
                None
            } else {
                p.bump();
                Some(if p.at_word("if") { p.else_if()? } else { p.block()? })
            };
            Ok(Branches { condition, then, otherwise })
        })
    }

    fn else_if(&mut self) -> Parsed<Block> {
        let start = self.peek().span;
        let branches = Box::new(self.branches()?);
        let span = self.span_from(start);
        let (mut statements, mut tail) = (Vec::new(), None);
        if has_value(&branches) {
            tail = Some(Box::new(Expr { kind: ExprKind::If(branches), span }));
        } else {
            statements.push(Stmt { kind: StmtKind::If(branches), span });
        }
        Ok(Block { statements, tail, span })
    }
}

fn has_value(branches: &Branches) -> bool {
    branches.blocks().any(|block| block.tail.is_some())
}

fn match_has_value(arms: &[MatchArm]) -> bool {
    arms.iter().any(|arm| match &arm.body.kind {
        ExprKind::Block(b) => b.tail.is_some(),
        _ => true,
    })
}
