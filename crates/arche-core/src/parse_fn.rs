//! Parsing of `import` and `fn` items, blocks, and statements.
//! Input: tokens from a `Parser`; outputs: `Parsed<ImportDecl>`, `Parsed<FnDecl>`, and `Parsed<Block>`.

use crate::ast::{Block, Branches, Expr, ExprKind, FnDecl, FnParam, ImportDecl, Stmt, StmtKind};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;

impl Parser<'_> {
    /// Parses `import name ('::' name)* ';'` at the word `import`.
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

    /// Parses `fn name '(' (name ':' type),* ')' '->' type block` at the word `fn`.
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
        let body = self.block()?;
        Ok(FnDecl {
            name,
            params,
            returns,
            body,
            span: self.span_from(start),
        })
    }

    /// Parses `'{' statement* expression? '}'`.
    fn block(&mut self) -> Parsed<Block> {
        self.nested(|p| {
            let start = p.expect(TokenKind::LBrace, "`{`")?.span;
            let mut statements = Vec::new();
            let mut tail = None;
            while tail.is_none() && !p.at(TokenKind::RBrace) {
                tail = p.step(&mut statements)?.map(Box::new);
            }
            p.expect(TokenKind::RBrace, "`}`")?;
            Ok(Block {
                statements,
                tail,
                span: p.span_from(start),
            })
        })
    }

    /// Parses one statement into `statements`, or returns the expression that ends the block.
    fn step(&mut self, statements: &mut Vec<Stmt>) -> Parsed<Option<Expr>> {
        let start = self.peek().span;
        let kind = if self.at_word("let") {
            self.let_statement()?
        } else if self.at_word("for") {
            self.for_statement()?
        } else if self.at_word("return") {
            self.bump();
            let value = self.expression()?;
            self.expect(TokenKind::Semi, "an operator or `;` after `return` value")?;
            StmtKind::Return(value)
        } else if self.at_word("if") {
            return self.if_step(statements);
        } else if self.at(TokenKind::Ident) && self.next_is(TokenKind::Assign) {
            let name = self.ident("a variable name")?;
            self.bump();
            let value = self.expression()?;
            self.expect(TokenKind::Semi, "an operator or `;` after assignment")?;
            StmtKind::Assign { name, value }
        } else {
            let value = self.expression()?;
            if self.at(TokenKind::Semi) {
                let message =
                    "an expression has no effect as a statement; drop the `;` to make it \
                               the block's value, or use `let` or `return`";
                return self.fail(message, self.peek().span);
            }
            return Ok(Some(value));
        };
        let span = self.span_from(start);
        statements.push(Stmt { kind, span });
        Ok(None)
    }

    fn let_statement(&mut self) -> Parsed<StmtKind> {
        self.bump();
        let mutable = self.at_word("mut") && self.next_is(TokenKind::Ident);
        if mutable {
            self.bump();
        }
        let name = self.ident("a variable name")?;
        let ty = match self.eat(TokenKind::Colon) {
            true => Some(self.type_expr()?),
            false => None,
        };
        self.expect(TokenKind::Assign, "`=` and the variable's value")?;
        let value = self.expression()?;
        self.expect(TokenKind::Semi, "an operator or `;` after `let`")?;
        Ok(StmtKind::Let {
            name,
            mutable,
            ty,
            value,
        })
    }

    fn for_statement(&mut self) -> Parsed<StmtKind> {
        self.bump();
        let counter = self.ident("a counter name")?;
        if !self.at_word("in") {
            return self.unexpected("`in` after counter name");
        }
        self.bump();
        let start = self.arithmetic()?;
        self.expect(TokenKind::DotDot, "`..` and the end of the range")?;
        let end = self.arithmetic()?;
        let body = self.block()?;
        Ok(StmtKind::For {
            counter,
            start,
            end,
            body,
        })
    }

    /// An `if` that ends a block and has a value is the block's value.
    fn if_step(&mut self, statements: &mut Vec<Stmt>) -> Parsed<Option<Expr>> {
        let start = self.peek().span;
        let branches = Box::new(self.branches()?);
        let span = self.span_from(start);
        if has_value(&branches) && self.at(TokenKind::RBrace) {
            let kind = ExprKind::If(branches);
            return Ok(Some(Expr { kind, span }));
        }
        let kind = StmtKind::If(branches);
        statements.push(Stmt { kind, span });
        Ok(None)
    }

    /// Parses `if condition block (else (block | if ...))?` at the word `if`.
    pub fn branches(&mut self) -> Parsed<Branches> {
        self.nested(|p| {
            p.bump();
            let condition = p.expression()?;
            let then = p.block()?;
            let otherwise = if !p.at_word("else") {
                None
            } else {
                p.bump();
                Some(match p.at_word("if") {
                    true => p.else_if()?,
                    false => p.block()?,
                })
            };
            Ok(Branches {
                condition,
                then,
                otherwise,
            })
        })
    }

    /// Parses the `if` of an `else if` as the block `{ if ... }`.
    fn else_if(&mut self) -> Parsed<Block> {
        let start = self.peek().span;
        let branches = Box::new(self.branches()?);
        let span = self.span_from(start);
        let mut statements = Vec::new();
        let mut tail = None;
        if has_value(&branches) {
            let kind = ExprKind::If(branches);
            tail = Some(Box::new(Expr { kind, span }));
        } else {
            let kind = StmtKind::If(branches);
            statements.push(Stmt { kind, span });
        }
        Ok(Block {
            statements,
            tail,
            span,
        })
    }
}

fn has_value(branches: &Branches) -> bool {
    branches.blocks().any(|block| block.tail.is_some())
}
