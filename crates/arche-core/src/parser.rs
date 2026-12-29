//! Recursive-descent parser for `.arc` items and clauses, with recovery at clause and item level.
//! Input: `&str` source; output: `ParseOutcome` (`Program` of everything that parsed, plus `Vec<Diagnostic>`).

use crate::ast::{
    ConstraintKind, DiagramDecl, FieldDecl, Ident, Item, Program, SystemDecl, TraitDecl,
};
use crate::cursor::{Parsed, Parser, Reported};
use crate::diagnostic::Diagnostic;
use crate::lexer::TokenKind;
use crate::parse_clause::{Body, SYSTEM_CLAUSES};
use crate::span::Span;

/// The result of parsing: `program` is complete only if `diagnostics` is empty.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseOutcome {
    /// Items and clauses that parsed; faulty clauses and items without a usable header are omitted.
    pub program: Program,
    /// Syntax errors in source order.
    pub diagnostics: Vec<Diagnostic>,
}

/// Parses the part of `source` from byte `base` on, giving lines and columns relative to `base`.
pub(crate) fn parse_from(source: &str, base: usize) -> ParseOutcome {
    let mut parser = Parser::new(source, base);
    let program = parser.program();
    let mut diagnostics = parser.diagnostics;
    diagnostics.sort_by_key(|d| d.span.start.offset);
    ParseOutcome {
        program,
        diagnostics,
    }
}

/// Parses `.arc` source. Never fails outright: errors are collected and parsing resumes after each.
///
/// See `Parser::unit_suffix` for how far a unit extends after a number (`2 m/L` versus `2 m / L`).
pub fn parse(source: &str) -> ParseOutcome {
    parse_from(source, 0)
}

impl Parser<'_> {
    fn program(&mut self) -> Program {
        let mut items = Vec::new();
        while !self.at(TokenKind::Eof) {
            let item = match self.peek().kind {
                TokenKind::Trait => self.trait_decl().map(Item::Trait),
                TokenKind::Field => self.field_decl().map(Item::Field),
                TokenKind::System => self.system_decl().map(Item::System),
                TokenKind::Diagram => self.diagram_decl().map(Item::Diagram),
                _ if self.at_word("import") => self.import_decl().map(Item::Import),
                _ if self.at_word("fn") => self.fn_decl().map(Item::Function),
                _ if self.at_word("derive") => self.derive_decl().map(Item::Function),
                _ if self.at_word("struct") => self.struct_decl().map(Item::Struct),
                _ if self.at_word("enum") => self.enum_decl().map(Item::Enum),
                _ if self.at_word("molecule") => self.molecule_decl().map(Item::Molecule),
                _ if self.at_word("network") => self.network_decl().map(Item::Network),
                _ if self.at_word("spec") => self.spec_decl().map(Item::Spec),
                _ if self.at_word("implements") => self.implements_decl().map(Item::Implements),
                _ => self.unexpected(
                    "`import`, `trait`, `field`, `system`, `diagram`, `molecule`, `network`, \
                     `spec`, `implements`, `struct`, `enum`, `fn`, or `derive`",
                ),
            };
            match item {
                Ok(item) => items.push(item),
                // Items consume their keyword, so stopping at the next one makes progress.
                Err(Reported) => self.skip_until(Self::at_item_start),
            }
        }
        Program { items }
    }

    fn trait_decl(&mut self) -> Parsed<TraitDecl> {
        let start = self.bump().span;
        let name = self.ident("a trait name");
        let mut quantities = Vec::new();
        self.body(start, Body::Quantities, |p| {
            quantities.push(p.quantity()?);
            Ok(())
        })?;
        Ok(TraitDecl {
            name: name?,
            quantities,
            span: self.span_from(start),
        })
    }

    fn field_decl(&mut self) -> Parsed<FieldDecl> {
        let start = self.bump().span;
        let header = self.field_header();
        let mut quantities = Vec::new();
        let mut regimes = Vec::new();
        self.body(start, Body::Quantities, |p| {
            if p.clause_keyword("regime")? {
                let mut constraints = p.constraints(ConstraintKind::Regime)?;
                p.end_clause(Body::Quantities, "`&&` or `;` after regime")?;
                regimes.append(&mut constraints);
            } else if p.clause_keyword("assume")? {
                let mut constraints = p.constraints(ConstraintKind::Assumption)?;
                p.end_clause(Body::Quantities, "`&&` or `;` after assume")?;
                regimes.append(&mut constraints);
            } else {
                quantities.push(p.quantity()?);
            }
            Ok(())
        })?;
        let (name, traits) = header?;
        Ok(FieldDecl {
            name,
            traits,
            quantities,
            regimes,
            span: self.span_from(start),
        })
    }

    fn field_header(&mut self) -> Parsed<(Ident, Vec<Ident>)> {
        let name = self.ident("a field name")?;
        let mut traits = Vec::new();
        if self.eat(TokenKind::Colon) {
            traits = self.trait_list(Self::ident)?;
            if !self.at(TokenKind::LBrace) {
                let missing = self.unexpected("`+` or `{` after trait name");
                // With only the `{` missing, the trait list is still complete.
                if !self.at_label() {
                    return missing;
                }
            }
        }
        Ok((name, traits))
    }

    fn system_decl(&mut self) -> Parsed<SystemDecl> {
        let start = self.bump().span;
        let header = self.system_header();
        let mut params = Vec::new();
        let mut equations = Vec::new();
        self.body(start, Body::System, |p| {
            if p.clause_keyword("params")? {
                p.params(&mut params)
            } else if p.clause_keyword("eq")? {
                equations.push(p.equation()?);
                Ok(())
            } else {
                p.unexpected("a `params:` or `eq:` clause")
            }
        })?;
        let (name, field) = header?;
        Ok(SystemDecl {
            name,
            field,
            params,
            equations,
            span: self.span_from(start),
        })
    }

    fn system_header(&mut self) -> Parsed<(Ident, Ident)> {
        let name = self.ident("a system name")?;
        self.expect(TokenKind::Colon, "`:` and the name of the system's field")?;
        Ok((name, self.ident("a field name")?))
    }

    pub(crate) fn diagram_decl(&mut self) -> Parsed<DiagramDecl> {
        let start = self.bump().span;
        let name = self.diagram_ident("a diagram name");
        let mut nodes = Vec::new();
        let mut wires = Vec::new();
        self.body(start, Body::Diagram, |p| {
            if p.at_word("node") {
                nodes.push(p.node_clause()?);
            } else if p.at_word("wire") {
                wires.push(p.wire_clause()?);
            } else {
                return p.unexpected("a `node` or `wire` clause");
            }
            Ok(())
        })?;
        Ok(DiagramDecl {
            name: name?,
            nodes,
            wires,
            span: self.span_from(start),
        })
    }

    /// Parses `{ clause* }`, recovering after each faulty clause. Fails only if there is no body.
    /// `clause` must consume its own terminator through `end_clause`.
    pub(crate) fn body(
        &mut self,
        keyword: Span,
        body: Body,
        mut clause: impl FnMut(&mut Self) -> Parsed<()>,
    ) -> Parsed<()> {
        let header = self.span_from(keyword);
        if !self.at(TokenKind::LBrace) {
            // Silent if the header already failed at this token.
            let missing: Parsed<()> = self.unexpected("`{`");
            let clause_follows = match body {
                Body::Quantities | Body::System => self.at_label(),
                Body::Diagram => self.at_diagram_clause(),
                Body::Molecule => self.at_molecule_clause(),
                Body::Network => self.at_network_clause(),
            };
            if !clause_follows {
                self.skip_until(|p| {
                    p.at(TokenKind::LBrace) || p.at(TokenKind::Semi) || p.at_body_end()
                });
                if !self.at(TokenKind::LBrace) {
                    return missing;
                }
            }
        }
        let open = if self.at(TokenKind::LBrace) {
            self.bump().span
        } else {
            header
        };
        while !self.at_body_end() {
            let start = self.position();
            if clause(self).is_err() {
                self.skip_clause(start, body);
            }
        }
        if !self.eat(TokenKind::RBrace) {
            let found = self.peek();
            let terminated = self.previous().is_some_and(|t| {
                matches!(
                    t.kind,
                    TokenKind::Semi | TokenKind::LBrace | TokenKind::RBrace
                )
            });
            let missing = if terminated { "`}`" } else { "`;` and `}`" };
            let message = format!("expected {missing}, found {}", self.describe(found));
            self.report(Diagnostic::syntax(message, found.span).with_related(open));
        }
        Ok(())
    }

    /// Skips a faulty clause that began at token `start`: past the next `;` or nested `{...}` block, or
    /// up to the end of the body or an evident new clause.
    fn skip_clause(&mut self, start: usize, body: Body) {
        let mut braces = 0usize;
        while !self.at(TokenKind::Eof) && !self.at_item_start() {
            if braces == 0 && self.position() > start && self.at_resumable_clause(body) {
                return;
            }
            match self.peek().kind {
                TokenKind::LBrace => braces += 1,
                TokenKind::RBrace if braces == 0 => return,
                TokenKind::RBrace => {
                    braces -= 1;
                    if braces == 0 {
                        self.bump();
                        self.eat(TokenKind::Semi);
                        return;
                    }
                }
                TokenKind::Semi if braces == 0 => {
                    self.bump();
                    return;
                }
                _ => {}
            }
            self.bump();
        }
    }

    /// Whether the cursor is at the start of a clause that is safe to resume at while skipping.
    fn at_resumable_clause(&self, body: Body) -> bool {
        match body {
            Body::System => self.at_keyword_label(SYSTEM_CLAUSES),
            Body::Diagram => self.at_diagram_clause(),
            Body::Molecule => self.at_molecule_clause(),
            Body::Network => self.at_network_clause(),
            Body::Quantities => {
                self.at_keyword_label(&["regime", "assume"])
                    || (self.at_label() && self.at_line_start())
            }
        }
    }
}
