//! Recursive-descent parsing of `implements Spec;` and `spec Name { ... }` blocks and clauses.
//! Input: tokens from a `Parser`; outputs: `Parsed<ImplementsDecl>` and `Parsed<SpecDecl>`.

use crate::ast::{
    ConstraintKind, DiagramDecl, FieldDecl, FnParam, ImplementsDecl, NetworkDecl, SpecDecl,
    SpecFnDecl, SpecSystemDecl,
};
use crate::cursor::{Parsed, Parser, Reported};
use crate::lexer::TokenKind;
use crate::parse_clause::Body;

const SPEC_LABELS: &[&str] = &["invariant", "regime", "assume", "conservation", "property"];

impl Parser<'_> {
    /// Parses `implements SpecName;`.
    pub fn implements_decl(&mut self) -> Parsed<ImplementsDecl> {
        let start = self.bump().span;
        let spec = self.ident("a spec name after `implements`")?;
        let span = self.span_from(start);
        self.expect(TokenKind::Semi, "`;` after spec name")?;
        Ok(ImplementsDecl { spec, span })
    }

    /// Parses `spec Name { ... }` with nested interfaces, laws, conservation rules, and `property:`/`forall` domains.
    pub fn spec_decl(&mut self) -> Parsed<SpecDecl> {
        let start = self.bump().span;
        let name = self.ident("a spec name")?;
        let open = self.expect(TokenKind::LBrace, "`{` after spec name")?.span;
        let mut decl = SpecDecl {
            name,
            functions: Vec::new(),
            fields: Vec::new(),
            systems: Vec::new(),
            diagrams: Vec::new(),
            networks: Vec::new(),
            laws: Vec::new(),
            conservations: Vec::new(),
            properties: Vec::new(),
            span: start,
        };
        while !self.at(TokenKind::RBrace) && !self.at(TokenKind::Eof) && !self.at_spec_outer() {
            let pos = self.position();
            if self.spec_clause(&mut decl).is_err() {
                self.skip_spec_clause(pos);
            }
        }
        if !self.eat(TokenKind::RBrace) {
            let found = self.peek();
            let msg = format!("expected `}}`, found {}", self.describe(found));
            self.report(crate::diagnostic::Diagnostic::syntax(msg, found.span).with_related(open));
        }
        decl.span = self.span_from(start);
        Ok(decl)
    }

    fn spec_clause(&mut self, decl: &mut SpecDecl) -> Parsed<()> {
        match self.peek().kind {
            TokenKind::Field => decl.fields.push(self.spec_field_decl()?),
            TokenKind::System => decl.systems.push(self.spec_system_decl()?),
            TokenKind::Diagram => decl.diagrams.push(self.spec_diagram_decl()?),
            _ if self.at_word("fn") => decl.functions.push(self.spec_fn_decl()?),
            _ if self.at_word("derive") => decl.functions.push(self.spec_derive_decl()?),
            _ if self.at_word("network") => decl.networks.push(self.spec_network_decl()?),
            _ if self.at_word("forall") => decl.properties.push(self.spec_forall_clause(None)?),
            _ if self.clause_keyword("invariant")? => {
                decl.laws.extend(self.constraints(ConstraintKind::Invariant)?);
                self.expect(TokenKind::Semi, "`;` after `invariant:` clause")?;
            }
            _ if self.clause_keyword("regime")? => {
                decl.laws.extend(self.constraints(ConstraintKind::Regime)?);
                self.expect(TokenKind::Semi, "`;` after `regime:` clause")?;
            }
            _ if self.clause_keyword("assume")? => {
                decl.laws.extend(self.constraints(ConstraintKind::Assumption)?);
                self.expect(TokenKind::Semi, "`;` after `assume:` clause")?;
            }
            _ if self.clause_keyword("conservation")? => {
                decl.conservations.push(self.spec_conservation_clause()?);
            }
            _ if self.clause_keyword("property")? => {
                decl.properties.push(self.spec_property_clause()?);
            }
            _ => {
                return self.unexpected(
                    "`fn`, `field`, `system`, `diagram`, `network`, `invariant:`, `regime:`, \
                     `assume:`, `conservation:`, `property:`, or `forall`",
                );
            }
        }
        Ok(())
    }

    fn spec_fn_decl(&mut self) -> Parsed<SpecFnDecl> {
        let start = self.bump().span;
        let name = self.ident("a function name")?;
        self.expect(TokenKind::LParen, "`(` after function name")?;
        let mut params = Vec::new();
        while !self.eat(TokenKind::RParen) {
            let pname = self.ident("a parameter name or `)`")?;
            self.expect(TokenKind::Colon, "`:` and a type after parameter name")?;
            let ty = self.type_expr()?;
            params.push(FnParam { name: pname, ty });
            if !self.eat(TokenKind::Comma) {
                self.expect(TokenKind::RParen, "`,` or `)` after parameter")?;
                break;
            }
        }
        self.expect(TokenKind::Arrow, "`->` and a return type")?;
        let returns = self.type_expr()?;
        let (field, contracts) = self.fn_header_contracts()?;
        let ended_semi = !contracts.is_empty()
            && self.previous().is_some_and(|t| t.kind == TokenKind::Semi);
        if ended_semi {
            self.eat(TokenKind::Semi);
        } else {
            self.expect(TokenKind::Semi, "`;` after spec function signature")?;
        }
        Ok(SpecFnDecl {
            name,
            params,
            returns,
            field,
            contracts,
            is_derive: false,
            span: self.span_from(start),
        })
    }

    fn spec_field_decl(&mut self) -> Parsed<FieldDecl> {
        let start = self.bump().span;
        let name = self.ident("a field name")?;
        let traits = if self.eat(TokenKind::Colon) {
            self.trait_list(Self::ident)?
        } else {
            Vec::new()
        };
        if self.eat(TokenKind::Semi) {
            return Ok(FieldDecl {
                name,
                traits,
                quantities: Vec::new(),
                regimes: Vec::new(),
                span: self.span_from(start),
            });
        }
        let mut quantities = Vec::new();
        let mut regimes = Vec::new();
        self.body(start, Body::Quantities, |p| {
            if p.clause_keyword("regime")? {
                regimes.extend(p.constraints(ConstraintKind::Regime)?);
                p.end_clause(Body::Quantities, "`&&` or `;` after regime")?;
            } else if p.clause_keyword("assume")? {
                regimes.extend(p.constraints(ConstraintKind::Assumption)?);
                p.end_clause(Body::Quantities, "`&&` or `;` after assume")?;
            } else {
                quantities.push(p.quantity()?);
            }
            Ok(())
        })?;
        self.eat(TokenKind::Semi);
        Ok(FieldDecl { name, traits, quantities, regimes, span: self.span_from(start) })
    }

    fn spec_system_decl(&mut self) -> Parsed<SpecSystemDecl> {
        let start = self.bump().span;
        let name = self.ident("a system name")?;
        let field = if self.eat(TokenKind::Colon) {
            Some(self.ident("a field name")?)
        } else {
            None
        };
        if self.eat(TokenKind::Semi) {
            return Ok(SpecSystemDecl {
                name,
                field,
                params: Vec::new(),
                equations: Vec::new(),
                span: self.span_from(start),
            });
        }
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
        self.eat(TokenKind::Semi);
        Ok(SpecSystemDecl { name, field, params, equations, span: self.span_from(start) })
    }

    fn spec_diagram_decl(&mut self) -> Parsed<DiagramDecl> {
        if self.peek_at(2).kind == TokenKind::Semi {
            let start = self.bump().span;
            let name = self.diagram_ident("a diagram name")?;
            self.bump();
            return Ok(DiagramDecl {
                name,
                nodes: Vec::new(),
                wires: Vec::new(),
                span: self.span_from(start),
            });
        }
        let diag = self.diagram_decl()?;
        self.eat(TokenKind::Semi);
        Ok(diag)
    }

    fn spec_network_decl(&mut self) -> Parsed<NetworkDecl> {
        if self.peek_at(2).kind == TokenKind::Semi {
            let start = self.bump().span;
            let name = self.ident("a network name")?;
            self.bump();
            return Ok(NetworkDecl {
                name,
                species: Vec::new(),
                params: Vec::new(),
                equations: Vec::new(),
                reactions: Vec::new(),
                requires: Vec::new(),
                span: self.span_from(start),
            });
        }
        let net = self.network_decl()?;
        self.eat(TokenKind::Semi);
        Ok(net)
    }

    fn at_spec_outer(&self) -> bool {
        if self.at(TokenKind::Trait) {
            return matches!(self.peek_at(1).kind, TokenKind::Ident | TokenKind::LBrace);
        }
        if !self.at(TokenKind::Ident) || self.peek_at(1).kind != TokenKind::Ident {
            return false;
        }
        match self.text(self.peek()) {
            "spec" | "struct" | "enum" | "molecule" => self.peek_at(2).kind == TokenKind::LBrace,
            "implements" => self.peek_at(2).kind == TokenKind::Semi,
            "import" => matches!(self.peek_at(2).kind, TokenKind::ColonColon | TokenKind::Semi),
            _ => false,
        }
    }

    fn at_spec_clause(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Field | TokenKind::System | TokenKind::Diagram)
            || self.at_word("fn")
            || self.at_word("derive")
            || self.at_word("network")
            || self.at_word("forall")
            || self.at_keyword_label(SPEC_LABELS)
    }

    fn skip_spec_clause(&mut self, start: usize) {
        let mut braces = 0usize;
        while !self.at(TokenKind::Eof) && !self.at_spec_outer() {
            if braces == 0 && self.position() > start && self.at_spec_clause() {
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
        let _ = Reported;
    }
}
