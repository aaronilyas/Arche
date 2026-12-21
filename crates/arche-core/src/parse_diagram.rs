//! Clause parsing for `diagram` bodies: nodes with typed ports, and wires between ports.
//! Input: tokens from a `Parser`; outputs: `Parsed<NodeDecl>` and `Parsed<WireDecl>`.

use crate::ast::{Ident, NodeDecl, PortDecl, PortDirection, PortRef, UnitExpr, WireDecl};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::parse_clause::Body;

/// What may follow a complete port in a port list; `*` and `/` would extend its type.
const AFTER_PORT: &str = "`*`, `/`, `,` or `)` after port type";

impl Parser<'_> {
    /// Whether the current token is the contextual keyword `word`.
    pub fn at_word(&self, word: &str) -> bool {
        self.at(TokenKind::Ident) && self.text(self.peek()) == word
    }

    /// Whether a clause evidently starts here: `node name` or `wire name`.
    ///
    /// Neither word is reserved, so `node.x`, `in node: V` and, within a line, `in node x` do not count.
    pub fn at_diagram_clause(&self) -> bool {
        (self.at_word("node") || self.at_word("wire"))
            && self.next_is(TokenKind::Ident)
            && (self.at_line_start() || !self.after_port_keyword())
    }

    /// Whether the previous token is `in`, `out` or `optional` in a port list, not the port in `a.in`.
    fn after_port_keyword(&self) -> bool {
        let keyword = self.previous().is_some_and(|t| {
            t.kind == TokenKind::Ident && matches!(self.text(t), "in" | "out" | "optional")
        });
        let after_dot = self
            .previous_at(2)
            .is_some_and(|t| t.kind == TokenKind::Dot);
        keyword && !after_dot
    }

    /// Like `ident`, but fails at an evident new clause instead of taking `node` or `wire` as the name.
    pub fn diagram_ident(&mut self, expected: &str) -> Parsed<Ident> {
        match self.at_diagram_clause() {
            true => self.unexpected(expected),
            false => self.ident(expected),
        }
    }

    /// Parses `node name (':' traits)? '(' ports ')' ';'` at the word `node`.
    pub fn node_clause(&mut self) -> Parsed<NodeDecl> {
        let start = self.bump().span;
        let name = self.diagram_ident("a node name")?;
        let mut traits = Vec::new();
        let mut before_ports = "`:` or a port list `(...)` after node name";
        if self.eat(TokenKind::Colon) {
            traits = self.trait_list(Self::diagram_ident)?;
            before_ports = "`+` or a port list `(...)` after trait name";
        }
        self.expect(TokenKind::LParen, before_ports)?;
        let ports = self.ports()?;
        let span = self.span_from(start);
        self.end_clause(Body::Diagram, "`;` after node")?;
        Ok(NodeDecl {
            name,
            traits,
            ports,
            span,
        })
    }

    /// Parses `(port (',' port)* ','?)? ')'`.
    fn ports(&mut self) -> Parsed<Vec<PortDecl>> {
        let mut ports = Vec::new();
        while !self.eat(TokenKind::RParen) {
            ports.push(self.port()?);
            if !self.eat(TokenKind::Comma) {
                self.expect(TokenKind::RParen, AFTER_PORT)?;
                break;
            }
        }
        Ok(ports)
    }

    /// Parses `optional? ('in' | 'out') name? ':' type`.
    fn port(&mut self) -> Parsed<PortDecl> {
        let start = self.peek().span;
        let required = !self.at_word("optional");
        if !required {
            self.bump();
        }
        let direction = if self.at_word("in") {
            PortDirection::Input
        } else if self.at_word("out") {
            PortDirection::Output
        } else if required {
            return self.unexpected("`)` or a port starting with `in`, `out` or `optional`");
        } else {
            return self.unexpected("`in` or `out` after `optional`");
        };
        let keyword = self.bump();
        let name = match self.at(TokenKind::Colon) {
            true => self.to_ident(keyword),
            false => self.diagram_ident("a port name or `:`")?,
        };
        self.expect(TokenKind::Colon, "`:` and a type after port name")?;
        let tag = self.port_type()?;
        Ok(PortDecl {
            name,
            direction,
            required,
            tag,
            span: self.span_from(start),
        })
    }

    /// Parses a port's type. After a lone symbol, a missing `,` or `)` is likelier than a missing `*`.
    fn port_type(&mut self) -> Parsed<UnitExpr> {
        if self.at_diagram_clause() {
            return self.unexpected("a port type");
        }
        if self.at(TokenKind::Ident) && self.next_is(TokenKind::Ident) {
            self.bump();
            return self.unexpected(AFTER_PORT);
        }
        self.unit()
    }

    /// Parses `wire ports '->' ports ';'` at the word `wire`.
    pub fn wire_clause(&mut self) -> Parsed<WireDecl> {
        let start = self.bump().span;
        let sources = self.port_refs()?;
        self.expect(TokenKind::Arrow, "`,` or `->` after source port")?;
        let targets = self.port_refs()?;
        let span = self.span_from(start);
        self.end_clause(Body::Diagram, "`,` or `;` after target port")?;
        Ok(WireDecl {
            sources,
            targets,
            span,
        })
    }

    fn port_refs(&mut self) -> Parsed<Vec<PortRef>> {
        let mut refs = vec![self.port_ref()?];
        while self.eat(TokenKind::Comma) {
            refs.push(self.port_ref()?);
        }
        Ok(refs)
    }

    fn port_ref(&mut self) -> Parsed<PortRef> {
        let node = self.diagram_ident("a port such as `R1.out`")?;
        self.expect(TokenKind::Dot, "`.` and a port name after node name")?;
        let port = self.diagram_ident("a port name")?;
        let span = node.span.to(port.span);
        Ok(PortRef { node, port, span })
    }
}
