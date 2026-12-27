//! Clause parsing for item bodies: quantities, equations and parameter lists, including terminators.
//! Input: tokens from a `Parser`; outputs: `Parsed<QuantityDecl>`, `Parsed<Equation>`, `Vec<Param>` and trait lists.

use crate::ast::{Equation, Ident, Param, QuantityDecl};
use crate::cursor::{Parsed, Parser, Reported};
use crate::lexer::TokenKind;

/// Clause labels of a `system` body.
pub(crate) const SYSTEM_CLAUSES: &[&str] = &["params", "eq"];

/// Which clauses a body accepts; determines where recovery may resume.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Body {
    /// `trait` and `field`: any `name:` can start a clause.
    Quantities,
    /// `system`: only `params:` and `eq:` start a clause.
    System,
    /// `diagram`: only `node name` and `wire name` start a clause.
    Diagram,
    /// `molecule`: `formula:`, `charge:`, `atom`, and `bond`.
    Molecule,
    /// `network`: `species`, `params:`, `eq:`, `rxn`, `exchange`, and `require:`.
    Network,
}

impl Parser<'_> {
    /// Consumes `keyword ':'` at the start of a clause; `false` if the clause starts otherwise.
    pub fn clause_keyword(&mut self, keyword: &str) -> Parsed<bool> {
        let token = self.peek();
        if token.kind != TokenKind::Ident || self.text(token) != keyword {
            return Ok(false);
        }
        self.bump();
        self.expect(TokenKind::Colon, &format!("`:` after `{keyword}`"))?;
        Ok(true)
    }

    /// Consumes the `;` after a complete clause. If it is evidently just missing, reports that and
    /// succeeds, so that both this clause and the next one are kept.
    pub fn end_clause(&mut self, body: Body, expected: &str) -> Parsed<()> {
        // An unclosed body is reported as a whole by its caller.
        let unclosed = self.at_body_end() && !self.at(TokenKind::RBrace);
        if self.eat(TokenKind::Semi) || unclosed {
            return Ok(());
        }
        let evident = self.at(TokenKind::RBrace)
            || match body {
                Body::Quantities => self.at_label(),
                Body::System => self.at_keyword_label(SYSTEM_CLAUSES),
                Body::Diagram => self.at_diagram_clause(),
                Body::Molecule => self.at_molecule_clause(),
                Body::Network => self.at_network_clause(),
            };
        let result = self.unexpected(expected);
        if evident {
            return Ok(());
        }
        result
    }

    /// Parses `trait ('+' trait)*`, reading each name with `ident`.
    pub fn trait_list(
        &mut self,
        ident: impl Fn(&mut Self, &str) -> Parsed<Ident>,
    ) -> Parsed<Vec<Ident>> {
        let mut traits = vec![ident(self, "a trait name")?];
        while self.eat(TokenKind::Plus) {
            traits.push(ident(self, "a trait name")?);
        }
        Ok(traits)
    }

    pub fn quantity(&mut self) -> Parsed<QuantityDecl> {
        let name = self.ident("a quantity name")?;
        self.expect(TokenKind::Colon, "`:` and a unit after quantity name")?;
        let ty = self.type_expr()?;
        let span = name.span.to(ty.span);
        if self.at(TokenKind::Assign) {
            let message =
                "a quantity declares only a unit; give values in the `params:` of a system";
            return self.fail(message, self.peek().span);
        }
        self.end_clause(Body::Quantities, "`;` after quantity")?;
        Ok(QuantityDecl { name, ty, span })
    }

    pub fn equation(&mut self) -> Parsed<Equation> {
        self.equation_in(Body::System)
    }

    pub fn equation_in(&mut self, body: Body) -> Parsed<Equation> {
        let lhs = self.arithmetic()?;
        if self.at(TokenKind::EqEq) {
            let message = "expected `=`, found `==`; equations use a single `=`";
            return self.fail(message, self.peek().span);
        }
        self.expect(TokenKind::Assign, "`=` in equation")?;
        let rhs = self.arithmetic()?;
        self.end_clause(body, "`;` after equation")?;
        let span = lhs.span.to(rhs.span);
        Ok(Equation { lhs, rhs, span })
    }

    /// Parses `param (',' param)* ','? ';'`, keeping the good parameters when some are faulty.
    pub fn params(&mut self, params: &mut Vec<Param>) -> Parsed<()> {
        self.params_in(params, Body::System)
    }

    pub fn params_in(&mut self, params: &mut Vec<Param>, body: Body) -> Parsed<()> {
        loop {
            let param = self.param();
            match param.and_then(|param| self.end_param().map(|()| param)) {
                Ok(param) => params.push(param),
                Err(Reported) => self.skip_param(body)?,
            }
            if self.eat(TokenKind::Comma) {
                if self.at(TokenKind::Semi) || self.at(TokenKind::RBrace) {
                    break;
                }
            } else if self.at_param(0) && !self.at_body_clause(body) {
                let _: Parsed<()> = self.unexpected("`,` between parameters");
            } else {
                break;
            }
        }
        self.end_clause(body, "`,` or `;` after parameter")
    }

    /// Checks that nothing but a separator, a missing separator or the end of the clause follows.
    fn end_param(&mut self) -> Parsed<()> {
        let separated = self.at(TokenKind::Comma) || self.at(TokenKind::Semi);
        if separated || self.at_param(0) || self.at_body_end() {
            return Ok(());
        }
        self.unexpected("`,` or `;` after parameter")
    }

    fn param(&mut self) -> Parsed<Param> {
        let name = self.ident("a parameter name")?;
        let ty = match self.eat(TokenKind::Colon) {
            true => Some(self.type_expr()?),
            false => None,
        };
        let value = match self.eat(TokenKind::Assign) {
            true => Some(self.expression()?),
            false => None,
        };
        if ty.is_none() && value.is_none() {
            return self.unexpected("`: unit` or `= value` after parameter name");
        }
        Ok(Param {
            span: self.span_from(name.span),
            name,
            ty,
            value,
        })
    }

    /// Whether `name:` or `name =` starts `ahead` tokens from here.
    fn at_param(&self, ahead: usize) -> bool {
        self.peek_at(ahead).kind == TokenKind::Ident
            && matches!(
                self.peek_at(ahead + 1).kind,
                TokenKind::Colon | TokenKind::Assign
            )
    }

    fn at_body_clause(&self, body: Body) -> bool {
        match body {
            Body::System => self.at_keyword_label(SYSTEM_CLAUSES),
            Body::Network => self.at_network_clause(),
            Body::Molecule => self.at_molecule_clause(),
            Body::Diagram => self.at_diagram_clause(),
            Body::Quantities => self.at_label(),
        }
    }

    /// After a faulty parameter, skips to the `,` before the next one; fails if the clause ends first.
    fn skip_param(&mut self, body: Body) -> Parsed<()> {
        self.skip_until(|p| {
            p.at(TokenKind::Semi)
                || p.at(TokenKind::LBrace)
                || p.at_body_end()
                || p.at_body_clause(body)
                || (p.at(TokenKind::Comma) && p.at_param(1))
        });
        match self.at(TokenKind::Comma) {
            true => Ok(()),
            false => Err(Reported),
        }
    }
}
