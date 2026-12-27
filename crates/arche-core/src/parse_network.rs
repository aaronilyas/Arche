//! Parser for `network` declarations (`species`, `params:`, `eq:`, `rxn`, `exchange`, `require:`).
//! Input: tokens from a `Parser`; outputs: `Parsed<NetworkDecl>` and network clause predicate.

use crate::ast::{
    Ident, NetworkDecl, NetworkReqKind, NetworkRequirement, RateSpec, ReactionDecl, SpeciesDecl,
    SpeciesDef, StoichTerm,
};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::parse_clause::Body;

const NETWORK_LABELS: &[&str] = &["params", "eq", "require"];

impl Parser<'_> {
    /// Whether the cursor is at the start of a `network` body clause.
    pub fn at_network_clause(&self) -> bool {
        self.at_keyword_label(NETWORK_LABELS)
            || ((self.at_word("species") || self.at_word("rxn") || self.at_word("exchange"))
                && self.next_is(TokenKind::Ident))
    }

    /// Parses `network Name { species ...; params: ...; eq: ...; rxn ...; exchange ...; require: ...; }`.
    pub fn network_decl(&mut self) -> Parsed<NetworkDecl> {
        let start = self.bump().span;
        let name = self.ident("a network name");
        let (mut species, mut params, mut equations) = (Vec::new(), Vec::new(), Vec::new());
        let (mut reactions, mut requires) = (Vec::new(), Vec::new());
        self.body(start, Body::Network, |p| {
            if p.at_word("species") {
                p.species_clause(&mut species)?;
            } else if p.clause_keyword("params")? {
                p.params_in(&mut params, Body::Network)?;
            } else if p.clause_keyword("eq")? {
                equations.push(p.equation_in(Body::Network)?);
            } else if p.at_word("rxn") {
                reactions.push(p.reaction_clause(false)?);
            } else if p.at_word("exchange") {
                reactions.push(p.reaction_clause(true)?);
            } else if p.clause_keyword("require")? {
                p.require_clause(&mut requires)?;
            } else {
                return p.unexpected(
                    "a `species`, `params:`, `eq:`, `rxn`, `exchange`, or `require:` clause",
                );
            }
            Ok(())
        })?;
        Ok(NetworkDecl {
            name: name?,
            species,
            params,
            equations,
            reactions,
            requires,
            span: self.span_from(start),
        })
    }

    fn species_clause(&mut self, species: &mut Vec<SpeciesDecl>) -> Parsed<()> {
        self.bump();
        loop {
            let name = self.ident("a species name")?;
            let def = if self.eat(TokenKind::Assign) {
                let formula = self.formula_tokens(true)?;
                let charge = if self.eat(TokenKind::LBracket) {
                    let key = self.ident("`charge`")?;
                    if key.name != "charge" {
                        return self.fail(format!("unknown species attribute `{}`", key.name), key.span);
                    }
                    self.expect(TokenKind::Assign, "`=` after `charge`")?;
                    let (q, _) = self.signed_i32("an integer charge")?;
                    self.eat(TokenKind::Comma);
                    self.expect(TokenKind::RBracket, "`]` after species charge")?;
                    q
                } else {
                    0
                };
                SpeciesDef::Formula { formula, charge }
            } else if self.eat(TokenKind::Colon) {
                SpeciesDef::MoleculeRef(self.ident("a molecule name")?)
            } else {
                SpeciesDef::Abstract
            };
            let span = self.span_from(name.span);
            species.push(SpeciesDecl { name, def, span });
            if !self.eat(TokenKind::Comma) || self.at(TokenKind::Semi) || self.at_body_end() {
                break;
            }
        }
        self.end_clause(Body::Network, "`,` or `;` after species")
    }

    fn reaction_clause(&mut self, is_exchange: bool) -> Parsed<ReactionDecl> {
        let start = self.bump().span;
        let name = self.ident("a reaction name")?;
        self.expect(TokenKind::Colon, "`:` after reaction name")?;
        let reactants = if self.at(TokenKind::Arrow) || self.at(TokenKind::BiArrow) {
            Vec::new()
        } else {
            self.stoich_side()?
        };
        let reversible = if self.eat(TokenKind::Arrow) {
            false
        } else if self.eat(TokenKind::BiArrow) {
            true
        } else {
            return self.unexpected("`->` or `<->`");
        };
        let products = if self.at(TokenKind::LBracket) || self.at(TokenKind::Semi) || self.at_body_end() {
            Vec::new()
        } else {
            self.stoich_side()?
        };
        let rates = if self.at(TokenKind::LBracket) { Some(self.rate_spec()?) } else { None };
        let span = self.span_from(start);
        self.end_clause(Body::Network, "`;` after reaction")?;
        Ok(ReactionDecl { name, is_exchange, reversible, reactants, products, rates, span })
    }

    fn stoich_side(&mut self) -> Parsed<Vec<StoichTerm>> {
        let mut terms = vec![self.stoich_term()?];
        while self.eat(TokenKind::Plus) {
            terms.push(self.stoich_term()?);
        }
        Ok(terms)
    }

    fn stoich_term(&mut self) -> Parsed<StoichTerm> {
        let start = self.peek().span;
        let (coeff_num, coeff_den) = if self.at(TokenKind::Number) {
            let (num, _) = self.unsigned_u64("a stoichiometric coefficient")?;
            let den = if self.eat(TokenKind::Slash) { self.unsigned_u64("a denominator")?.0 } else { 1 };
            (num, den)
        } else {
            (1, 1)
        };
        let species = self.ident("a species name")?;
        Ok(StoichTerm { coeff_num, coeff_den, span: start.to(species.span), species })
    }

    fn rate_spec(&mut self) -> Parsed<RateSpec> {
        let start = self.bump().span;
        let (mut kf, mut kr) = (None, None);
        while !self.at(TokenKind::RBracket) && !self.at_body_end() {
            let key = self.ident("`kf` or `kr`")?;
            self.expect(TokenKind::Assign, "`=` after rate key")?;
            let expr = self.expression()?;
            let entry_span = key.span.to(expr.span);
            match key.name.as_str() {
                "kf" if kf.is_none() => kf = Some((expr, entry_span)),
                "kr" if kr.is_none() => kr = Some((expr, entry_span)),
                "kf" | "kr" => return self.fail(format!("duplicate `{}` rate", key.name), key.span),
                _ => return self.fail(format!("unknown rate key `{}`", key.name), key.span),
            }
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RBracket, "`,` or `]` after rate specification")?;
        Ok(RateSpec { kf, kr, span: self.span_from(start) })
    }

    fn require_clause(&mut self, requires: &mut Vec<NetworkRequirement>) -> Parsed<()> {
        loop {
            let ident: Ident = self.ident("`element_balance`, `charge_balance`, or `detailed_balance`")?;
            let kind = match ident.name.as_str() {
                "element_balance" => NetworkReqKind::ElementBalance,
                "charge_balance" => NetworkReqKind::ChargeBalance,
                "detailed_balance" => NetworkReqKind::DetailedBalance,
                _ => {
                    return self.fail(
                        format!(
                            "unknown network requirement `{}`; expected `element_balance`, `charge_balance`, or `detailed_balance`",
                            ident.name
                        ),
                        ident.span,
                    );
                }
            };
            requires.push(NetworkRequirement { kind, span: ident.span });
            if !self.eat(TokenKind::Comma) || self.at(TokenKind::Semi) || self.at_body_end() {
                break;
            }
        }
        self.end_clause(Body::Network, "`,` or `;` after require clause")
    }
}
