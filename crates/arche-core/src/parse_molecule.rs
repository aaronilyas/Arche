//! Parser for `molecule` declarations (`formula:`, `charge:`, `atom`, `bond`) and shared chemistry token helpers.
//! Input: tokens from a `Parser`; outputs: `Parsed<MoleculeDecl>`, `Parsed<FormulaSpec>`, integer helpers.

use crate::ast::{AtomDecl, BondDecl, FormulaSpec, MoleculeDecl};
use crate::cursor::{Parsed, Parser};
use crate::lexer::TokenKind;
use crate::parse_clause::Body;
use crate::span::Span;

const MOLECULE_LABELS: &[&str] = &["formula", "charge"];

impl Parser<'_> {
    /// Whether the cursor is at the start of a `molecule` body clause.
    pub fn at_molecule_clause(&self) -> bool {
        self.at_keyword_label(MOLECULE_LABELS)
            || ((self.at_word("atom") || self.at_word("bond")) && self.next_is(TokenKind::Ident))
    }

    /// Parses `molecule Name { formula: ...; charge: ...; atom ...; bond ...; }`.
    pub fn molecule_decl(&mut self) -> Parsed<MoleculeDecl> {
        let start = self.bump().span;
        let name = self.ident("a molecule name");
        let (mut formula, mut charge) = (None, None);
        let (mut atoms, mut bonds) = (Vec::new(), Vec::new());
        self.body(start, Body::Molecule, |p| {
            if p.clause_keyword("formula")? {
                let spec = p.formula_tokens(false)?;
                p.end_clause(Body::Molecule, "`;` after formula")?;
                if formula.is_some() {
                    return p.fail("duplicate `formula:` clause in molecule", spec.span);
                }
                formula = Some(spec);
            } else if p.clause_keyword("charge")? {
                let (val, span) = p.signed_i32("an integer charge")?;
                p.end_clause(Body::Molecule, "`;` after charge")?;
                if charge.is_some() {
                    return p.fail("duplicate `charge:` clause in molecule", span);
                }
                charge = Some((val, span));
            } else if p.at_word("atom") {
                p.atom_clause(&mut atoms)?;
            } else if p.at_word("bond") {
                p.bond_clause(&mut bonds)?;
            } else {
                return p.unexpected("a `formula:`, `charge:`, `atom`, or `bond` clause");
            }
            Ok(())
        })?;
        Ok(MoleculeDecl {
            name: name?,
            formula,
            charge,
            atoms,
            bonds,
            span: self.span_from(start),
        })
    }

    /// Captures raw source slice of a chemical formula; in `species`, stops at `,` and `[` too.
    pub fn formula_tokens(&mut self, in_species: bool) -> Parsed<FormulaSpec> {
        let (mut first, mut last): (Option<Span>, Option<Span>) = (None, None);
        while !self.at(TokenKind::Semi) && !self.at_body_end() {
            if in_species && (self.at(TokenKind::Comma) || self.at(TokenKind::LBracket)) {
                break;
            }
            if first.is_some()
                && self.at_line_start()
                && (self.at_molecule_clause() || self.at_network_clause())
            {
                break;
            }
            let tok = self.bump();
            if first.is_none() {
                first = Some(tok.span);
            }
            last = Some(tok.span);
        }
        let (Some(start), Some(end)) = (first, last) else {
            return self.unexpected("a chemical formula");
        };
        let span = start.to(end);
        Ok(FormulaSpec { raw: self.slice(span).to_owned(), span })
    }

    fn atom_clause(&mut self, atoms: &mut Vec<AtomDecl>) -> Parsed<()> {
        self.bump();
        loop {
            atoms.push(self.atom_item()?);
            if !self.eat(TokenKind::Comma) || self.at(TokenKind::Semi) || self.at_body_end() {
                break;
            }
        }
        self.end_clause(Body::Molecule, "`,` or `;` after atom")
    }

    fn atom_item(&mut self) -> Parsed<AtomDecl> {
        let name = self.ident("an atom name")?;
        self.expect(TokenKind::Colon, "`:` and an element symbol after atom name")?;
        let element = self.ident("an element symbol")?;
        let (mut charge, mut radical) = (0i32, 0u8);
        let (mut seen_q, mut seen_r) = (false, false);
        if self.eat(TokenKind::LBracket) {
            while !self.at(TokenKind::RBracket) && !self.at_body_end() {
                let key = self.ident("`charge` or `radical`")?;
                self.expect(TokenKind::Assign, "`=` after atom attribute")?;
                match key.name.as_str() {
                    "charge" if !seen_q => {
                        charge = self.signed_i32("an integer charge")?.0;
                        seen_q = true;
                    }
                    "radical" if !seen_r => {
                        let (val, span) = self.unsigned_u64("a non-negative radical count")?;
                        radical = match u8::try_from(val) {
                            Ok(v) => v,
                            Err(_) => return self.fail("radical count out of range", span),
                        };
                        seen_r = true;
                    }
                    "charge" | "radical" => {
                        return self.fail(format!("duplicate `{}` attribute", key.name), key.span);
                    }
                    _ => return self.fail(format!("unknown atom attribute `{}`", key.name), key.span),
                }
                if !self.eat(TokenKind::Comma) {
                    break;
                }
            }
            self.expect(TokenKind::RBracket, "`,` or `]` after atom attributes")?;
        }
        Ok(AtomDecl { span: self.span_from(name.span), name, element, charge, radical })
    }

    fn bond_clause(&mut self, bonds: &mut Vec<BondDecl>) -> Parsed<()> {
        self.bump();
        loop {
            let from = self.ident("an atom name")?;
            self.expect(TokenKind::Minus, "`-` between bonded atoms")?;
            let to = self.ident("an atom name")?;
            let order = if self.eat(TokenKind::Colon) {
                let (val, span) = self.unsigned_u64("a bond order")?;
                match u32::try_from(val) {
                    Ok(v) => v,
                    Err(_) => return self.fail("bond order out of range", span),
                }
            } else {
                1
            };
            let span = self.span_from(from.span);
            bonds.push(BondDecl { from, to, order, span });
            if !self.eat(TokenKind::Comma) || self.at(TokenKind::Semi) || self.at_body_end() {
                break;
            }
        }
        self.end_clause(Body::Molecule, "`,` or `;` after bond")
    }

    pub fn signed_i32(&mut self, expected: &str) -> Parsed<(i32, Span)> {
        let start = self.peek().span;
        let neg = if self.eat(TokenKind::Minus) {
            true
        } else {
            self.eat(TokenKind::Plus);
            false
        };
        let tok = self.expect(TokenKind::Number, expected)?;
        let raw = self.text(tok);
        let span = start.to(tok.span);
        let text = if neg { format!("-{raw}") } else { raw.to_owned() };
        match text.parse::<i32>() {
            Ok(v) => Ok((v, span)),
            Err(_) => self.fail(format!("expected {expected}, found `{text}`"), span),
        }
    }

    pub fn unsigned_u64(&mut self, expected: &str) -> Parsed<(u64, Span)> {
        let tok = self.expect(TokenKind::Number, expected)?;
        let raw = self.text(tok);
        match raw.parse::<u64>() {
            Ok(v) => Ok((v, tok.span)),
            Err(_) => self.fail(format!("expected {expected}, found `{raw}`"), tok.span),
        }
    }
}
