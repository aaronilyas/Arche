//! Parsing of top-level `derive` declarations, `spec` `derive` signatures, and embedded `derive { ... }` blocks.
//! Input: tokens from a `Parser`; outputs: `Parsed<FnDecl>`, `Parsed<SpecFnDecl>`, and `Parsed<DeriveBody>`.

use crate::ast::{
    Block, DeriveBody, DeriveStep, DeriveStepKind, Expr, ExprKind, FnDecl, FnParam, Justification,
    LetTarget, SpecFnDecl, Stmt, StmtKind,
};
use crate::cursor::{Parsed, Parser, Reported};
use crate::diagnostic::Diagnostic;
use crate::lexer::TokenKind;
use crate::scope::collect_symbols;
use std::collections::BTreeSet;

impl Parser<'_> {
    /// Parses `derive name(params) -> Ret [in Field] [requires: ...] [assume: ...] [ensures: ...] { step ...; conclude ... }`.
    pub fn derive_decl(&mut self) -> Parsed<FnDecl> {
        let start = self.bump().span;
        let name = self.ident("a derivation name")?;
        let params = self.derive_params()?;
        self.expect(TokenKind::Arrow, "`->` and a return type")?;
        let returns = self.type_expr()?;
        let (field, mut contracts) = self.fn_header_contracts()?;
        let derive_body = self.derive_body_with_contracts(&mut contracts)?;
        let body = synthesize_derive_block(&derive_body);
        Ok(FnDecl {
            name,
            params,
            returns,
            field,
            contracts,
            body,
            derive: Some(Box::new(derive_body)),
            span: self.span_from(start),
        })
    }

    /// Parses a required `derive name(params) -> Ret ...;` signature inside a `spec` block.
    pub(crate) fn spec_derive_decl(&mut self) -> Parsed<SpecFnDecl> {
        let start = self.bump().span;
        let name = self.ident("a derivation name")?;
        let params = self.derive_params()?;
        self.expect(TokenKind::Arrow, "`->` and a return type")?;
        let returns = self.type_expr()?;
        let (field, contracts) = self.fn_header_contracts()?;
        let ended_semi = !contracts.is_empty()
            && self.previous().is_some_and(|t| t.kind == TokenKind::Semi);
        if ended_semi {
            self.eat(TokenKind::Semi);
        } else {
            self.expect(TokenKind::Semi, "`;` after spec derive signature")?;
        }
        Ok(SpecFnDecl {
            name,
            params,
            returns,
            field,
            contracts,
            is_derive: true,
            span: self.span_from(start),
        })
    }

    /// Parses an embedded `derive { step ...; conclude ... }` expression inside a `fn` body.
    pub(crate) fn derive_expr(&mut self) -> Parsed<Expr> {
        let start = self.bump().span;
        let mut forbidden = Vec::new();
        let body = self.derive_body_with_contracts(&mut forbidden)?;
        for c in forbidden {
            self.report(Diagnostic::syntax(
                "`requires:`, `assume:`, and `ensures:` clauses are only allowed on top-level `derive` declarations, not embedded `derive { ... }` expressions",
                c.span,
            ));
        }
        let span = self.span_from(start);
        self.node(ExprKind::Derive(Box::new(body)), span)
    }

    fn derive_params(&mut self) -> Parsed<Vec<FnParam>> {
        self.expect(TokenKind::LParen, "`(` after derivation name")?;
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
        Ok(params)
    }

    fn derive_body_with_contracts(
        &mut self,
        contracts: &mut Vec<crate::ast::Constraint>,
    ) -> Parsed<DeriveBody> {
        self.nested(|p| {
            let open = p.expect(TokenKind::LBrace, "`{`")?.span;
            p.fn_body_leading_contracts(contracts)?;
            let mut steps = Vec::new();
            let mut conclude: Option<(Expr, crate::span::Span)> = None;
            let prev = p.struct_lit_allowed;
            p.struct_lit_allowed = true;
            while !p.at(TokenKind::RBrace) && !p.at(TokenKind::Eof) && !p.at_item_start() {
                if p.at_word("step") {
                    match p.derive_step() {
                        Ok(step) => steps.push(step),
                        Err(Reported) => p.skip_derive_clause(),
                    }
                } else if p.at_word("conclude") {
                    let c_start = p.bump().span;
                    match p.expression() {
                        Ok(expr) => {
                            let c_span = p.span_from(c_start);
                            p.eat(TokenKind::Semi);
                            conclude = Some((expr, c_span));
                        }
                        Err(Reported) => p.skip_derive_clause(),
                    }
                } else {
                    let _: Parsed<()> = p.unexpected("`step`, `conclude`, or `}`");
                    p.skip_derive_clause();
                }
            }
            p.struct_lit_allowed = prev;
            if !p.eat(TokenKind::RBrace) {
                let found = p.peek();
                let msg = format!("expected `}}`, found {}", p.describe(found));
                p.report(crate::diagnostic::Diagnostic::syntax(msg, found.span).with_related(open));
            }
            let span = p.span_from(open);
            let Some((conclude_expr, conclude_span)) = conclude else {
                return p.fail("a `derive` block must end with `conclude <expr>`", span);
            };
            if steps.is_empty() {
                return p.fail("a `derive` block must contain at least one `step` before `conclude`", span);
            }
            Ok(DeriveBody {
                steps,
                conclude: conclude_expr,
                conclude_span,
                span,
            })
        })
    }

    fn derive_step(&mut self) -> Parsed<DeriveStep> {
        let start = self.bump().span;
        let kind = if self.eat(TokenKind::Assign) {
            let expr = self.expression()?;
            DeriveStepKind::Chain { expr }
        } else if self.at(TokenKind::Ident)
            && !self.at_word("by")
            && (self.next_is(TokenKind::Assign) || self.next_is(TokenKind::Colon))
        {
            let name = self.ident("a step binding name")?;
            let ty = if self.eat(TokenKind::Colon) {
                Some(self.type_expr()?)
            } else {
                None
            };
            self.expect(TokenKind::Assign, "`=` after step binding name")?;
            let expr = self.expression()?;
            DeriveStepKind::Bind { name, ty, expr }
        } else {
            let expr = self.expression()?;
            match expr.kind {
                ExprKind::Compare { op, lhs, rhs } => DeriveStepKind::Assert {
                    lhs: *lhs,
                    op,
                    rhs: *rhs,
                },
                _ => {
                    return self.fail(
                        "expected `step name = expr`, `step = expr`, or a comparison `step lhs == rhs`",
                        expr.span,
                    );
                }
            }
        };
        if !self.at_word("by") {
            return self.unexpected("`by:` justification after derivation step");
        }
        self.bump();
        self.expect(TokenKind::Colon, "`:` after `by`")?;
        let just_ident = self.ident("a justification such as `definition`, `algebra`, or a law name")?;
        let justification = Justification::from_ident(just_ident);
        let span = self.span_from(start);
        if !self.eat(TokenKind::Semi) && !self.at_word("step") && !self.at_word("conclude") && !self.at(TokenKind::RBrace) {
            self.expect(TokenKind::Semi, "`;` after derivation step")?;
        }
        Ok(DeriveStep {
            kind,
            justification,
            span,
        })
    }

    fn skip_derive_clause(&mut self) {
        while !self.at(TokenKind::Eof) && !self.at(TokenKind::RBrace) && !self.at_item_start() {
            if self.eat(TokenKind::Semi) {
                return;
            }
            if self.at_word("step") || self.at_word("conclude") {
                return;
            }
            self.bump();
        }
    }
}

/// Returns `Bind` step indices in `body` that contain a derivative directly or transitively.
pub(crate) fn symbolic_only_step_indices(body: &DeriveBody) -> BTreeSet<usize> {
    let mut skipped_indices = BTreeSet::new();
    let mut skipped_names: BTreeSet<&str> = BTreeSet::new();
    for (idx, step) in body.steps.iter().enumerate() {
        if let DeriveStepKind::Bind { name, expr, .. } = &step.kind {
            let mut syms = Vec::new();
            collect_symbols(expr, &mut syms);
            if expr_contains_derivative(expr) || syms.iter().any(|(n, _)| skipped_names.contains(*n)) {
                skipped_indices.insert(idx);
                skipped_names.insert(name.name.as_str());
            } else {
                skipped_names.remove(name.name.as_str());
            }
        }
    }
    skipped_indices
}

/// Synthesizes an executable `Block` from a `DeriveBody` (skipping derivative-dependent `Bind` steps).
pub(crate) fn synthesize_derive_block(body: &DeriveBody) -> Block {
    let skipped = symbolic_only_step_indices(body);
    let mut statements = Vec::new();
    for (idx, step) in body.steps.iter().enumerate() {
        if skipped.contains(&idx) {
            continue;
        }
        if let DeriveStepKind::Bind { name, ty, expr } = &step.kind {
            statements.push(Stmt {
                kind: StmtKind::Let {
                    target: LetTarget::Ident(name.clone()),
                    mutable: false,
                    ty: ty.clone(),
                    value: expr.clone(),
                },
                span: step.span,
            });
        }
    }
    Block {
        statements,
        tail: Some(Box::new(body.conclude.clone())),
        span: body.span,
    }
}

/// Whether `expr` invokes a symbolic differential operator (`ddt`, `grad`, `div`, `curl`, `laplacian`).
pub(crate) fn expr_contains_derivative(expr: &Expr) -> bool {
    let mut found = false;
    expr.walk(
        &mut |e| {
            if let ExprKind::Call { function, .. } = &e.kind {
                if matches!(
                    function.name.as_str(),
                    "ddt" | "grad" | "div" | "curl" | "laplacian"
                ) {
                    found = true;
                }
            }
        },
        &mut |_| {},
    );
    found
}
