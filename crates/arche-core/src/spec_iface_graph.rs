//! Structural interface conformance checks for `diagram` and `network` items inside a `spec`.
//! Inputs: `Context`/`&str`, `&SpecDecl`, required `DiagramDecl`/`NetworkDecl`, `&Program` (candidate); outputs: `E0017` `Diagnostic`s.

use crate::ast::{
    DiagramDecl, Expr, Item, NetworkDecl, Program, ReactionDecl, SpecDecl, SpeciesDef, StoichTerm,
    UnitExpr,
};
use crate::ast_norm::{net_req_name, norm_equation, norm_expr, spec_err};
use crate::declarations::unit_dimension;
use crate::diagnostic::Diagnostic;
use crate::dimension_tags::named_dimension;
use crate::params::bind_params;
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::spec_iface::check_required_params;
use crate::type_table::TypeTable;
use crate::units::Dimension;
use std::collections::BTreeSet;

pub(crate) fn check_spec_diagram(
    source: &str,
    spec: &SpecDecl,
    req: &DiagramDecl,
    cand_prog: &Program,
    fallback: Span,
    diags: &mut Vec<Diagnostic>,
) {
    let Some(cand) = cand_prog.items.iter().find_map(|i| match i {
        Item::Diagram(d) if d.name.name == req.name.name => Some(d),
        _ => None,
    }) else {
        let msg = format!("missing required diagram `{}`", req.name.name);
        diags.push(spec_err(&spec.name.name, &req.name.name, msg, fallback).with_related(req.span));
        return;
    };
    let (sname, dname) = (&spec.name.name, &req.name.name);
    for rn in &req.nodes {
        let Some(cn) = cand.nodes.iter().find(|cn| cn.name.name == rn.name.name) else {
            let msg = format!("diagram missing required node `{}`", rn.name.name);
            diags.push(spec_err(sname, dname, msg, cand.name.span).with_related(rn.span));
            continue;
        };
        for rt in &rn.traits {
            if !cn.traits.iter().any(|ct| ct.name == rt.name) {
                let msg = format!("diagram node `{}` missing required trait `{}`", rn.name.name, rt.name);
                diags.push(spec_err(sname, dname, msg, cn.name.span).with_related(rt.span));
            }
        }
        for rp in &rn.ports {
            let Some(cp) = cn.ports.iter().find(|cp| cp.name.name == rp.name.name) else {
                let msg = format!("diagram node `{}` missing required port `{}`", rn.name.name, rp.name.name);
                diags.push(spec_err(sname, dname, msg, cn.name.span).with_related(rp.span));
                continue;
            };
            if cp.direction != rp.direction
                || (rp.required && !cp.required)
                || !port_tags_match(source, &rp.tag, &cp.tag)
            {
                let msg = format!("diagram node `{}` port `{}` does not match spec", rn.name.name, rp.name.name);
                diags.push(spec_err(sname, dname, msg, cp.span).with_related(rp.span));
            }
        }
    }
    for rw in &req.wires {
        let rsrc: Vec<(&str, &str)> = rw.sources.iter().map(|p| (p.node.name.as_str(), p.port.name.as_str())).collect();
        let rdst: Vec<(&str, &str)> = rw.targets.iter().map(|p| (p.node.name.as_str(), p.port.name.as_str())).collect();
        let ok = cand.wires.iter().any(|cw| {
            cw.sources.iter().map(|p| (p.node.name.as_str(), p.port.name.as_str())).eq(rsrc.iter().copied())
                && cw.targets.iter().map(|p| (p.node.name.as_str(), p.port.name.as_str())).eq(rdst.iter().copied())
        });
        if !ok {
            diags.push(spec_err(sname, dname, "diagram missing required wire", cand.span).with_related(rw.span));
        }
    }
}

fn port_tags_match(source: &str, a: &UnitExpr, b: &UnitExpr) -> bool {
    let dim_of = |tag: &UnitExpr| -> Option<Dimension> {
        let named = match tag.factors.as_slice() {
            [f] if f.exponent == 1 && f.den == 1 => named_dimension(&f.symbol.name),
            _ => None,
        };
        named.or_else(|| unit_dimension(source, tag, &mut Vec::new()))
    };
    match (dim_of(a), dim_of(b)) {
        (Some(da), Some(db)) => da == db,
        _ => a.span.slice(source).trim() == b.span.slice(source).trim(),
    }
}

pub(crate) fn check_spec_network(
    context: Context,
    spec: &SpecDecl,
    req: &NetworkDecl,
    cand_prog: &Program,
    fallback: Span,
    diags: &mut Vec<Diagnostic>,
) {
    let Some(cand) = cand_prog.items.iter().find_map(|i| match i {
        Item::Network(n) if n.name.name == req.name.name => Some(n),
        _ => None,
    }) else {
        let msg = format!("missing required network `{}`", req.name.name);
        diags.push(spec_err(&spec.name.name, &req.name.name, msg, fallback).with_related(req.span));
        return;
    };
    let (sname, nname) = (&spec.name.name, &req.name.name);
    for rs in &req.species {
        match cand.species.iter().find(|cs| cs.name.name == rs.name.name) {
            None => {
                let msg = format!("network missing required species `{}`", rs.name.name);
                diags.push(spec_err(sname, nname, msg, cand.name.span).with_related(rs.span));
            }
            Some(cs) if !species_def_matches(&rs.def, &cs.def) => {
                let msg = format!("species `{}` formula/charge does not match spec", rs.name.name);
                diags.push(spec_err(sname, nname, msg, cs.span).with_related(rs.span));
            }
            _ => {}
        }
    }
    let mut scope = Scope { complete: true, ..Scope::default() };
    let mut local_types = TypeTable::default();
    bind_params(context, &cand.params, &mut scope, &mut local_types, &mut Vec::new());
    check_required_params(context, sname, nname, "network", &req.params, &cand.params, &scope, cand.name.span, diags);
    for rr in &req.reactions {
        match cand.reactions.iter().find(|cr| cr.name.name == rr.name.name) {
            None => {
                let msg = format!("network missing required reaction `{}`", rr.name.name);
                diags.push(spec_err(sname, nname, msg, cand.name.span).with_related(rr.span));
            }
            Some(cr) if !reactions_match(context.source, rr, cr) => {
                let msg = format!("reaction `{}` stoichiometry or rate altered from spec", rr.name.name);
                diags.push(spec_err(sname, nname, msg, cr.span).with_related(rr.span));
            }
            _ => {}
        }
    }
    for rr in &req.requires {
        if !cand.requires.iter().any(|cr| cr.kind == rr.kind) {
            let msg = format!("network missing required `require: {}`", net_req_name(rr.kind));
            diags.push(spec_err(sname, nname, msg, cand.name.span).with_related(rr.span));
        }
    }
    let cand_eqs: BTreeSet<String> =
        cand.equations.iter().map(|e| norm_equation(context.source, e)).collect();
    for eq in &req.equations {
        if !cand_eqs.contains(&norm_equation(context.source, eq)) {
            let msg = format!("required network equation `{}` was removed or altered", eq.span.slice(context.source).trim());
            diags.push(spec_err(sname, nname, msg, cand.span).with_related(eq.span));
        }
    }
}

fn species_def_matches(req: &SpeciesDef, cand: &SpeciesDef) -> bool {
    match (req, cand) {
        (SpeciesDef::Abstract, _) => true,
        (SpeciesDef::Formula { formula: rf, charge: rc }, SpeciesDef::Formula { formula: cf, charge: cc }) => {
            rf.raw.trim() == cf.raw.trim() && rc == cc
        }
        (SpeciesDef::MoleculeRef(rm), SpeciesDef::MoleculeRef(cm)) => rm.name == cm.name,
        _ => false,
    }
}

fn norm_side(terms: &[StoichTerm]) -> Vec<(&str, u64, u64)> {
    let mut out: Vec<(&str, u64, u64)> = terms.iter().map(|t| (t.species.name.as_str(), t.coeff_num, t.coeff_den)).collect();
    out.sort_unstable();
    out
}

fn reactions_match(source: &str, req: &ReactionDecl, cand: &ReactionDecl) -> bool {
    if req.is_exchange != cand.is_exchange
        || req.reversible != cand.reversible
        || norm_side(&req.reactants) != norm_side(&cand.reactants)
        || norm_side(&req.products) != norm_side(&cand.products)
    {
        return false;
    }
    if let Some(rr) = &req.rates {
        let Some(cr) = &cand.rates else { return false };
        let rate_ok = |r: &Option<(Expr, Span)>, c: &Option<(Expr, Span)>| match r {
            None => true,
            Some((re, _)) => c.as_ref().is_some_and(|(ce, _)| norm_expr(source, re) == norm_expr(source, ce)),
        };
        if !rate_ok(&rr.kf, &cr.kf) || !rate_ok(&rr.kr, &cr.kr) {
            return false;
        }
    }
    true
}
