//! Structural interface conformance checks for `field` and `system` items inside a `spec`.
//! Inputs: `Context`, `&SpecDecl`, required interface AST, `&Program` (candidate), `&BTreeMap<&str, Field>`; outputs: `E0017` `Diagnostic`s.

use crate::ast::{FieldDecl, Item, Param, Program, SpecDecl, SpecSystemDecl, SystemDecl};
use crate::ast_norm::{norm_constraint, norm_equation, norm_expr, spec_err};
use crate::declarations::Field;
use crate::diagnostic::Diagnostic;
use crate::params::bind_params;
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::type_table::TypeTable;
use crate::types::ValueType;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn check_spec_field(
    context: Context,
    spec: &SpecDecl,
    req: &FieldDecl,
    cand_prog: &Program,
    fallback: Span,
    diags: &mut Vec<Diagnostic>,
) {
    let cand = cand_prog.items.iter().find_map(|i| match i {
        Item::Field(f) if f.name.name == req.name.name => Some(f),
        _ => None,
    });
    let Some(cand) = cand else {
        let msg = format!("missing required field `{}`", req.name.name);
        diags.push(spec_err(&spec.name.name, &req.name.name, msg, fallback).with_related(req.span));
        return;
    };
    let (sname, fname) = (&spec.name.name, &req.name.name);
    for tr in &req.traits {
        if !cand.traits.iter().any(|ct| ct.name == tr.name) {
            let msg = format!("field `{fname}` missing required trait `{}`", tr.name);
            diags.push(spec_err(sname, fname, msg, cand.name.span).with_related(tr.span));
        }
    }
    let resolve = |ty| ValueType::resolve(context.source, ty, context.types, &mut Vec::new());
    for rq in &req.quantities {
        match cand.quantities.iter().find(|cq| cq.name.name == rq.name.name) {
            None => {
                let msg = format!("field `{fname}` missing required quantity `{}`", rq.name.name);
                diags.push(spec_err(sname, fname, msg, cand.name.span).with_related(rq.span));
            }
            Some(cq) if resolve(&rq.ty) != resolve(&cq.ty) => {
                let msg = format!("quantity `{}` type does not match spec", rq.name.name);
                diags.push(spec_err(sname, fname, msg, cq.ty.span).with_related(rq.ty.span));
            }
            _ => {}
        }
    }
    let req_regs: BTreeSet<String> =
        req.regimes.iter().map(|c| norm_constraint(context.source, c)).collect();
    let cand_regs: BTreeSet<String> =
        cand.regimes.iter().map(|c| norm_constraint(context.source, c)).collect();
    for rc in &req.regimes {
        if !cand_regs.contains(&norm_constraint(context.source, rc)) {
            let msg = format!(
                "required clause `{}` was removed, altered, or weakened",
                rc.span.slice(context.source).trim()
            );
            diags.push(spec_err(sname, fname, msg, cand.span).with_related(rc.span));
        }
    }
    for cc in &cand.regimes {
        if !req_regs.contains(&norm_constraint(context.source, cc)) {
            let msg = format!(
                "field `{fname}` clause `{}` alters or adds beyond spec `{sname}`",
                cc.span.slice(context.source).trim()
            );
            diags.push(spec_err(sname, fname, msg, cc.span));
        }
    }
}

pub(crate) fn check_spec_system(
    context: Context,
    spec: &SpecDecl,
    req: &SpecSystemDecl,
    cand_prog: &Program,
    fields: &BTreeMap<&str, Field>,
    fallback: Span,
    diags: &mut Vec<Diagnostic>,
) {
    let cand: Option<&SystemDecl> = cand_prog.items.iter().find_map(|i| match i {
        Item::System(s) if s.name.name == req.name.name => Some(s),
        _ => None,
    });
    let Some(cand) = cand else {
        let msg = format!("missing required system `{}`", req.name.name);
        diags.push(spec_err(&spec.name.name, &req.name.name, msg, fallback).with_related(req.span));
        return;
    };
    let (sname, sys_name) = (&spec.name.name, &req.name.name);
    if let Some(rf) = &req.field {
        if cand.field.name != rf.name {
            let msg = format!("system `{sys_name}` must instantiate field `{}`", rf.name);
            diags.push(spec_err(sname, sys_name, msg, cand.field.span).with_related(rf.span));
        }
    }
    let mut scope = fields.get(cand.field.name.as_str()).map(|f| f.scope.clone()).unwrap_or_default();
    let mut local_types = TypeTable::default();
    bind_params(context, &cand.params, &mut scope, &mut local_types, &mut Vec::new());
    check_required_params(context, sname, sys_name, "system", &req.params, &cand.params, &scope, cand.name.span, diags);
    let cand_eqs: BTreeSet<String> =
        cand.equations.iter().map(|e| norm_equation(context.source, e)).collect();
    for eq in &req.equations {
        if !cand_eqs.contains(&norm_equation(context.source, eq)) {
            let msg = format!(
                "required equation `{}` was removed, altered, or trivialized",
                eq.span.slice(context.source).trim()
            );
            diags.push(spec_err(sname, sys_name, msg, cand.span).with_related(eq.span));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_required_params(
    context: Context,
    sname: &str,
    owner: &str,
    kind: &str,
    req_params: &[Param],
    cand_params: &[Param],
    scope: &Scope,
    owner_span: Span,
    diags: &mut Vec<Diagnostic>,
) {
    let resolve = |ty| ValueType::resolve(context.source, ty, context.types, &mut Vec::new());
    for rp in req_params {
        let Some(cp) = cand_params.iter().find(|p| p.name.name == rp.name.name) else {
            let msg = format!("{kind} `{owner}` missing required param `{}`", rp.name.name);
            diags.push(spec_err(sname, owner, msg, owner_span).with_related(rp.span));
            continue;
        };
        if let Some(rt) = &rp.ty {
            let expected = resolve(rt);
            let actual = cp
                .ty
                .as_ref()
                .and_then(resolve)
                .or_else(|| scope.symbols.get(&cp.name.name).and_then(|s| s.ty.clone()));
            if expected.is_some() && actual != expected {
                let span = cp.ty.as_ref().map_or(cp.span, |t| t.span);
                let msg = format!("param `{}` type does not match spec", rp.name.name);
                diags.push(spec_err(sname, owner, msg, span).with_related(rt.span));
            }
        }
        if let Some(rv) = &rp.value {
            let matches = cp
                .value
                .as_ref()
                .is_some_and(|cv| norm_expr(context.source, rv) == norm_expr(context.source, cv));
            if !matches {
                let msg = format!("param `{}` value was altered from spec", rp.name.name);
                diags.push(spec_err(sname, owner, msg, cp.span).with_related(rp.span));
            }
        }
    }
}
