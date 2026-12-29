//! Shadowing, cross-category namespace collision, and duplicate-item detection for locked `spec` verification.
//! Inputs: `&Program` (spec), `&Program` (candidate); outputs: `E0017` `Diagnostic`s on exact candidate spans.

use crate::ast::{ConservationLaw, Constraint, Expr, Ident, Item, NetworkDecl, Program, SpecDecl};
use crate::ast_norm::spec_err;
use crate::constants;
use crate::diagnostic::Diagnostic;
use crate::scope::collect_symbols;
use crate::span::Span;
use crate::spec_shadow_walk::{check_block_shadowing, check_derive_shadowing};
use std::collections::{BTreeMap, BTreeSet};

/// Rejects candidate items that define a `spec`, duplicate or collide with spec items, or shadow
/// built-in constants referenced as constants by the spec.
pub fn check_shadowing_and_duplicates(
    spec_prog: &Program,
    cand_prog: &Program,
    spec_label: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let top_spec_items = collect_top_level_items(spec_prog);
    let top_by_name = collect_top_level_by_name(spec_prog);
    let req_cats = collect_spec_required_categories(spec_prog);
    let protected_consts = collect_protected_constants(spec_prog);
    let spec_fn_params = collect_spec_fn_params(spec_prog);

    for item in &cand_prog.items {
        if let Item::Spec(s) = item {
            let msg = format!("candidate may not declare or redefine `spec {}`", s.name.name);
            diagnostics.push(spec_err(spec_label, &s.name.name, msg, s.span));
            continue;
        }
        if let Some((cat, ident)) = item_identity(item) {
            if let Some(&spec_span) = top_spec_items.get(&(cat, ident.name.as_str())) {
                let msg = format!("candidate cannot redefine spec-declared {cat} `{}`", ident.name);
                diagnostics.push(spec_err(spec_label, &ident.name, msg, ident.span).with_related(spec_span));
            } else if let Some(&(spec_cat, spec_span)) = top_by_name.get(ident.name.as_str()) {
                let msg = format!(
                    "candidate {cat} `{}` collides with spec-declared {spec_cat} `{}`",
                    ident.name, ident.name
                );
                diagnostics.push(spec_err(spec_label, &ident.name, msg, ident.span).with_related(spec_span));
            } else if let Some(allowed_cats) = req_cats.get(ident.name.as_str()) {
                if !allowed_cats.contains(cat) {
                    let msg = format!(
                        "candidate {cat} `{}` collides with spec-required item `{}`",
                        ident.name, ident.name
                    );
                    diagnostics.push(spec_err(spec_label, &ident.name, msg, ident.span));
                }
            }
            if protected_consts.contains(ident.name.as_str()) {
                let msg = format!(
                    "candidate {cat} `{}` shadows built-in constant `{}` referenced by spec",
                    ident.name, ident.name
                );
                diagnostics.push(spec_err(spec_label, &ident.name, msg, ident.span));
            }
        }
        check_item_const_shadowing(item, &protected_consts, &spec_fn_params, spec_label, diagnostics);
    }
}

fn collect_top_level_items(prog: &Program) -> BTreeMap<(&'static str, &str), Span> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if matches!(item, Item::Spec(_) | Item::Implements(_) | Item::Import(_)) { continue; }
        if let Some((cat, ident)) = item_identity(item) {
            map.entry((cat, ident.name.as_str())).or_insert(ident.span);
        }
    }
    map
}

fn collect_top_level_by_name(prog: &Program) -> BTreeMap<&str, (&'static str, Span)> {
    let mut map = BTreeMap::new();
    for item in &prog.items {
        if matches!(item, Item::Spec(_) | Item::Implements(_) | Item::Import(_)) { continue; }
        if let Some((cat, ident)) = item_identity(item) {
            map.entry(ident.name.as_str()).or_insert((cat, ident.span));
        }
    }
    map
}

fn collect_spec_required_categories(prog: &Program) -> BTreeMap<&str, BTreeSet<&'static str>> {
    let mut map: BTreeMap<&str, BTreeSet<&'static str>> = BTreeMap::new();
    for item in &prog.items {
        let Item::Spec(s) = item else { continue };
        for f in &s.functions { map.entry(f.name.name.as_str()).or_default().insert("function"); }
        for f in &s.fields { map.entry(f.name.name.as_str()).or_default().insert("field"); }
        for sys in &s.systems { map.entry(sys.name.name.as_str()).or_default().insert("system"); }
        for d in &s.diagrams { map.entry(d.name.name.as_str()).or_default().insert("diagram"); }
        for n in &s.networks { map.entry(n.name.name.as_str()).or_default().insert("network"); }
    }
    map
}

fn item_identity(item: &Item) -> Option<(&'static str, &Ident)> {
    match item {
        Item::Trait(d) => Some(("trait", &d.name)),
        Item::Field(d) => Some(("field", &d.name)),
        Item::System(d) => Some(("system", &d.name)),
        Item::Diagram(d) => Some(("diagram", &d.name)),
        Item::Molecule(d) => Some(("molecule", &d.name)),
        Item::Network(d) => Some(("network", &d.name)),
        Item::Struct(d) => Some(("struct", &d.name)),
        Item::Enum(d) => Some(("enum", &d.name)),
        Item::Function(d) => Some(("function", &d.name)),
        Item::Spec(d) => Some(("spec", &d.name)),
        Item::Import(_) | Item::Implements(_) => None,
    }
}

fn collect_spec_fn_params(spec_prog: &Program) -> BTreeMap<&str, BTreeSet<&str>> {
    let mut out: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for item in &spec_prog.items {
        if let Item::Spec(spec) = item {
            for f in &spec.functions {
                let entry = out.entry(f.name.name.as_str()).or_default();
                for p in &f.params { entry.insert(p.name.name.as_str()); }
            }
        }
    }
    out
}

/// Collects built-in constants referenced across all top-level and `spec`-nested items where not locally shadowed.
fn collect_protected_constants(spec_prog: &Program) -> BTreeSet<String> {
    let mut protected = BTreeSet::new();
    let mut top_field_quants: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for item in &spec_prog.items {
        if let Item::Field(f) = item {
            let local: BTreeSet<&str> = f.quantities.iter().map(|q| q.name.name.as_str()).collect();
            for c in &f.regimes { scan_constraint_consts(c, &local, &mut protected); }
            top_field_quants.insert(f.name.name.as_str(), local);
        }
    }
    for item in &spec_prog.items {
        match item {
            Item::Spec(spec) => scan_spec_consts(spec, &top_field_quants, &mut protected),
            Item::Function(f) => {
                let mut local: BTreeSet<&str> = f.params.iter().map(|p| p.name.name.as_str()).collect();
                local.insert("result");
                for c in &f.contracts { scan_constraint_consts(c, &local, &mut protected); }
                if let Some(db) = &f.derive {
                    for s in &db.steps {
                        match &s.kind {
                            crate::ast::DeriveStepKind::Bind { name, expr, .. } => {
                                scan_expr_consts(expr, &local, &mut protected);
                                local.insert(name.name.as_str());
                            }
                            crate::ast::DeriveStepKind::Chain { expr } => scan_expr_consts(expr, &local, &mut protected),
                            crate::ast::DeriveStepKind::Assert { lhs, rhs, .. } => {
                                scan_expr_consts(lhs, &local, &mut protected);
                                scan_expr_consts(rhs, &local, &mut protected);
                            }
                        }
                    }
                    scan_expr_consts(&db.conclude, &local, &mut protected);
                } else {
                    f.body.walk(&mut |e| scan_expr_consts(e, &local, &mut protected), &mut |_| {});
                }
            }
            Item::System(s) => {
                let mut local: BTreeSet<&str> = s.params.iter().map(|p| p.name.name.as_str()).collect();
                if let Some(fq) = top_field_quants.get(s.field.name.as_str()) { local.extend(fq.iter().copied()); }
                for p in &s.params { if let Some(v) = &p.value { scan_expr_consts(v, &local, &mut protected); } }
                for eq in &s.equations {
                    scan_expr_consts(&eq.lhs, &local, &mut protected);
                    scan_expr_consts(&eq.rhs, &local, &mut protected);
                }
            }
            Item::Network(n) => scan_network_consts(n, &mut protected),
            _ => {}
        }
    }
    protected
}

fn scan_network_consts(n: &NetworkDecl, protected: &mut BTreeSet<String>) {
    let mut local: BTreeSet<&str> = n.params.iter().map(|p| p.name.name.as_str()).collect();
    local.extend(n.species.iter().map(|s| s.name.name.as_str()));
    for p in &n.params { if let Some(v) = &p.value { scan_expr_consts(v, &local, protected); } }
    for eq in &n.equations {
        scan_expr_consts(&eq.lhs, &local, protected);
        scan_expr_consts(&eq.rhs, &local, protected);
    }
    for r in &n.reactions {
        if let Some(rates) = &r.rates {
            if let Some((e, _)) = &rates.kf { scan_expr_consts(e, &local, protected); }
            if let Some((e, _)) = &rates.kr { scan_expr_consts(e, &local, protected); }
        }
    }
}

fn scan_spec_consts(spec: &SpecDecl, top_fields: &BTreeMap<&str, BTreeSet<&str>>, protected: &mut BTreeSet<String>) {
    let mut all_declared: BTreeSet<&str> = BTreeSet::new();
    for f in &spec.fields {
        let local: BTreeSet<&str> = f.quantities.iter().map(|q| q.name.name.as_str()).collect();
        all_declared.extend(local.iter().copied());
        for c in &f.regimes { scan_constraint_consts(c, &local, protected); }
    }
    for s in &spec.systems {
        let mut local: BTreeSet<&str> = s.params.iter().map(|p| p.name.name.as_str()).collect();
        if let Some(fid) = &s.field {
            if let Some(fq) = top_fields.get(fid.name.as_str()) { local.extend(fq.iter().copied()); }
        }
        local.extend(all_declared.iter().copied());
        for eq in &s.equations {
            scan_expr_consts(&eq.lhs, &local, protected);
            scan_expr_consts(&eq.rhs, &local, protected);
        }
        for p in &s.params { if let Some(v) = &p.value { scan_expr_consts(v, &local, protected); } }
    }
    for n in &spec.networks { scan_network_consts(n, protected); }
    for f in &spec.functions {
        let mut local: BTreeSet<&str> = f.params.iter().map(|p| p.name.name.as_str()).collect();
        local.insert("result");
        for c in &f.contracts { scan_constraint_consts(c, &local, protected); }
    }
    for law in &spec.laws { scan_constraint_consts(law, &all_declared, protected); }
    for cons in &spec.conservations {
        if let ConservationLaw::Constraint(c) = cons { scan_constraint_consts(c, &all_declared, protected); }
    }
    for prop in &spec.properties {
        let mut local = all_declared.clone();
        for b in &prop.bindings {
            scan_expr_consts(&b.lower, &local, protected);
            scan_expr_consts(&b.upper, &local, protected);
            local.insert(b.name.name.as_str());
        }
        if let Some(a) = &prop.assertion { scan_expr_consts(a, &local, protected); }
    }
}

fn scan_constraint_consts(c: &Constraint, local: &BTreeSet<&str>, out: &mut BTreeSet<String>) {
    scan_expr_consts(&c.lhs, local, out);
    scan_expr_consts(&c.rhs, local, out);
}

fn scan_expr_consts(expr: &Expr, local: &BTreeSet<&str>, out: &mut BTreeSet<String>) {
    let mut syms = Vec::new();
    collect_symbols(expr, &mut syms);
    for (name, _) in syms {
        if !local.contains(name) && constants::lookup(name).is_some() { out.insert(name.to_owned()); }
    }
}

fn check_item_const_shadowing(
    item: &Item, protected: &BTreeSet<String>, spec_fn_params: &BTreeMap<&str, BTreeSet<&str>>,
    spec_label: &str, diagnostics: &mut Vec<Diagnostic>,
) {
    if protected.is_empty() { return; }
    let mut report = |name: &str, where_in: &str, span: Span| {
        if protected.contains(name) {
            diagnostics.push(spec_err(spec_label, name, format!("{where_in} shadows built-in constant `{name}` referenced by spec"), span));
        }
    };
    match item {
        Item::Trait(t) => for q in &t.quantities { report(&q.name.name, &format!("trait `{}` quantity `{}`", t.name.name, q.name.name), q.name.span); },
        Item::Field(f) => for q in &f.quantities { report(&q.name.name, &format!("field `{}` quantity `{}`", f.name.name, q.name.name), q.name.span); },
        Item::System(s) => for p in &s.params { report(&p.name.name, &format!("system `{}` param `{}`", s.name.name, p.name.name), p.name.span); },
        Item::Network(n) => for p in &n.params { report(&p.name.name, &format!("network `{}` param `{}`", n.name.name, p.name.name), p.name.span); },
        Item::Function(f) => {
            let allowed = spec_fn_params.get(f.name.name.as_str());
            for p in &f.params {
                if !allowed.is_some_and(|set| set.contains(p.name.name.as_str())) {
                    report(&p.name.name, &format!("function `{}` parameter `{}`", f.name.name, p.name.name), p.name.span);
                }
            }
            if let Some(db) = &f.derive {
                check_derive_shadowing(db, &f.name.name, protected, spec_label, diagnostics);
            } else {
                check_block_shadowing(&f.body, &f.name.name, protected, spec_label, diagnostics);
            }
        }
        _ => {}
    }
}
