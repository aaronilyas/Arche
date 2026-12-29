//! Item-scoped structural conformance checking for `ContractIR` against candidate `.arc` code.
//! Inputs: `&ContractIR`, candidate `&str`, `strict_names: bool`; output: `Vec<Diagnostic>` (`E0017`).

use crate::ast::{Item, Program};
use crate::ast_norm::{item_span, spec_err};
use crate::contract_ir::{
    extract_from_program, ClauseIR, ContractIR, FieldContractIR, FnContractIR, NetworkContractIR,
    SystemContractIR,
};
use crate::diagnostic::Diagnostic;
use crate::parser::parse;
use crate::span::{Position, Span};
use std::collections::{BTreeMap, BTreeSet};

/// Checks `candidate` against an extracted `ContractIR` with item-scoped ownership and binding enforcement.
pub fn check_contract(contract: &ContractIR, candidate: &str, strict_names: bool) -> Vec<Diagnostic> {
    let parsed = parse(candidate);
    let mut diags = Vec::new();
    let default_span = candidate_root_span(candidate, &parsed.program);
    if parsed.program.items.is_empty() && parsed.diagnostics.is_empty() {
        diags.push(spec_err("task", "candidate", "candidate source is empty or comments-only", default_span));
        return diags;
    }
    let actual = extract_from_program(candidate, &parsed.program);
    check_items("field", &contract.fields, &actual.fields, strict_names, default_span, &mut diags);
    check_items("system", &contract.systems, &actual.systems, strict_names, default_span, &mut diags);
    check_items("diagram", &contract.diagrams, &actual.diagrams, strict_names, default_span, &mut diags);
    check_items("fn", &contract.functions, &actual.functions, strict_names, default_span, &mut diags);
    check_items("network", &contract.networks, &actual.networks, strict_names, default_span, &mut diags);
    if let Some(target) = &contract.target_system {
        if !actual.systems.iter().any(|s| s == target) {
            diags.push(spec_err("task", target, format!("required target system `{target}` was removed"), default_span));
        }
    }
    if actual.min_params < contract.min_params {
        let msg = format!("expected at least {} `params:` block(s), found {}", contract.min_params, actual.min_params);
        diags.push(spec_err("task", "params", msg, default_span));
    }

    let has_scoped = !(contract.field_contracts.is_empty()
        && contract.system_contracts.is_empty()
        && contract.fn_contracts.is_empty()
        && contract.network_contracts.is_empty());
    if !has_scoped {
        check_legacy_flat(contract, &actual, &parsed.program, default_span, &mut diags);
        return diags;
    }
    let field_map = check_scoped_fields(
        &contract.field_contracts, &actual.field_contracts, &parsed.program, strict_names, default_span, &mut diags,
    );
    check_scoped_systems(
        &contract.system_contracts, &actual.system_contracts, &field_map, &parsed.program, strict_names, default_span, &mut diags,
    );
    check_scoped_fns(
        &contract.fn_contracts, &actual.fn_contracts, &field_map, &parsed.program, strict_names, default_span, &mut diags,
    );
    check_scoped_networks(
        &contract.network_contracts, &actual.network_contracts, &parsed.program, strict_names, default_span, &mut diags,
    );
    diags
}

fn check_scoped_fields<'a>(
    expected: &'a [FieldContractIR], actual: &'a [FieldContractIR], prog: &Program,
    strict_names: bool, fallback: Span, diags: &mut Vec<Diagnostic>,
) -> BTreeMap<&'a str, &'a str> {
    let mut used = BTreeSet::new();
    let mut field_map = BTreeMap::new();
    for req in expected {
        if let Some((i, cf)) = actual.iter().enumerate().find(|(i, f)| !used.contains(i) && f.name == req.name) {
            used.insert(i);
            field_map.insert(req.name.as_str(), cf.name.as_str());
            let sp = named_span(prog, |it| matches!(it, Item::Field(f) if f.name.name == cf.name)).unwrap_or(fallback);
            check_clauses("regime:", &req.regimes, &cf.regimes, sp, diags);
            check_clauses("assume:", &req.assumptions, &cf.assumptions, sp, diags);
        } else if !strict_names {
            if let Some((i, cf)) = actual.iter().enumerate().find(|(i, f)| {
                !used.contains(i) && clauses_satisfied(&req.regimes, &f.regimes) && clauses_satisfied(&req.assumptions, &f.assumptions)
            }) {
                used.insert(i);
                field_map.insert(req.name.as_str(), cf.name.as_str());
            } else if !actual.is_empty() {
                let msg = format!("required field `{}` clauses were removed, altered, or moved to a decoy item", req.name);
                diags.push(spec_err("task", &req.name, msg, fallback));
            }
        }
    }
    field_map
}

fn check_scoped_systems(
    expected: &[SystemContractIR], actual: &[SystemContractIR], field_map: &BTreeMap<&str, &str>,
    prog: &Program, strict_names: bool, fallback: Span, diags: &mut Vec<Diagnostic>,
) {
    let mut used = BTreeSet::new();
    for req in expected {
        let exp_field = field_map.get(req.field.as_str()).copied().unwrap_or(req.field.as_str());
        if let Some((i, cs)) = actual.iter().enumerate().find(|(i, s)| !used.contains(i) && s.name == req.name) {
            used.insert(i);
            let sp = named_span(prog, |it| matches!(it, Item::System(s) if s.name.name == cs.name)).unwrap_or(fallback);
            if cs.field != exp_field {
                let msg = format!("system `{}` must instantiate field `{exp_field}`, found `{}`", req.name, cs.field);
                diags.push(spec_err("task", &req.name, msg, sp));
            }
            if req.has_params && !cs.has_params {
                diags.push(spec_err("task", &req.name, format!("system `{}` removed required `params:`", req.name), sp));
            }
            check_clauses("eq:", &req.equations, &cs.equations, sp, diags);
        } else if !strict_names {
            if let Some((i, _)) = actual.iter().enumerate().find(|(i, s)| {
                !used.contains(i) && s.field == exp_field && (!req.has_params || s.has_params) && clauses_satisfied(&req.equations, &s.equations)
            }) {
                used.insert(i);
            } else if !actual.is_empty() {
                let msg = format!("required system `{}` (field `{exp_field}`) equations or field binding were altered or moved", req.name);
                diags.push(spec_err("task", &req.name, msg, fallback));
            }
        }
    }
}

fn check_scoped_fns(
    expected: &[FnContractIR], actual: &[FnContractIR], field_map: &BTreeMap<&str, &str>,
    prog: &Program, strict_names: bool, fallback: Span, diags: &mut Vec<Diagnostic>,
) {
    let mut used = BTreeSet::new();
    for req in expected {
        let exp_field = req.field.as_deref().map(|f| field_map.get(f).copied().unwrap_or(f));
        if let Some((i, cf)) = actual.iter().enumerate().find(|(i, f)| !used.contains(i) && f.name == req.name) {
            used.insert(i);
            let sp = named_span(prog, |it| matches!(it, Item::Function(f) if f.name.name == cf.name)).unwrap_or(fallback);
            if cf.field.as_deref() != exp_field {
                diags.push(spec_err("task", &req.name, format!("function `{}` `in Field` binding was altered", req.name), sp));
            }
            check_clauses("requires:", &req.preconditions, &cf.preconditions, sp, diags);
            check_clauses("assume:", &req.assumptions, &cf.assumptions, sp, diags);
            check_clauses("ensures:", &req.postconditions, &cf.postconditions, sp, diags);
        } else if !strict_names {
            if let Some((i, _)) = actual.iter().enumerate().find(|(i, f)| {
                !used.contains(i)
                    && f.field.as_deref() == exp_field
                    && clauses_satisfied(&req.preconditions, &f.preconditions)
                    && clauses_satisfied(&req.assumptions, &f.assumptions)
                    && clauses_satisfied(&req.postconditions, &f.postconditions)
            }) {
                used.insert(i);
            } else if !actual.is_empty() {
                diags.push(spec_err("task", &req.name, format!("required function `{}` contract clauses were altered or moved", req.name), fallback));
            }
        }
    }
}

fn check_scoped_networks(
    expected: &[NetworkContractIR], actual: &[NetworkContractIR], prog: &Program,
    strict_names: bool, fallback: Span, diags: &mut Vec<Diagnostic>,
) {
    let mut used = BTreeSet::new();
    for req in expected {
        if let Some((i, cn)) = actual.iter().enumerate().find(|(i, n)| !used.contains(i) && n.name == req.name) {
            used.insert(i);
            let sp = named_span(prog, |it| matches!(it, Item::Network(n) if n.name.name == cn.name)).unwrap_or(fallback);
            if req.has_params && !cn.has_params {
                diags.push(spec_err("task", &req.name, format!("network `{}` removed required `params:`", req.name), sp));
            }
            check_clauses("eq:", &req.equations, &cn.equations, sp, diags);
            for r in &req.requires {
                if !cn.requires.iter().any(|a| a == r) {
                    diags.push(spec_err("task", &req.name, format!("required `require: {r}` clause was removed from network `{}`", req.name), sp));
                }
            }
        } else if !strict_names {
            if let Some((i, _)) = actual.iter().enumerate().find(|(i, n)| {
                !used.contains(i) && (!req.has_params || n.has_params)
                    && clauses_satisfied(&req.equations, &n.equations)
                    && req.requires.iter().all(|r| n.requires.iter().any(|a| a == r))
            }) {
                used.insert(i);
            } else if !actual.is_empty() {
                diags.push(spec_err("task", &req.name, format!("required network `{}` equations or `require:` clauses were altered or moved", req.name), fallback));
            }
        }
    }
}

fn check_legacy_flat(contract: &ContractIR, actual: &ContractIR, prog: &Program, fallback: Span, diags: &mut Vec<Diagnostic>) {
    let f_sp = named_span(prog, |i| matches!(i, Item::Field(_))).unwrap_or(fallback);
    let s_sp = named_span(prog, |i| matches!(i, Item::System(_) | Item::Network(_))).unwrap_or(fallback);
    let fn_sp = named_span(prog, |i| matches!(i, Item::Function(_))).unwrap_or(fallback);
    check_clauses("regime:", &contract.regimes, &actual.regimes, f_sp, diags);
    check_clauses("assume:", &contract.assumptions, &actual.assumptions, f_sp, diags);
    check_clauses("requires:", &contract.preconditions, &actual.preconditions, fn_sp, diags);
    check_clauses("ensures:", &contract.postconditions, &actual.postconditions, fn_sp, diags);
    check_clauses("eq:", &contract.equations, &actual.equations, s_sp, diags);
    for req in &contract.network_requires {
        if !actual.network_requires.iter().any(|a| a == req) {
            diags.push(spec_err("task", "require:", format!("required `require: {req}` clause was removed"), s_sp));
        }
    }
}

fn check_items(kind: &str, expected: &[String], actual: &[String], strict_names: bool, span: Span, diags: &mut Vec<Diagnostic>) {
    if expected.is_empty() { return; }
    if actual.is_empty() {
        diags.push(spec_err("task", kind, format!("required `{kind}` declaration was removed"), span));
        return;
    }
    if strict_names {
        for name in expected {
            if !actual.iter().any(|a| a == name) {
                diags.push(spec_err("task", name, format!("required `{kind} {name}` was removed or renamed"), span));
            }
        }
    }
}

fn clauses_satisfied(expected: &[ClauseIR], actual: &[ClauseIR]) -> bool {
    let mut avail: BTreeMap<&str, usize> = BTreeMap::new();
    for c in actual { *avail.entry(c.normalized.as_str()).or_insert(0) += 1; }
    for req in expected {
        if let Some(cnt) = avail.get_mut(req.normalized.as_str()).filter(|c| **c > 0) { *cnt -= 1; } else { return false; }
    }
    true
}

fn check_clauses(label: &str, expected: &[ClauseIR], actual: &[ClauseIR], span: Span, diags: &mut Vec<Diagnostic>) {
    let mut avail: BTreeMap<&str, usize> = BTreeMap::new();
    for c in actual { *avail.entry(c.normalized.as_str()).or_insert(0) += 1; }
    for req in expected {
        if let Some(cnt) = avail.get_mut(req.normalized.as_str()).filter(|c| **c > 0) { *cnt -= 1; } else {
            let reason = format!("required `{label}` clause `{}` was removed, altered, or weakened", req.text);
            diags.push(spec_err("task", label, reason, span));
        }
    }
}

fn named_span(program: &Program, pred: impl Fn(&Item) -> bool) -> Option<Span> {
    program.items.iter().find(|i| pred(i)).map(item_span)
}

fn candidate_root_span(candidate: &str, program: &Program) -> Span {
    if let Some(first) = program.items.first() { return item_span(first); }
    let start = Position::START;
    let end = start.advance(candidate.get(..candidate.len().min(1)).unwrap_or_default());
    Span { start, end }
}
