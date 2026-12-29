//! Molecular graph valence checker: IUPAC lookup, bond graph integrity, main-group Lewis/octet rules, and d/f-block UNKNOWN obligations.
//! Inputs: `&str` source, `&Program`; outputs: `BTreeMap<String, ResolvedMolecule>`, pushed `Diagnostic`s and `OracleObligation`s.

use crate::ast::{AtomDecl, CmpOp, ConstraintKind, Item, MoleculeDecl, Program};
use crate::declarations::{report_duplicates, unresolved};
use crate::diagnostic::Diagnostic;
use crate::elements::{lookup_element, parse_formula_str, total_protons, ElementInfo};
use crate::error::ArcheError;
use crate::regime::OracleObligation;
use crate::relation::{Instruction, Relation};
use crate::span::Span;
use std::collections::{BTreeMap, BTreeSet};

/// Resolved chemical composition and net charge of a top-level `molecule` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedMolecule {
    pub formula: Option<BTreeMap<String, u32>>,
    pub charge: i32,
    pub has_unknown_valence: bool,
    pub span: Span,
}

/// Checks every `molecule` declaration and returns the first definition of each molecule by name.
pub fn check_molecules(
    _source: &str,
    program: &Program,
    diagnostics: &mut Vec<Diagnostic>,
    obligations: &mut Vec<OracleObligation>,
) -> BTreeMap<String, ResolvedMolecule> {
    let mut resolved = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for item in &program.items {
        let Item::Molecule(mol) = item else { continue };
        let is_first = seen.insert(mol.name.name.as_str());
        let mut local_obligations = Vec::new();
        let info = check_one(mol, diagnostics, &mut local_obligations);
        if is_first {
            obligations.extend(local_obligations);
            resolved.insert(mol.name.name.clone(), info);
        }
    }
    resolved
}

fn check_one(
    mol: &MoleculeDecl,
    diagnostics: &mut Vec<Diagnostic>,
    obligations: &mut Vec<OracleObligation>,
) -> ResolvedMolecule {
    let default_charge = mol.charge.map_or(0, |(q, _)| q);
    if mol.formula.is_none() && mol.atoms.is_empty() {
        diagnostics.push(invalid_expr(
            &mol.name.name,
            "molecule must declare a `formula:` or at least one `atom`",
            mol.name.span,
        ));
        return ResolvedMolecule { formula: None, charge: default_charge, has_unknown_valence: false, span: mol.name.span };
    }

    let parsed_formula = mol.formula.as_ref().and_then(|spec| match parse_formula_str(&spec.raw) {
        Ok(map) => Some(map),
        Err(reason) => {
            diagnostics.push(invalid_expr(&spec.raw, &reason, spec.span));
            None
        }
    });
    if mol.atoms.is_empty() && mol.bonds.is_empty() {
        if let (Some(map), Some((q, charge_span))) = (&parsed_formula, mol.charge) {
            let protons = total_protons(map);
            if q > 0 && u64::from(q.unsigned_abs()) > protons {
                let excess = (u64::from(q.unsigned_abs()) - protons) as f64;
                let error = ArcheError::StoichiometryViolated {
                    subject: mol.name.name.clone(),
                    violation: "valence_violation".to_owned(),
                    reason: format!("ionic charge +{q} exceeds total nuclear charge +{protons}"),
                    imbalance: excess.max(1.0),
                };
                diagnostics.push(Diagnostic::new(error, charge_span).with_related(mol.name.span));
            }
        }
        return ResolvedMolecule { formula: parsed_formula, charge: default_charge, has_unknown_valence: false, span: mol.name.span };
    }

    let (graph_formula, graph_charge, all_known, has_unknown) =
        check_graph(mol, diagnostics, obligations);

    if all_known {
        if let (Some(spec), Some(declared)) = (&mol.formula, &parsed_formula) {
            if declared != &graph_formula {
                let error = ArcheError::StoichiometryViolated {
                    subject: mol.name.name.clone(),
                    violation: "graph_formula_mismatch".to_owned(),
                    reason: "declared `formula:` does not match atom counts in molecular graph".to_owned(),
                    imbalance: formula_l1_diff(declared, &graph_formula).max(1.0),
                };
                diagnostics.push(Diagnostic::new(error, spec.span).with_related(mol.name.span));
            }
        }
    }
    if let Some((declared_q, charge_span)) = mol.charge {
        if !mol.atoms.is_empty() && graph_charge != declared_q {
            let imbalance = (i64::from(graph_charge) - i64::from(declared_q)).unsigned_abs() as f64;
            let error = ArcheError::StoichiometryViolated {
                subject: mol.name.name.clone(),
                violation: "graph_formula_mismatch".to_owned(),
                reason: format!("declared `charge: {declared_q}` does not match sum of atom charges ({graph_charge})"),
                imbalance: imbalance.max(1.0),
            };
            diagnostics.push(Diagnostic::new(error, charge_span).with_related(mol.name.span));
        }
    }

    let formula = if !mol.atoms.is_empty() && all_known { Some(graph_formula) } else { parsed_formula };
    ResolvedMolecule {
        formula,
        charge: mol.charge.map_or(graph_charge, |(q, _)| q),
        has_unknown_valence: has_unknown,
        span: mol.name.span,
    }
}

fn check_graph(
    mol: &MoleculeDecl,
    diagnostics: &mut Vec<Diagnostic>,
    obligations: &mut Vec<OracleObligation>,
) -> (BTreeMap<String, u32>, i32, bool, bool) {
    report_duplicates("atom", mol.atoms.iter().map(|a| &a.name), diagnostics);
    let mut atom_map: BTreeMap<&str, (&AtomDecl, Option<ElementInfo>)> = BTreeMap::new();
    let mut ordered = Vec::new();
    let mut graph_formula: BTreeMap<String, u32> = BTreeMap::new();
    let (mut graph_charge, mut all_known) = (0i32, true);

    for atom in &mol.atoms {
        let elem = lookup_element(&atom.element.name);
        if elem.is_none() {
            all_known = false;
            diagnostics.push(Diagnostic::new(unresolved(&atom.element.name, "element"), atom.element.span));
        }
        if atom_map.contains_key(atom.name.name.as_str()) {
            continue;
        }
        atom_map.insert(&atom.name.name, (atom, elem));
        ordered.push((atom, elem));
        if let Some(info) = elem {
            let entry = graph_formula.entry(info.symbol.to_owned()).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        graph_charge = graph_charge.saturating_add(atom.charge);
    }

    let (mut seen_pairs, mut degree, mut first_bond): (BTreeSet<_>, BTreeMap<&str, i32>, BTreeMap<&str, Span>) =
        (BTreeSet::new(), BTreeMap::new(), BTreeMap::new());
    for bond in &mol.bonds {
        let mut valid = true;
        for end in [&bond.from, &bond.to] {
            if !atom_map.contains_key(end.name.as_str()) {
                diagnostics.push(Diagnostic::new(unresolved(&end.name, "atom"), end.span));
                valid = false;
            }
        }
        let label = format!("{}-{}", bond.from.name, bond.to.name);
        if bond.from.name == bond.to.name {
            diagnostics.push(invalid_expr(&label, "self-loop bond is not allowed", bond.span));
            valid = false;
        }
        if bond.order == 0 || bond.order > 4 {
            let msg = format!("bond order must be between 1 and 4, found {}", bond.order);
            diagnostics.push(invalid_expr(&format!("{label}:{}", bond.order), &msg, bond.span));
            valid = false;
        }
        let pair = if bond.from.name <= bond.to.name {
            (bond.from.name.as_str(), bond.to.name.as_str())
        } else {
            (bond.to.name.as_str(), bond.from.name.as_str())
        };
        if valid && !seen_pairs.insert(pair) {
            let msg = format!("duplicate bond between `{}` and `{}`", pair.0, pair.1);
            diagnostics.push(invalid_expr(&label, &msg, bond.span));
            valid = false;
        }
        if valid {
            let order = i32::try_from(bond.order).unwrap_or(0);
            for end in [bond.from.name.as_str(), bond.to.name.as_str()] {
                let d = degree.entry(end).or_insert(0);
                *d = d.saturating_add(order);
                first_bond.entry(end).or_insert(bond.span);
            }
        }
    }

    let mut has_unknown = false;
    for (atom, elem) in ordered {
        let Some(info) = elem else { continue };
        let deg = degree.get(atom.name.name.as_str()).copied().unwrap_or(0);
        if info.is_main_group {
            let bond_span = first_bond.get(atom.name.name.as_str()).copied();
            check_main_group_valence(mol, atom, info, deg, bond_span, diagnostics);
        } else {
            has_unknown = true;
            obligations.push(unknown_valence_obligation(mol, atom, info));
        }
    }
    (graph_formula, graph_charge, all_known, has_unknown)
}

fn check_main_group_valence(
    mol: &MoleculeDecl,
    atom: &AtomDecl,
    info: ElementInfo,
    deg: i32,
    incident_bond: Option<Span>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let (v0, q, r, max_shell) = (i32::from(info.valence_electrons), atom.charge, i32::from(atom.radical), i32::from(info.max_shell));
    let rel = incident_bond.unwrap_or(mol.name.span);
    let (Some(two_lp), Some(n_shell)) = (
        v0.checked_sub(q).and_then(|x| x.checked_sub(deg)).and_then(|x| x.checked_sub(r)),
        deg.checked_add(v0).and_then(|x| x.checked_sub(q)),
    ) else {
        let error = ArcheError::StoichiometryViolated {
            subject: mol.name.name.clone(),
            violation: "valence_violation".to_owned(),
            reason: format!("valence electron count overflow on atom `{}` ({})", atom.name.name, info.symbol),
            imbalance: 1.0,
        };
        diagnostics.push(Diagnostic::new(error, atom.span).with_related(rel));
        return;
    };
    let (mut issues, mut imbalance) = (Vec::new(), 0.0f64);
    if two_lp < 0 {
        issues.push(format!("insufficient valence electrons (2*lp = {two_lp} < 0)"));
        imbalance += f64::from(-two_lp);
    } else if two_lp % 2 != 0 {
        issues.push(format!("odd non-bonding electron count (2*lp = {two_lp}; declare `radical`)"));
        imbalance += 1.0;
    }
    if n_shell > max_shell {
        issues.push(format!("valence shell has {n_shell} electrons (max {max_shell} for {})", info.symbol));
        imbalance += f64::from(n_shell - max_shell);
    }
    if !issues.is_empty() {
        let error = ArcheError::StoichiometryViolated {
            subject: mol.name.name.clone(),
            violation: "valence_violation".to_owned(),
            reason: format!("atom `{}` ({}, degree {deg}, charge {q}): {}", atom.name.name, info.symbol, issues.join("; ")),
            imbalance: imbalance.max(1.0),
        };
        diagnostics.push(Diagnostic::new(error, atom.span).with_related(rel));
    }
}

fn unknown_valence_obligation(mol: &MoleculeDecl, atom: &AtomDecl, info: ElementInfo) -> OracleObligation {
    OracleObligation {
        system: mol.name.name.clone(),
        field: "chemistry".to_owned(),
        regime: format!("main-group Lewis valence rule does not cover d/f-block element `{}` on atom `{}`", info.symbol, atom.name.name),
        unknowns: vec![format!("{}.{}", mol.name.name, atom.name.name)],
        bindings: BTreeMap::new(),
        equations: Vec::new(),
        goal: Relation { lhs: vec![Instruction::Number(0.0)], op: CmpOp::Eq, rhs: vec![Instruction::Number(1.0)] },
        assumptions: Vec::new(),
        kind: ConstraintKind::StoichiometryUnknown,
        span: mol.name.span,
        regime_span: atom.span,
        function: None,
        derive_step: None,
        body_definitions: Vec::new(),
        diff_vars: BTreeMap::new(),
    }
}

fn formula_l1_diff(a: &BTreeMap<String, u32>, b: &BTreeMap<String, u32>) -> f64 {
    let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    keys.into_iter()
        .map(|k| (i64::from(a.get(k).copied().unwrap_or(0)) - i64::from(b.get(k).copied().unwrap_or(0))).unsigned_abs())
        .sum::<u64>() as f64
}

fn invalid_expr(expression: &str, reason: &str, span: Span) -> Diagnostic {
    Diagnostic::new(ArcheError::InvalidExpression { expression: expression.to_owned(), reason: reason.to_owned() }, span)
}
