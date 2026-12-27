//! Exact elemental and ionic charge conservation checks for internal reactions and `require:` clauses.
//! Inputs: `&NetworkDecl`, `&ReactionDecl`, `&[ResolvedSpecies]`, stoichiometry `&[Rat]`; outputs: pushed `Diagnostic`s.

use crate::ast::{NetworkDecl, NetworkReqKind, ReactionDecl};
use crate::chem_network::{invalid_expr, ResolvedSpecies};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::rational::Rat;
use std::collections::BTreeSet;

/// Checks exact elemental and ionic charge conservation for one internal reaction.
pub(crate) fn check_element_and_charge(
    net: &NetworkDecl,
    rxn: &ReactionDecl,
    species: &[ResolvedSpecies],
    alpha: &[Rat],
    beta: &[Rat],
    nu: &[Rat],
    diagnostics: &mut Vec<Diagnostic>,
) {
    let participants: Vec<usize> = (0..species.len())
        .filter(|&i| !alpha[i].is_zero() || !beta[i].is_zero())
        .collect();
    if participants.is_empty() {
        return;
    }
    let with_formula = participants.iter().filter(|&&i| species[i].formula.is_some()).count();
    if with_formula == 0 {
        return;
    }
    if with_formula < participants.len() {
        let error = ArcheError::StoichiometryViolated {
            subject: rxn.name.name.clone(),
            violation: "incomplete_composition".to_owned(),
            reason: "reaction mixes species with chemical formulas and abstract species".to_owned(),
            imbalance: 1.0,
        };
        diagnostics.push(Diagnostic::new(error, rxn.span).with_related(net.name.span));
        return;
    }

    check_elements(net, rxn, species, &participants, nu, diagnostics);
    check_charge(net, rxn, species, &participants, nu, diagnostics);
}

fn check_elements(
    net: &NetworkDecl,
    rxn: &ReactionDecl,
    species: &[ResolvedSpecies],
    participants: &[usize],
    nu: &[Rat],
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut elements: BTreeSet<&str> = BTreeSet::new();
    for &i in participants {
        if let Some(formula) = &species[i].formula {
            elements.extend(formula.keys().map(String::as_str));
        }
    }
    let mut bad_elems = Vec::new();
    let mut elem_imbalance = Rat::ZERO;
    for elem in elements {
        let mut delta = Rat::ZERO;
        for &i in participants {
            let count = species[i].formula.as_ref().and_then(|f| f.get(elem)).copied().unwrap_or(0);
            if count == 0 {
                continue;
            }
            let Some(sum) = Rat::from_int(i128::from(count))
                .checked_mul(nu[i])
                .and_then(|t| delta.checked_add(t))
            else {
                diagnostics.push(invalid_expr(&rxn.name.name, "element balance overflow", rxn.span));
                return;
            };
            delta = sum;
        }
        if !delta.is_zero() {
            bad_elems.push(format!("{elem}: {delta}"));
            if let Some(abs) = delta.abs().and_then(|a| elem_imbalance.checked_add(a)) {
                elem_imbalance = abs;
            }
        }
    }
    if !bad_elems.is_empty() {
        let error = ArcheError::StoichiometryViolated {
            subject: rxn.name.name.clone(),
            violation: "element_imbalance".to_owned(),
            reason: format!("unbalanced elements ({})", bad_elems.join(", ")),
            imbalance: elem_imbalance.to_f64().max(1e-9),
        };
        diagnostics.push(Diagnostic::new(error, rxn.span).with_related(net.name.span));
    }
}

fn check_charge(
    net: &NetworkDecl,
    rxn: &ReactionDecl,
    species: &[ResolvedSpecies],
    participants: &[usize],
    nu: &[Rat],
    diagnostics: &mut Vec<Diagnostic>,
) {
    let mut delta_q = Rat::ZERO;
    for &i in participants {
        let q = species[i].charge.unwrap_or(0);
        if q == 0 {
            continue;
        }
        let Some(sum) = Rat::from_int(i128::from(q))
            .checked_mul(nu[i])
            .and_then(|t| delta_q.checked_add(t))
        else {
            diagnostics.push(invalid_expr(&rxn.name.name, "charge balance overflow", rxn.span));
            return;
        };
        delta_q = sum;
    }
    if !delta_q.is_zero() {
        let imbalance = delta_q.abs().map_or(1.0, Rat::to_f64).max(1e-9);
        let error = ArcheError::StoichiometryViolated {
            subject: rxn.name.name.clone(),
            violation: "charge_imbalance".to_owned(),
            reason: format!("unbalanced ionic charge (net delta_q = {delta_q})"),
            imbalance,
        };
        diagnostics.push(Diagnostic::new(error, rxn.span).with_related(net.name.span));
    }
}

/// Enforces `require: element_balance;` and `require: charge_balance;` against abstract species.
pub(crate) fn check_balance_requirements(
    net: &NetworkDecl,
    species: &[ResolvedSpecies],
    diagnostics: &mut Vec<Diagnostic>,
) {
    for req in &net.requires {
        match req.kind {
            NetworkReqKind::ElementBalance => {
                for sp in species.iter().filter(|s| s.formula.is_none()) {
                    let error = ArcheError::StoichiometryViolated {
                        subject: net.name.name.clone(),
                        violation: "incomplete_composition".to_owned(),
                        reason: format!(
                            "`require: element_balance` requires every species to declare a chemical formula, but `{}` is abstract",
                            sp.name
                        ),
                        imbalance: 1.0,
                    };
                    diagnostics.push(Diagnostic::new(error, req.span).with_related(sp.span));
                }
            }
            NetworkReqKind::ChargeBalance => {
                for sp in species.iter().filter(|s| s.charge.is_none()) {
                    let error = ArcheError::StoichiometryViolated {
                        subject: net.name.name.clone(),
                        violation: "incomplete_composition".to_owned(),
                        reason: format!(
                            "`require: charge_balance` requires every species to declare a charge, but `{}` is abstract",
                            sp.name
                        ),
                        imbalance: 1.0,
                    };
                    diagnostics.push(Diagnostic::new(error, req.span).with_related(sp.span));
                }
            }
            NetworkReqKind::DetailedBalance => {}
        }
    }
}
