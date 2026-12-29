//! Reaction network checker: species resolution, exact stoichiometry matrix, cycle basis, and `ReactionNetworkIR`.
//! Inputs: `Context`, `&Program`, `&BTreeMap<String, ResolvedMolecule>`; outputs: mutated `CheckOutcome` with `ReactionNetworkIR`.

use crate::ast::{
    Item, NetworkDecl, Program, ReactionDecl, ReactionIR, ReactionNetworkIR, SpeciesDef,
    SpeciesIR, StoichTerm,
};
use crate::checker::CheckOutcome;
use crate::chem_balance::{check_balance_requirements, check_element_and_charge};
use crate::chem_valence::ResolvedMolecule;
use crate::chem_wegscheider::check_network_rates;
use crate::declarations::{report_duplicates, unresolved};
use crate::diagnostic::Diagnostic;
use crate::elements::{parse_formula_str, total_protons};
use crate::error::ArcheError;
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::lowering::network_equations;
use crate::params::bind_params;
use crate::rational::{nullspace_int_basis, Rat};
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::type_table::TypeTable;
use std::collections::{BTreeMap, BTreeSet};

/// Resolved species composition inside one reaction network.
pub(crate) struct ResolvedSpecies {
    pub name: String,
    pub formula: Option<BTreeMap<String, u32>>,
    pub charge: Option<i32>,
    pub span: Span,
}

/// Checks every `network` declaration; only the first definition of each network emits IR and obligations.
pub fn check_networks(
    context: Context,
    program: &Program,
    molecules: &BTreeMap<String, ResolvedMolecule>,
    outcome: &mut CheckOutcome,
) {
    let mut seen = BTreeSet::new();
    for item in &program.items {
        let Item::Network(net) = item else { continue };
        let is_first = seen.insert(net.name.name.as_str());
        check_one(context, net, molecules, is_first, outcome);
    }
}

fn check_one(
    context: Context,
    net: &NetworkDecl,
    molecules: &BTreeMap<String, ResolvedMolecule>,
    is_first: bool,
    outcome: &mut CheckOutcome,
) {
    let diagnostics = &mut outcome.diagnostics;
    let mut scope = Scope { complete: true, ..Scope::default() };
    let mut local_types = TypeTable::default();
    bind_params(context, &net.params, &mut scope, &mut local_types, diagnostics);
    for eq in &net.equations {
        let sides = [&eq.lhs, &eq.rhs];
        let geometry = Geometry::of_exprs(&sides, None, &scope, context.functions);
        Inference::new(context, &scope, geometry, diagnostics)
            .with_types(&mut local_types)
            .matching("=", &eq.lhs, &eq.rhs);
    }

    let lowered_eqs = network_equations(context, &net.name, &net.params, &net.equations, &scope, &local_types).ok();
    if is_first {
        if let Some(sys) = &lowered_eqs {
            if !sys.equations.is_empty() || !sys.relations.is_empty() {
                outcome.system_equations.push(sys.clone());
            }
        }
    }

    let (species, species_index) = resolve_species(net, molecules, diagnostics);
    report_duplicates("reaction", net.reactions.iter().map(|r| &r.name), diagnostics);

    let (mut seen_rxns, mut unique_rxns, mut all_cols) = (BTreeSet::new(), Vec::new(), Vec::new());
    let (mut internal_rxns, mut internal_cols) = (Vec::new(), Vec::new());

    for rxn in &net.reactions {
        let first_rxn = seen_rxns.insert(rxn.name.name.as_str());
        let (alpha, beta, ok) = build_rxn_vectors(rxn, species.len(), &species_index, diagnostics);
        let Some(nu) = beta.iter().zip(&alpha).map(|(&b, &a)| b.checked_sub(a)).collect::<Option<Vec<_>>>() else {
            diagnostics.push(invalid_expr(&rxn.name.name, "stoichiometry overflow", rxn.span));
            continue;
        };
        if ok && nu.iter().all(|v| v.is_zero()) {
            diagnostics.push(invalid_expr(&rxn.name.name, "reaction has zero net stoichiometry", rxn.span));
        }
        if ok && !rxn.is_exchange {
            check_element_and_charge(net, rxn, &species, &alpha, &beta, &nu, diagnostics);
        }
        if first_rxn {
            unique_rxns.push(rxn);
            if !rxn.is_exchange {
                internal_rxns.push(rxn);
                internal_cols.push(nu.clone());
            }
            all_cols.push(nu);
        }
    }

    check_balance_requirements(net, &species, diagnostics);

    let s_int_rows: Vec<Vec<Rat>> = (0..species.len())
        .map(|r| internal_cols.iter().map(|col| col[r]).collect())
        .collect();
    let internal_cycle_basis = nullspace_int_basis(&s_int_rows, internal_rxns.len());
    let stoich_matrix = match cols_to_i64_rows(&all_cols, species.len()) {
        Some(m) => m,
        None => {
            diagnostics.push(invalid_expr(&net.name.name, "stoichiometry entry exceeds 64-bit integer range", net.name.span));
            vec![vec![(0, 1); all_cols.len()]; species.len()]
        }
    };

    let mut local_obligations = Vec::new();
    check_network_rates(
        context,
        net,
        &scope,
        &unique_rxns,
        &internal_rxns,
        internal_cycle_basis.as_deref(),
        lowered_eqs.as_ref(),
        diagnostics,
        &mut local_obligations,
    );

    if is_first {
        outcome.obligations.extend(local_obligations);
        outcome.reaction_networks.push(ReactionNetworkIR {
            name: net.name.name.clone(),
            species: species
                .into_iter()
                .map(|s| SpeciesIR { name: s.name, formula: s.formula, charge: s.charge })
                .collect(),
            reactions: unique_rxns
                .into_iter()
                .map(|r| ReactionIR { name: r.name.name.clone(), is_exchange: r.is_exchange, reversible: r.reversible, span: r.span })
                .collect(),
            stoichiometry_matrix: stoich_matrix,
            internal_cycle_basis,
            span: net.name.span,
        });
    }
}

fn resolve_species<'a>(
    net: &'a NetworkDecl,
    molecules: &BTreeMap<String, ResolvedMolecule>,
    diagnostics: &mut Vec<Diagnostic>,
) -> (Vec<ResolvedSpecies>, BTreeMap<&'a str, usize>) {
    report_duplicates("species", net.species.iter().map(|s| &s.name), diagnostics);
    let (mut species, mut index) = (Vec::new(), BTreeMap::new());
    for decl in &net.species {
        let (formula, charge) = match &decl.def {
            SpeciesDef::Formula { formula, charge } => match parse_formula_str(&formula.raw) {
                Ok(map) => {
                    let protons = total_protons(&map);
                    if *charge > 0 && u64::from(charge.unsigned_abs()) > protons {
                        let excess = (u64::from(charge.unsigned_abs()) - protons) as f64;
                        let error = ArcheError::StoichiometryViolated {
                            subject: net.name.name.clone(),
                            violation: "valence_violation".to_owned(),
                            reason: format!("species `{}` charge +{charge} exceeds total nuclear charge +{protons}", decl.name.name),
                            imbalance: excess.max(1.0),
                        };
                        diagnostics.push(Diagnostic::new(error, decl.span).with_related(net.name.span));
                    }
                    (Some(map), Some(*charge))
                }
                Err(reason) => {
                    diagnostics.push(invalid_expr(&formula.raw, &reason, formula.span));
                    (None, None)
                }
            },
            SpeciesDef::MoleculeRef(mol_ident) => match molecules.get(&mol_ident.name) {
                Some(mol) => (mol.formula.clone(), mol.formula.as_ref().map(|_| mol.charge)),
                None => {
                    diagnostics.push(Diagnostic::new(unresolved(&mol_ident.name, "molecule"), mol_ident.span));
                    (None, None)
                }
            },
            SpeciesDef::Abstract => (None, None),
        };
        if index.contains_key(decl.name.name.as_str()) {
            continue;
        }
        index.insert(decl.name.name.as_str(), species.len());
        species.push(ResolvedSpecies { name: decl.name.name.clone(), formula, charge, span: decl.span });
    }
    (species, index)
}

fn build_rxn_vectors(
    rxn: &ReactionDecl,
    n_species: usize,
    species_index: &BTreeMap<&str, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) -> (Vec<Rat>, Vec<Rat>, bool) {
    let mut ok = true;
    if !rxn.is_exchange && (rxn.reactants.is_empty() || rxn.products.is_empty()) {
        diagnostics.push(invalid_expr(&rxn.name.name, "internal reaction must have at least one reactant and one product", rxn.span));
        ok = false;
    } else if rxn.is_exchange && rxn.reactants.is_empty() == rxn.products.is_empty() {
        let msg = if rxn.reactants.is_empty() {
            "exchange reaction must specify a species on one side"
        } else {
            "exchange reaction must have one empty side (use `rxn` for internal reactions)"
        };
        diagnostics.push(invalid_expr(&rxn.name.name, msg, rxn.span));
        ok = false;
    }
    let (mut alpha, mut beta) = (vec![Rat::ZERO; n_species], vec![Rat::ZERO; n_species]);
    ok &= accumulate_side(&rxn.reactants, species_index, &mut alpha, diagnostics);
    ok &= accumulate_side(&rxn.products, species_index, &mut beta, diagnostics);
    (alpha, beta, ok)
}

fn accumulate_side(
    terms: &[StoichTerm],
    species_index: &BTreeMap<&str, usize>,
    target: &mut [Rat],
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    let mut ok = true;
    for term in terms {
        let Some(coeff) = (term.coeff_num > 0 && term.coeff_den > 0)
            .then(|| Rat::new(i128::from(term.coeff_num), i128::from(term.coeff_den)))
            .flatten()
        else {
            diagnostics.push(invalid_expr(&term.species.name, "stoichiometric coefficient must be strictly positive", term.span));
            ok = false;
            continue;
        };
        let Some(&idx) = species_index.get(term.species.name.as_str()) else {
            diagnostics.push(Diagnostic::new(unresolved(&term.species.name, "species"), term.species.span));
            ok = false;
            continue;
        };
        let Some(sum) = target[idx].checked_add(coeff) else {
            diagnostics.push(invalid_expr(&term.species.name, "stoichiometric coefficient overflow", term.span));
            ok = false;
            continue;
        };
        target[idx] = sum;
    }
    ok
}

fn cols_to_i64_rows(cols: &[Vec<Rat>], nrows: usize) -> Option<Vec<Vec<(i64, i64)>>> {
    let mut rows = Vec::with_capacity(nrows);
    for r in 0..nrows {
        let mut row = Vec::with_capacity(cols.len());
        for col in cols {
            row.push((i64::try_from(col[r].num()).ok()?, i64::try_from(col[r].den()).ok()?));
        }
        rows.push(row);
    }
    Some(rows)
}

pub(crate) fn invalid_expr(expression: &str, reason: &str, span: Span) -> Diagnostic {
    Diagnostic::new(ArcheError::InvalidExpression { expression: expression.to_owned(), reason: reason.to_owned() }, span)
}
