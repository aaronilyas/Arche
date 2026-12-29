//! Chemistry model resolution (`NetworkInfo`, `SpeciesInfo`, `MoleculeInfo`) for `ModelRegistry`.
//! Inputs: `Context`, `&NetworkDecl`, resolved `Molecule`s; outputs: `NetworkInfo` with stoichiometry, molar masses, and balances.

use crate::ast::{NetworkDecl, SpeciesDef};
use crate::atomic_mass::formula_molar_mass;
use crate::chem_valence::ResolvedMolecule;
use crate::elements::parse_formula_str;
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::rational::{nullspace_int_basis, Rat};
use crate::scope::{Binding, Scope};
use crate::signature::Context;
use crate::type_table::TypeTable;
use crate::types::{Typing, ValueType};
use std::collections::{BTreeMap, BTreeSet};

/// Resolved chemical metadata for one species in a `network`.
#[derive(Debug, Clone)]
pub struct SpeciesInfo {
    pub name: String,
    pub index: usize,
    pub formula: Option<BTreeMap<String, u32>>,
    pub charge: Option<i32>,
    pub molar_mass: Option<f64>,
}

/// Resolved stoichiometry, elemental composition, molar masses, and balances for a `network`.
#[derive(Debug, Clone)]
pub struct NetworkInfo<'a> {
    pub decl: &'a NetworkDecl,
    pub param_scope: Scope,
    pub species: Vec<SpeciesInfo>,
    pub species_by_name: BTreeMap<String, usize>,
    pub elements: Vec<String>,
    pub atom_matrix: Vec<Vec<i64>>,
    pub stoich_matrix: Vec<Vec<Rat>>,
    pub conservation_laws: Option<Vec<Vec<Rat>>>,
    pub cycle_basis: Option<Vec<Vec<i64>>>,
    pub mass_balance: Option<Vec<f64>>,
    pub charge_balance: Option<Vec<Rat>>,
    pub is_balanced: bool,
}

/// Resolved chemical metadata for a top-level `molecule` declaration.
#[derive(Debug, Clone)]
pub struct MoleculeInfo {
    pub name: String,
    pub formula: Option<BTreeMap<String, u32>>,
    pub charge: i32,
    pub molar_mass: Option<f64>,
}

pub(crate) fn build_network_info<'a>(
    ctx: Context<'_>,
    net: &'a NetworkDecl,
    molecules: &BTreeMap<String, ResolvedMolecule>,
    expr_types: &mut TypeTable,
) -> NetworkInfo<'a> {
    let mut param_scope = Scope { complete: true, ..Scope::default() };
    let mut ignored = Vec::new();
    for param in &net.params {
        let ann = param.ty.as_ref().and_then(|t| ValueType::resolve(ctx.source, t, ctx.types, &mut ignored));
        let vt = if let Some(val) = &param.value {
            let geom = Geometry::of_exprs(&[val], ann.as_ref(), &param_scope, ctx.functions);
            let mut inf = Inference::new(ctx, &param_scope, geom, &mut ignored).with_types(expr_types);
            let expected = Typing::from(ann.as_ref());
            let inferred = inf.infer_expected(val, ann.as_ref().map(|_| &expected));
            let resolved = ann.or_else(|| inferred.settled());
            if let Some(target) = &resolved {
                inf.concretize(val, target);
            }
            resolved
        } else {
            ann
        };
        if let Some(vt) = vt {
            param_scope.declare(&param.name.name, Some(vt), &[Binding::Symbolic], param.name.span);
        }
    }
    let (mut species, mut species_by_name) = (Vec::new(), BTreeMap::new());
    let mut elem_set = BTreeSet::new();
    for decl in &net.species {
        if species_by_name.contains_key(&decl.name.name) { continue; }
        let (formula, charge) = match &decl.def {
            SpeciesDef::Formula { formula, charge } => (parse_formula_str(&formula.raw).ok(), Some(*charge)),
            SpeciesDef::MoleculeRef(id) => molecules
                .get(&id.name)
                .map_or((None, None), |m| (m.formula.clone(), m.formula.as_ref().map(|_| m.charge))),
            SpeciesDef::Abstract => (None, None),
        };
        if let Some(f) = &formula {
            elem_set.extend(f.keys().cloned());
        }
        let molar_mass = formula.as_ref().and_then(formula_molar_mass);
        let idx = species.len();
        species_by_name.insert(decl.name.name.clone(), idx);
        species.push(SpeciesInfo { name: decl.name.name.clone(), index: idx, formula, charge, molar_mass });
    }
    let elements: Vec<String> = elem_set.into_iter().collect();
    let atom_matrix: Vec<Vec<i64>> = elements
        .iter()
        .map(|el| {
            species
                .iter()
                .map(|sp| sp.formula.as_ref().and_then(|f| f.get(el)).copied().unwrap_or(0) as i64)
                .collect()
        })
        .collect();
    let (stoich_matrix, internal_cols, is_balanced) = build_stoich_and_balance(net, &species, &species_by_name);
    let n_sp = species.len();
    let n_rxn = stoich_matrix.first().map_or(0, Vec::len);
    let s_trans: Vec<Vec<Rat>> = (0..n_rxn).map(|c| (0..n_sp).map(|r| stoich_matrix[r][c]).collect()).collect();
    let conservation_laws = nullspace_int_basis(&s_trans, n_sp).map(|rows| {
        rows.into_iter()
            .map(|row| row.into_iter().map(|v| Rat::from_int(i128::from(v))).collect())
            .collect()
    });
    let s_int_rows: Vec<Vec<Rat>> = (0..n_sp).map(|r| internal_cols.iter().map(|c| c[r]).collect()).collect();
    let cycle_basis = nullspace_int_basis(&s_int_rows, internal_cols.len());
    let mass_balance = species.iter().all(|s| s.molar_mass.is_some()).then(|| {
        (0..n_rxn)
            .map(|c| {
                species
                    .iter()
                    .enumerate()
                    .map(|(r, s)| s.molar_mass.unwrap_or(0.0) * stoich_matrix[r][c].to_f64())
                    .sum()
            })
            .collect()
    });
    let charge_balance = species
        .iter()
        .all(|s| s.charge.is_some())
        .then(|| {
            (0..n_rxn)
                .map(|c| {
                    species.iter().enumerate().try_fold(Rat::ZERO, |acc, (r, s)| {
                        let q = Rat::from_int(i128::from(s.charge?));
                        stoich_matrix[r][c].checked_mul(q)?.checked_add(acc)
                    })
                })
                .collect::<Option<Vec<Rat>>>()
        })
        .flatten();
    NetworkInfo {
        decl: net, param_scope, species, species_by_name, elements, atom_matrix,
        stoich_matrix, conservation_laws, cycle_basis, mass_balance, charge_balance, is_balanced,
    }
}

fn build_stoich_and_balance(
    net: &NetworkDecl,
    species: &[SpeciesInfo],
    index: &BTreeMap<String, usize>,
) -> (Vec<Vec<Rat>>, Vec<Vec<Rat>>, bool) {
    let mut seen = BTreeSet::new();
    let (mut all_cols, mut internal_cols) = (Vec::new(), Vec::new());
    let mut balanced = species.iter().all(|s| s.formula.is_some() && s.charge.is_some());
    for rxn in &net.reactions {
        if !seen.insert(rxn.name.name.as_str()) { continue; }
        let mut nu = vec![Rat::ZERO; species.len()];
        let mut rxn_overflow = false;
        for t in &rxn.reactants {
            if let Some(&i) = index.get(&t.species.name) {
                match Rat::new(i128::from(t.coeff_num), i128::from(t.coeff_den))
                    .and_then(|c| nu[i].checked_sub(c))
                {
                    Some(v) => nu[i] = v,
                    None => rxn_overflow = true,
                }
            }
        }
        for t in &rxn.products {
            if let Some(&i) = index.get(&t.species.name) {
                match Rat::new(i128::from(t.coeff_num), i128::from(t.coeff_den))
                    .and_then(|c| nu[i].checked_add(c))
                {
                    Some(v) => nu[i] = v,
                    None => rxn_overflow = true,
                }
            }
        }
        if rxn_overflow {
            balanced = false;
        }
        if !rxn.is_exchange {
            if balanced {
                let rxn_balanced = (|| -> Option<bool> {
                    let mut elem_sum: BTreeMap<&str, Rat> = BTreeMap::new();
                    let mut q_sum = Rat::ZERO;
                    for (i, sp) in species.iter().enumerate() {
                        if let Some(f) = &sp.formula {
                            for (el, &cnt) in f {
                                let d = nu[i].checked_mul(Rat::from_int(i128::from(cnt)))?;
                                let entry = elem_sum.entry(el.as_str()).or_insert(Rat::ZERO);
                                *entry = entry.checked_add(d)?;
                            }
                        }
                        if let Some(q) = sp.charge {
                            let d = nu[i].checked_mul(Rat::from_int(i128::from(q)))?;
                            q_sum = q_sum.checked_add(d)?;
                        }
                    }
                    Some(q_sum.is_zero() && elem_sum.values().all(|v| v.is_zero()))
                })();
                balanced &= rxn_balanced.unwrap_or(false);
            }
            internal_cols.push(nu.clone());
        }
        all_cols.push(nu);
    }
    let rows = (0..species.len()).map(|r| all_cols.iter().map(|c| c[r]).collect()).collect();
    (rows, internal_cols, balanced)
}
