//! Structural AST `ContractIR` types and item-scoped extraction for `.arc` repair tasks.
//! Inputs: initial `.arc` `&str`, optional target system `&str`; outputs: `ContractIR` (and re-exported `check_contract`).

use crate::ast::{Constraint, ConstraintKind, Item, Program};
use crate::ast_norm::{net_req_name, norm_constraint, norm_equation};
pub use crate::contract_check::check_contract;
use crate::parser::parse;
use serde::{Deserialize, Serialize};

/// A single required clause with both its original source text and canonical AST signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClauseIR {
    pub text: String,
    pub normalized: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldContractIR {
    pub name: String,
    #[serde(default)]
    pub regimes: Vec<ClauseIR>,
    #[serde(default)]
    pub assumptions: Vec<ClauseIR>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemContractIR {
    pub name: String,
    pub field: String,
    #[serde(default)]
    pub has_params: bool,
    #[serde(default)]
    pub equations: Vec<ClauseIR>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FnContractIR {
    pub name: String,
    #[serde(default)]
    pub field: Option<String>,
    #[serde(default)]
    pub preconditions: Vec<ClauseIR>,
    #[serde(default)]
    pub assumptions: Vec<ClauseIR>,
    #[serde(default)]
    pub postconditions: Vec<ClauseIR>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NetworkContractIR {
    pub name: String,
    #[serde(default)]
    pub has_params: bool,
    #[serde(default)]
    pub equations: Vec<ClauseIR>,
    #[serde(default)]
    pub requires: Vec<String>,
}

/// Structural AST contract extracted from an initial `.arc` task for anti-gaming repair checking.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractIR {
    pub fields: Vec<String>,
    pub systems: Vec<String>,
    pub diagrams: Vec<String>,
    pub functions: Vec<String>,
    pub networks: Vec<String>,
    #[serde(default)]
    pub target_system: Option<String>,
    #[serde(default)]
    pub regimes: Vec<ClauseIR>,
    #[serde(default)]
    pub assumptions: Vec<ClauseIR>,
    #[serde(default)]
    pub preconditions: Vec<ClauseIR>,
    #[serde(default)]
    pub postconditions: Vec<ClauseIR>,
    #[serde(default)]
    pub equations: Vec<ClauseIR>,
    #[serde(default)]
    pub network_requires: Vec<String>,
    #[serde(default)]
    pub min_params: usize,
    #[serde(default)]
    pub field_contracts: Vec<FieldContractIR>,
    #[serde(default)]
    pub system_contracts: Vec<SystemContractIR>,
    #[serde(default)]
    pub fn_contracts: Vec<FnContractIR>,
    #[serde(default)]
    pub network_contracts: Vec<NetworkContractIR>,
}

/// Extracts a structural `ContractIR` directly from the parsed AST of an initial `.arc` source.
pub fn extract_contract_ir(source: &str, target_system: Option<&str>) -> ContractIR {
    let parsed = parse(source);
    let mut ir = extract_from_program(source, &parsed.program);
    ir.target_system = target_system.map(str::to_owned);
    ir
}

pub(crate) fn extract_from_program(source: &str, program: &Program) -> ContractIR {
    let mut ir = ContractIR::default();
    for item in &program.items {
        match item {
            Item::Field(f) => {
                ir.fields.push(f.name.name.clone());
                let mut fc = FieldContractIR { name: f.name.name.clone(), ..Default::default() };
                for c in &f.regimes {
                    let clause = make_clause(source, c);
                    match c.kind {
                        ConstraintKind::Regime => { ir.regimes.push(clause.clone()); fc.regimes.push(clause); }
                        ConstraintKind::Assumption => { ir.assumptions.push(clause.clone()); fc.assumptions.push(clause); }
                        _ => {}
                    }
                }
                ir.field_contracts.push(fc);
            }
            Item::System(s) => {
                ir.systems.push(s.name.name.clone());
                let has_params = !s.params.is_empty();
                if has_params { ir.min_params += 1; }
                let eqs: Vec<ClauseIR> = s.equations.iter().map(|e| ClauseIR {
                    text: e.span.slice(source).trim().to_owned(),
                    normalized: norm_equation(source, e),
                }).collect();
                ir.equations.extend(eqs.iter().cloned());
                ir.system_contracts.push(SystemContractIR {
                    name: s.name.name.clone(), field: s.field.name.clone(), has_params, equations: eqs,
                });
            }
            Item::Diagram(d) => ir.diagrams.push(d.name.name.clone()),
            Item::Function(f) => {
                ir.functions.push(f.name.name.clone());
                let mut fc = FnContractIR {
                    name: f.name.name.clone(), field: f.field.as_ref().map(|id| id.name.clone()), ..Default::default()
                };
                for c in &f.contracts {
                    let clause = make_clause(source, c);
                    match c.kind {
                        ConstraintKind::Precondition => { ir.preconditions.push(clause.clone()); fc.preconditions.push(clause); }
                        ConstraintKind::Assumption => { ir.assumptions.push(clause.clone()); fc.assumptions.push(clause); }
                        ConstraintKind::Ensures => { ir.postconditions.push(clause.clone()); fc.postconditions.push(clause); }
                        _ => {}
                    }
                }
                ir.fn_contracts.push(fc);
            }
            Item::Network(n) => {
                ir.networks.push(n.name.name.clone());
                let has_params = !n.params.is_empty();
                if has_params { ir.min_params += 1; }
                let eqs: Vec<ClauseIR> = n.equations.iter().map(|e| ClauseIR {
                    text: e.span.slice(source).trim().to_owned(),
                    normalized: norm_equation(source, e),
                }).collect();
                let reqs: Vec<String> = n.requires.iter().map(|r| net_req_name(r.kind).to_owned()).collect();
                ir.equations.extend(eqs.iter().cloned());
                ir.network_requires.extend(reqs.iter().cloned());
                ir.network_contracts.push(NetworkContractIR {
                    name: n.name.name.clone(), has_params, equations: eqs, requires: reqs,
                });
            }
            _ => {}
        }
    }
    ir
}

fn make_clause(source: &str, c: &Constraint) -> ClauseIR {
    ClauseIR { text: c.span.slice(source).trim().to_owned(), normalized: norm_constraint(source, c) }
}
