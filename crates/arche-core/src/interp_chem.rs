//! Runtime queries on chemistry `network`, `molecule`, and `species` values inside `fn`.
//! Inputs: network/molecule/species names, field/method `&Ident`s, argument `&[Expr]`; output: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{Expr, Ident};
use crate::eval::Halt;
use crate::infer_models::MOLAR_MASS_DIM;
use crate::interp::Interpreter;
use crate::models::NetworkInfo;
use crate::rational::Rat;
use crate::span::Span;
use crate::types::ValueType;
use std::collections::BTreeMap;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn eval_network_field(
        &mut self,
        expr: &'a Expr,
        net_name: &str,
        field: &Ident,
    ) -> Outcome<Value<A::Scalar>> {
        let Some(info) = self.context.models.networks.get(net_name) else {
            return Err(self.ill_typed(expr.span));
        };
        match field.name.as_str() {
            "stoichiometry" => Ok(rat_matrix(&info.stoich_matrix)),
            "conservation_laws" => self.network_conservation_laws(info, expr.span),
            "atom_matrix" => Ok(int_matrix(&info.atom_matrix)),
            "cycle_basis" => self.network_cycle_basis(info, expr.span),
            "molar_masses" => self.network_molar_masses(info, expr.span),
            "mass_balance" => self.network_mass_balance(info, expr.span),
            "charges" => self.network_charges(info, expr.span),
            "charge_balance" => self.network_charge_balance(info, expr.span),
            "n_species" => Ok(Value::Int(info.species.len() as i64)),
            "n_reactions" => Ok(Value::Int(info.stoich_matrix.first().map_or(0, Vec::len) as i64)),
            "n_elements" => Ok(Value::Int(info.elements.len() as i64)),
            "is_balanced" => Ok(Value::Bool(info.is_balanced)),
            name => {
                if info.species_by_name.contains_key(name) {
                    return Ok(Value::Species(net_name.to_owned(), name.to_owned()));
                }
                self.eval_network_param(info, name, expr.span)
            }
        }
    }

    pub(crate) fn eval_network_method(
        &mut self,
        expr: &'a Expr,
        net_name: &str,
        method: &Ident,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let Some(info) = self.context.models.networks.get(net_name) else {
            return Err(self.ill_typed(expr.span));
        };
        match method.name.as_str() {
            "stoichiometry" => Ok(rat_matrix(&info.stoich_matrix)),
            "conservation_laws" => self.network_conservation_laws(info, expr.span),
            "atom_matrix" => Ok(int_matrix(&info.atom_matrix)),
            "cycle_basis" => self.network_cycle_basis(info, expr.span),
            "molar_masses" => self.network_molar_masses(info, expr.span),
            "mass_balance" => self.network_mass_balance(info, expr.span),
            "charges" => self.network_charges(info, expr.span),
            "charge_balance" => self.network_charge_balance(info, expr.span),
            "is_balanced" => Ok(Value::Bool(info.is_balanced)),
            "stoich" => {
                let s_idx = self.eval(&args[0]).and_then(|v| self.scalar_to_i64(&args[0], v))?;
                let r_idx = self.eval(&args[1]).and_then(|v| self.scalar_to_i64(&args[1], v))?;
                let val = (s_idx >= 0 && r_idx >= 0)
                    .then(|| info.stoich_matrix.get(s_idx as usize)?.get(r_idx as usize).copied())
                    .flatten()
                    .ok_or_else(|| {
                        self.algebra.fail(expr.span, format!("stoichiometry index ({s_idx}, {r_idx}) out of bounds"))
                    })?;
                Ok(Value::Rat(val))
            }
            "molar_mass" => {
                let idx = self.eval(&args[0]).and_then(|v| self.scalar_to_i64(&args[0], v))?;
                let sp = (idx >= 0).then(|| info.species.get(idx as usize)).flatten().ok_or_else(|| {
                    self.algebra.fail(expr.span, format!("species index {idx} out of bounds"))
                })?;
                let mass = sp.molar_mass.ok_or_else(|| {
                    self.algebra.fail(expr.span, format!("species `{}` has no chemical formula", sp.name))
                })?;
                Ok(Value::Tensor(Tensor::scalar(self.algebra.number(mass, expr.span))))
            }
            "formula_counts" => {
                let idx = self.eval(&args[0]).and_then(|v| self.scalar_to_i64(&args[0], v))?;
                let sp = (idx >= 0).then(|| info.species.get(idx as usize)).flatten().ok_or_else(|| {
                    self.algebra.fail(expr.span, format!("species index {idx} out of bounds"))
                })?;
                let formula = sp.formula.as_ref().ok_or_else(|| {
                    self.algebra.fail(expr.span, format!("species `{}` has no chemical formula", sp.name))
                })?;
                let items = info
                    .elements
                    .iter()
                    .map(|el| Value::Int(i64::from(formula.get(el).copied().unwrap_or(0))))
                    .collect();
                Ok(Value::List { elem_ty: Some(ValueType::Int), items })
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn eval_species_field(
        &mut self,
        expr: &Expr,
        net_name: &str,
        sp_name: &str,
        field: &Ident,
    ) -> Outcome<Value<A::Scalar>> {
        let Some(info) = self.context.models.networks.get(net_name) else {
            return Err(self.ill_typed(expr.span));
        };
        let Some(&idx) = info.species_by_name.get(sp_name) else {
            return Err(self.ill_typed(expr.span));
        };
        let sp = &info.species[idx];
        if field.name == "index" {
            return Ok(Value::Int(sp.index as i64));
        }
        self.eval_formula_field(
            expr.span,
            &format!("{net_name}.{sp_name}"),
            sp.formula.as_ref(),
            sp.charge,
            sp.molar_mass,
            &field.name,
        )
    }

    pub(crate) fn eval_molecule_field(
        &mut self,
        expr: &Expr,
        mol_name: &str,
        field: &Ident,
    ) -> Outcome<Value<A::Scalar>> {
        let Some(mol) = self.context.models.molecules.get(mol_name) else {
            return Err(self.ill_typed(expr.span));
        };
        self.eval_formula_field(
            expr.span,
            mol_name,
            mol.formula.as_ref(),
            Some(mol.charge),
            mol.molar_mass,
            &field.name,
        )
    }

    fn eval_formula_field(
        &mut self,
        span: Span,
        label: &str,
        formula: Option<&BTreeMap<String, u32>>,
        charge: Option<i32>,
        molar_mass: Option<f64>,
        field: &str,
    ) -> Outcome<Value<A::Scalar>> {
        let missing = |what: &str| self.algebra.fail(span, format!("`{label}` has no {what}"));
        match field {
            "molar_mass" => {
                let mass = molar_mass.ok_or_else(|| missing("chemical formula for molar mass"))?;
                Ok(Value::Tensor(Tensor::scalar(self.algebra.number(mass, span))))
            }
            "charge" => charge.map(|q| Value::Int(i64::from(q))).ok_or_else(|| missing("declared ionic charge")),
            "atoms" => {
                let f = formula.ok_or_else(|| missing("chemical formula"))?;
                Ok(Value::Int(f.values().map(|&c| i64::from(c)).sum()))
            }
            sym => {
                let f = formula.ok_or_else(|| missing("chemical formula"))?;
                Ok(Value::Int(i64::from(f.get(sym).copied().unwrap_or(0))))
            }
        }
    }

    fn network_molar_masses(&mut self, info: &NetworkInfo<'_>, span: Span) -> Outcome<Value<A::Scalar>> {
        let mut items = Vec::with_capacity(info.species.len());
        for sp in &info.species {
            let mass = sp.molar_mass.ok_or_else(|| {
                self.algebra.fail(span, format!("species `{}` has no chemical formula", sp.name))
            })?;
            items.push(Value::Tensor(Tensor::scalar(self.algebra.number(mass, span))));
        }
        Ok(Value::List { elem_ty: Some(ValueType::Scalar(MOLAR_MASS_DIM)), items })
    }

    fn network_mass_balance(&mut self, info: &NetworkInfo<'_>, span: Span) -> Outcome<Value<A::Scalar>> {
        let Some(bal) = &info.mass_balance else {
            return Err(self.algebra.fail(span, format!("network `{}` has abstract species without formulas", info.decl.name.name)));
        };
        let items = bal.iter().map(|&m| Value::Tensor(Tensor::scalar(self.algebra.number(m, span)))).collect();
        Ok(Value::List { elem_ty: Some(ValueType::Scalar(MOLAR_MASS_DIM)), items })
    }

    fn network_charges(&self, info: &NetworkInfo<'_>, span: Span) -> Outcome<Value<A::Scalar>> {
        let mut items = Vec::with_capacity(info.species.len());
        for sp in &info.species {
            let q = sp.charge.ok_or_else(|| {
                self.algebra.fail(span, format!("species `{}` has no declared ionic charge", sp.name))
            })?;
            items.push(Value::Int(i64::from(q)));
        }
        Ok(Value::List { elem_ty: Some(ValueType::Int), items })
    }

    fn eval_network_param(&mut self, info: &'a NetworkInfo<'a>, target: &str, span: Span) -> Outcome<Value<A::Scalar>> {
        let base = self.locals.len();
        let frame = std::mem::replace(&mut self.frame, base);
        let res = (|| {
            for p in &info.decl.params {
                let Some(val_expr) = &p.value else { continue };
                let expected = info.param_scope.symbols.get(&p.name.name).and_then(|s| s.ty.as_ref());
                if p.name.name == target {
                    if !self.expr_symbols_bound(val_expr) {
                        return Err(self.algebra.fail(span, format!("network `{}` parameter `{target}` is symbolic / unbound", info.decl.name.name)));
                    }
                    return self.eval_coerced(val_expr, expected);
                }
                if !self.expr_symbols_bound(val_expr) { continue; }
                match self.eval_coerced(val_expr, expected) {
                    Ok(val) => self.push_local(&p.name.name, val, expected.cloned()),
                    Err(Halt::Irreducible) => {}
                    Err(err) => return Err(err),
                }
            }
            Err(self.algebra.fail(span, format!("network `{}` has no bound field `{target}`", info.decl.name.name)))
        })();
        self.locals.truncate(base);
        self.frame = frame;
        res
    }

    fn network_conservation_laws(&self, info: &NetworkInfo<'_>, span: Span) -> Outcome<Value<A::Scalar>> {
        info.conservation_laws.as_deref().map(rat_matrix).ok_or_else(|| {
            self.algebra.fail(span, format!("conservation laws unavailable for network `{}` (overflow or size limit)", info.decl.name.name))
        })
    }

    fn network_cycle_basis(&self, info: &NetworkInfo<'_>, span: Span) -> Outcome<Value<A::Scalar>> {
        info.cycle_basis.as_deref().map(int_matrix).ok_or_else(|| {
            self.algebra.fail(span, format!("cycle basis unavailable for network `{}` (overflow or size limit)", info.decl.name.name))
        })
    }

    fn network_charge_balance(&self, info: &NetworkInfo<'_>, span: Span) -> Outcome<Value<A::Scalar>> {
        let Some(bal) = &info.charge_balance else {
            let reason = if info.species.iter().all(|s| s.charge.is_some()) {
                format!("rational overflow computing charge balance of network `{}`", info.decl.name.name)
            } else {
                format!("network `{}` has species without declared charges", info.decl.name.name)
            };
            return Err(self.algebra.fail(span, reason));
        };
        Ok(Value::List { elem_ty: Some(ValueType::Rat), items: bal.iter().copied().map(Value::Rat).collect() })
    }
}

fn rat_matrix<S>(rows: &[Vec<Rat>]) -> Value<S> {
    let items = rows
        .iter()
        .map(|row| Value::List {
            elem_ty: Some(ValueType::Rat),
            items: row.iter().copied().map(Value::Rat).collect(),
        })
        .collect();
    Value::List { elem_ty: Some(ValueType::List(Box::new(ValueType::Rat))), items }
}

fn int_matrix<S>(rows: &[Vec<i64>]) -> Value<S> {
    let items = rows
        .iter()
        .map(|row| Value::List {
            elem_ty: Some(ValueType::Int),
            items: row.iter().copied().map(Value::Int).collect(),
        })
        .collect();
    Value::List { elem_ty: Some(ValueType::List(Box::new(ValueType::Int))), items }
}
