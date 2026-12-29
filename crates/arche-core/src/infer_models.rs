//! Type inference for first-class `system`, `network`, `molecule`, and `species` access inside `fn`.
//! Inputs: `&Expr`, model names, field/method `&Ident`s, argument `&[Expr]`; outputs: `Typing` and `Diagnostic`s.

use crate::ast::{Expr, Ident};
use crate::diagnostic::Diagnostic;
use crate::elements::lookup_element;
use crate::error::ArcheError;
use crate::infer::{literal_number, Inference};
use crate::infer_call::DIMLESS;
use crate::types::{Typing, ValueType};
use crate::units::Dimension;
use std::collections::BTreeSet;

/// Dimension of molar mass `kg / mol`.
pub(crate) const MOLAR_MASS_DIM: Dimension = Dimension::new([0, 1, 0, 0, 0, -1, 0]);

impl Inference<'_> {
    /// Typechecks `SystemName { param: expr, ... }` instantiation with runtime parameter overrides.
    pub fn system_lit(&mut self, expr: &Expr, name: &Ident, fields: &[(Ident, Expr)]) -> Typing {
        let Some(info) = self.context.models.systems.get(name.name.as_str()) else {
            return Typing::Unknown;
        };
        let mut seen = BTreeSet::new();
        for (fname, fexpr) in fields {
            if !seen.insert(fname.name.as_str()) {
                let err = ArcheError::DuplicateDefinition {
                    name: fname.name.clone(),
                    category: "system parameter".to_owned(),
                };
                self.diagnostics.push(Diagnostic::new(err, fname.span));
                self.infer(fexpr);
                continue;
            }
            let Some(sym) = info.scope.symbols.get(&fname.name) else {
                self.invalid(fexpr, format!("system `{}` has no parameter `{}`", name.name, fname.name));
                self.infer(fexpr);
                continue;
            };
            let expected = Typing::from(sym.ty.as_ref());
            let found = self.infer_expected(fexpr, Some(&expected));
            if expected.unify(&found).is_none() {
                let op = format!("parameter `{}` of system `{}`", fname.name, name.name);
                self.conflict(&op, &expected, &found, fexpr.span);
            }
        }
        let ty = Typing::System(name.name.clone());
        self.record_type(expr.span, ValueType::System(name.name.clone()));
        ty
    }

    pub fn system_field(&mut self, expr: &Expr, sys_name: &str, field: &Ident) -> Typing {
        let Some(info) = self.context.models.systems.get(sys_name) else {
            return Typing::Unknown;
        };
        if let Some(sym) = info.scope.symbols.get(&field.name) {
            return Typing::from(sym.ty.as_ref());
        }
        self.invalid(expr, format!("system `{sys_name}` has no parameter `{}`", field.name))
    }

    pub fn system_method(
        &mut self,
        expr: &Expr,
        sys_name: &str,
        method: &Ident,
        args: &[Expr],
    ) -> Typing {
        let Some(info) = self.context.models.systems.get(sys_name) else {
            return Typing::Unknown;
        };
        match method.name.as_str() {
            "residual" => {
                if args.len() != 1 {
                    return self.invalid(expr, "`residual` takes 1 integer equation index".to_owned());
                }
                let pos = self.infer(&args[0]);
                self.check_index_type(args[0].span, &pos);
                let Some(val) = literal_number(&args[0]) else {
                    return self.invalid(
                        expr,
                        "`residual(i)` requires a compile-time integer equation index (use `residuals()` for a list)".to_owned(),
                    );
                };
                if val.fract() != 0.0 || val < 0.0 || (val as usize) >= info.eq_types.len() {
                    return self.invalid(
                        expr,
                        format!("system `{sys_name}` has {} equation(s); invalid index {val}", info.eq_types.len()),
                    );
                }
                self.concretize(&args[0], &ValueType::Int);
                Typing::from(info.eq_types[val as usize].as_ref())
            }
            "residuals" => {
                if !args.is_empty() {
                    return self.invalid(expr, "`residuals` takes no arguments".to_owned());
                }
                Typing::List(Some(Box::new(DIMLESS)))
            }
            "simulate" => {
                if args.len() != 2 {
                    return self.invalid(expr, "`simulate` takes 2 arguments: `(dt, steps)`".to_owned());
                }
                let dt_ty = self.infer(&args[0]);
                let time = Typing::scalar(Some(Dimension::TIME));
                if time.unify(&dt_ty).is_none() {
                    self.conflict("simulate", &time, &dt_ty, args[0].span);
                }
                let steps_ty = self.infer(&args[1]);
                self.check_index_type(args[1].span, &steps_ty);
                if matches!(steps_ty, Typing::IntLit | Typing::ZeroLit) {
                    self.concretize(&args[1], &ValueType::Int);
                }
                Typing::System(sys_name.to_owned())
            }
            other => self.invalid(expr, format!("system `{sys_name}` has no method `{other}`")),
        }
    }

    pub fn network_field(&mut self, expr: &Expr, net_name: &str, field: &Ident) -> Typing {
        let Some(info) = self.context.models.networks.get(net_name) else {
            return Typing::Unknown;
        };
        match field.name.as_str() {
            "stoichiometry" | "conservation_laws" => list_of(list_of(Typing::Rat)),
            "atom_matrix" | "cycle_basis" => list_of(list_of(Typing::Int)),
            "molar_masses" | "mass_balance" => list_of(Typing::scalar(Some(MOLAR_MASS_DIM))),
            "charges" => list_of(Typing::Int),
            "charge_balance" => list_of(Typing::Rat),
            "n_species" | "n_reactions" | "n_elements" => Typing::Int,
            "is_balanced" => Typing::Bool,
            name => {
                if info.species_by_name.contains_key(name) {
                    return Typing::Species(Box::new((net_name.to_owned(), name.to_owned())));
                }
                if let Some(sym) = info.param_scope.symbols.get(name) {
                    return Typing::from(sym.ty.as_ref());
                }
                self.invalid(expr, format!("network `{net_name}` has no field or species `{name}`"))
            }
        }
    }

    pub fn network_method(
        &mut self,
        expr: &Expr,
        net_name: &str,
        method: &Ident,
        args: &[Expr],
    ) -> Typing {
        if !self.context.models.networks.contains_key(net_name) {
            return Typing::Unknown;
        }
        match method.name.as_str() {
            "stoichiometry" | "conservation_laws" if args.is_empty() => list_of(list_of(Typing::Rat)),
            "atom_matrix" | "cycle_basis" if args.is_empty() => list_of(list_of(Typing::Int)),
            "molar_masses" | "mass_balance" if args.is_empty() => {
                list_of(Typing::scalar(Some(MOLAR_MASS_DIM)))
            }
            "charges" if args.is_empty() => list_of(Typing::Int),
            "charge_balance" if args.is_empty() => list_of(Typing::Rat),
            "is_balanced" if args.is_empty() => Typing::Bool,
            "stoich" => {
                if args.len() != 2 {
                    return self.invalid(expr, "`stoich` takes 2 integer indices `(species, reaction)`".to_owned());
                }
                for a in args {
                    let t = self.infer(a);
                    self.check_index_type(a.span, &t);
                    if matches!(t, Typing::IntLit | Typing::ZeroLit) {
                        self.concretize(a, &ValueType::Int);
                    }
                }
                Typing::Rat
            }
            "molar_mass" => {
                if args.len() != 1 {
                    return self.invalid(expr, "`molar_mass` takes 1 integer species index".to_owned());
                }
                let t = self.infer(&args[0]);
                self.check_index_type(args[0].span, &t);
                if matches!(t, Typing::IntLit | Typing::ZeroLit) {
                    self.concretize(&args[0], &ValueType::Int);
                }
                Typing::scalar(Some(MOLAR_MASS_DIM))
            }
            "formula_counts" => {
                if args.len() != 1 {
                    return self.invalid(expr, "`formula_counts` takes 1 integer species index".to_owned());
                }
                let t = self.infer(&args[0]);
                self.check_index_type(args[0].span, &t);
                if matches!(t, Typing::IntLit | Typing::ZeroLit) {
                    self.concretize(&args[0], &ValueType::Int);
                }
                list_of(Typing::Int)
            }
            other => self.invalid(expr, format!("network `{net_name}` has no method `{other}`")),
        }
    }

    pub fn species_field(&mut self, expr: &Expr, label: &str, has_index: bool, field: &Ident) -> Typing {
        match field.name.as_str() {
            "molar_mass" => Typing::scalar(Some(MOLAR_MASS_DIM)),
            "charge" | "atoms" => Typing::Int,
            "index" if has_index => Typing::Int,
            sym if lookup_element(sym).is_some() => Typing::Int,
            other => self.invalid(expr, format!("`{label}` has no field or element `{other}`")),
        }
    }
}

fn list_of(elem: Typing) -> Typing {
    Typing::List(Some(Box::new(elem)))
}
