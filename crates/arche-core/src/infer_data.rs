//! Type inference for general `pow`, tuples, structs, enums, field access, and method calls.
//! Inputs: `&Expr` nodes and `Inference` state; outputs: `Typing` and pushed `Diagnostic`s.

use crate::ast::{Expr, ExprKind, Ident};
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::infer::{static_rational_exp, Inference};
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;
use std::collections::BTreeSet;

impl Inference<'_> {
    /// Types `base ^ exp` and `pow(base, exp)`: runtime scalar power if dimensionless, rational if dimensioned.
    pub fn infer_pow(&mut self, expr: &Expr, base: &Expr, exp: &Expr) -> Typing {
        let base_ty = self.factor(base);
        let exp_ty = self.infer(exp);
        let dimless = Typing::scalar(Some(Dimension::DIMENSIONLESS));
        match base_ty {
            Typing::Unknown => Typing::Unknown,
            Typing::Int => {
                if Typing::Int.unify(&exp_ty).is_none() {
                    self.conflict("^", &Typing::Int, &exp_ty, exp.span);
                } else {
                    self.concretize(exp, &ValueType::Int);
                }
                Typing::Int
            }
            Typing::Rat => {
                if Typing::Int.unify(&exp_ty).is_none() {
                    self.conflict("^", &Typing::Int, &exp_ty, exp.span);
                } else {
                    self.concretize(exp, &ValueType::Int);
                }
                Typing::Rat
            }
            Typing::IntLit | Typing::ZeroLit => {
                if exp_ty == Typing::Int {
                    self.concretize(base, &ValueType::Int);
                    return Typing::Int;
                }
                if dimless.unify(&exp_ty).is_none() {
                    self.conflict("^", &dimless, &exp_ty, exp.span);
                    return Typing::Unknown;
                }
                let nonneg_int = static_rational_exp(exp)
                    .is_some_and(|r| r.is_int() && !r.is_negative())
                    || matches!(exp.kind, ExprKind::Literal { raw_int: Some(n), unit: None, .. } if n >= 0);
                if nonneg_int {
                    return Typing::IntLit;
                }
                dimless
            }
            Typing::Complex(dim) => {
                let d = dim.unwrap_or_default();
                if d.is_dimensionless() {
                    let ok = matches!(
                        exp_ty,
                        Typing::Unknown
                            | Typing::Int
                            | Typing::Rat
                            | Typing::IntLit
                            | Typing::ZeroLit
                    ) || matches!(exp_ty, Typing::Complex(ed) if ed.is_none_or(|d| d.is_dimensionless()))
                        || dimless.unify(&exp_ty).is_some();
                    if !ok {
                        let expected = if matches!(exp_ty, Typing::Complex(_)) {
                            Typing::Complex(Some(Dimension::DIMENSIONLESS))
                        } else {
                            dimless
                        };
                        self.conflict("^", &expected, &exp_ty, exp.span);
                    }
                    return Typing::Complex(Some(Dimension::DIMENSIONLESS));
                }
                self.check_dimless_exp(exp, &exp_ty);
                let Some(r) = static_rational_exp(exp) else {
                    return self.invalid(
                        expr,
                        "exponent of a quantity with units must be a compile-time rational number".to_owned(),
                    );
                };
                match d.checked_pow_rat(r) {
                    Some(res) => Typing::Complex(Some(res)),
                    None => self.invalid(expr, "dimension exponent overflow".to_owned()),
                }
            }
            Typing::Tensor(Shape::Scalar, dim) => {
                let d = dim.unwrap_or_default();
                if d.is_dimensionless() {
                    let ok = matches!(exp_ty, Typing::Int | Typing::Rat)
                        || dimless.unify(&exp_ty).is_some();
                    if !ok {
                        self.conflict("^", &dimless, &exp_ty, exp.span);
                    }
                    return dimless;
                }
                self.check_dimless_exp(exp, &exp_ty);
                let Some(r) = static_rational_exp(exp) else {
                    return self.invalid(
                        expr,
                        "exponent of a quantity with units must be a compile-time rational number".to_owned(),
                    );
                };
                if r.is_zero() {
                    return dimless;
                }
                self.derived(expr, Shape::Scalar, Some(d), |dim| dim.checked_pow_rat(r))
            }
            other => {
                self.conflict("^", &Typing::scalar(None), &other, base.span);
                Typing::Unknown
            }
        }
    }

    fn check_dimless_exp(&mut self, exp: &Expr, exp_ty: &Typing) {
        let dimless = Typing::scalar(Some(Dimension::DIMENSIONLESS));
        let ok = matches!(exp_ty, Typing::Unknown | Typing::Int | Typing::Rat)
            || dimless.unify(exp_ty).is_some();
        if !ok {
            self.conflict("^", &dimless, exp_ty, exp.span);
        }
    }

    pub fn tuple(&mut self, items: &[Expr]) -> Typing {
        Typing::Tuple(items.iter().map(|item| self.infer(item)).collect())
    }

    pub fn tuple_index(&mut self, expr: &Expr, base: &Expr, index: usize) -> Typing {
        match self.infer(base) {
            Typing::Unknown => Typing::Unknown,
            Typing::Tuple(items) => match items.get(index) {
                Some(ty) => ty.clone(),
                None => self.invalid(
                    expr,
                    format!("tuple of length {} has no field `.{index}`", items.len()),
                ),
            },
            other => self.invalid(expr, format!("{other} is not a tuple")),
        }
    }

    pub fn field_access(&mut self, expr: &Expr, base: &Expr, field: &Ident) -> Typing {
        match self.infer(base) {
            Typing::Unknown => Typing::Unknown,
            Typing::Tensor(Shape::Vector(len), dim) => {
                let idx = match field.name.as_str() { "x" => Some(0), "y" => Some(1), "z" => Some(2), _ => None };
                match idx {
                    Some(i) if i < len => Typing::Tensor(Shape::Scalar, dim),
                    _ => self.invalid(expr, format!("vec{len} has no component `{}`", field.name)),
                }
            }
            Typing::Complex(dim) if matches!(field.name.as_str(), "re" | "im") => {
                Typing::Tensor(Shape::Scalar, dim)
            }
            Typing::Struct(name) => {
                let Some(def) = self.context.types.structs.get(&name) else { return Typing::Unknown };
                match def.field(&field.name) {
                    Some(ty) => Typing::from(ty.as_ref()),
                    None => self.invalid(expr, format!("struct `{name}` has no field `{}`", field.name)),
                }
            }
            Typing::System(name) => self.system_field(expr, &name, field),
            Typing::Network(name) => self.network_field(expr, &name, field),
            Typing::Molecule(name) => self.species_field(expr, &name, false, field),
            Typing::Species(ns) => self.species_field(expr, &format!("{}.{}", ns.0, ns.1), true, field),
            other => self.invalid(expr, format!("{other} has no field `{}`", field.name)),
        }
    }

    pub fn struct_lit(&mut self, expr: &Expr, name: &Ident, fields: &[(Ident, Expr)]) -> Typing {
        if self.context.models.systems.contains_key(name.name.as_str()) {
            return self.system_lit(expr, name, fields);
        }
        let Some(def) = self.context.types.structs.get(&name.name) else {
            let error = unresolved(&name.name, "struct");
            self.diagnostics.push(Diagnostic::new(error, name.span));
            for (_, v) in fields { self.infer(v); }
            return Typing::Unknown;
        };
        let mut seen = BTreeSet::new();
        for (fname, fexpr) in fields {
            if !seen.insert(fname.name.as_str()) {
                let error = ArcheError::DuplicateDefinition {
                    name: fname.name.clone(),
                    category: "struct field".to_owned(),
                };
                self.diagnostics.push(Diagnostic::new(error, fname.span));
                self.infer(fexpr);
                continue;
            }
            let Some(expected_vt) = def.field(&fname.name) else {
                self.invalid(fexpr, format!("struct `{}` has no field `{}`", name.name, fname.name));
                self.infer(fexpr);
                continue;
            };
            let expected = Typing::from(expected_vt.as_ref());
            let found = self.infer_expected(fexpr, Some(&expected));
            if expected.unify(&found).is_none() {
                let op = format!("field `{}` of `{}`", fname.name, name.name);
                self.conflict(&op, &expected, &found, fexpr.span);
            }
        }
        for (req, _) in &def.fields {
            if !seen.contains(req.as_str()) {
                self.invalid(expr, format!("missing field `{req}` in `{}`", name.name));
            }
        }
        Typing::Struct(name.name.clone())
    }

    pub fn enum_variant(
        &mut self,
        expr: &Expr,
        enum_name: &Ident,
        variant: &Ident,
        args: &[Expr],
    ) -> Typing {
        let Some(def) = self.context.types.enums.get(&enum_name.name) else {
            let error = unresolved(&enum_name.name, "enum");
            self.diagnostics.push(Diagnostic::new(error, enum_name.span));
            for arg in args { self.infer(arg); }
            return Typing::Unknown;
        };
        let Some(expected_fields) = def.variant(&variant.name) else {
            for arg in args { self.infer(arg); }
            return self.invalid(expr, format!("enum `{}` has no variant `{}`", enum_name.name, variant.name));
        };
        if expected_fields.len() != args.len() {
            for arg in args { self.infer(arg); }
            return self.invalid(
                expr,
                format!("`{}::{}` expects {} argument(s), found {}", enum_name.name, variant.name, expected_fields.len(), args.len()),
            );
        }
        for (expected_vt, arg) in expected_fields.iter().zip(args) {
            let expected = Typing::from(expected_vt.as_ref());
            let found = self.infer_expected(arg, Some(&expected));
            if expected.unify(&found).is_none() {
                let op = format!("{}::{}", enum_name.name, variant.name);
                self.conflict(&op, &expected, &found, arg.span);
            }
        }
        Typing::Enum(enum_name.name.clone())
    }

    pub fn method_call(
        &mut self,
        expr: &Expr,
        receiver: &Expr,
        method: &Ident,
        args: &[Expr],
    ) -> Typing {
        let recv_ty = self.infer(receiver);
        match recv_ty {
            Typing::System(name) => return self.system_method(expr, &name, method, args),
            Typing::Network(name) => return self.network_method(expr, &name, method, args),
            _ => {}
        }
        match method.name.as_str() {
            "len" => {
                if !args.is_empty() {
                    return self.invalid(expr, "`len` takes no arguments".to_owned());
                }
                match recv_ty {
                    Typing::Unknown | Typing::List(_) | Typing::Tensor(Shape::Vector(_), _) => Typing::Int,
                    other => self.invalid(expr, format!("{other} has no method `len`")),
                }
            }
            "push" => self.invalid(
                expr,
                "`push` mutates a list and must be used as a statement (`xs.push(v);`)".to_owned(),
            ),
            other => self.invalid(expr, format!("unknown method `{other}`")),
        }
    }
}
