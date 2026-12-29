//! Interpreter evaluation of power expressions, vectors/lists, indexing, field/tuple access, structs, and enums.
//! Inputs: `&Expr` nodes on `Interpreter`; outputs: `Outcome<Value<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{Expr, Ident};
use crate::infer::static_rational_exp;
use crate::interp::Interpreter;
use crate::types::{Shape, ValueType};
use std::collections::BTreeMap;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub fn eval_pow(&mut self, expr: &Expr, base_e: &'a Expr, exp_e: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let base = self.eval(base_e)?;
        let int_exp = static_rational_exp(exp_e).and_then(|r| r.as_int());
        match base {
            Value::Int(a) => {
                let b = self.eval(exp_e).and_then(|v| self.scalar_to_i64(exp_e, v))?;
                self.int_pow(expr.span, a, b).map(Value::Int)
            }
            Value::Rat(r) => {
                let b = self.eval(exp_e).and_then(|v| self.scalar_to_i64(exp_e, v))?;
                if r.is_zero() && b < 0 {
                    return Err(self.algebra.fail(expr.span, "division by zero".to_owned()));
                }
                r.checked_pow(b)
                    .map(Value::Rat)
                    .ok_or_else(|| self.algebra.fail(expr.span, "rational overflow".to_owned()))
            }
            Value::Complex(re, im) => {
                let (re_v, im_v) = (
                    self.algebra.concrete(base_e, &re)?.value,
                    self.algebra.concrete(base_e, &im)?.value,
                );
                let exp_v = match self.eval(exp_e)? {
                    Value::Int(n) => n as f64,
                    Value::Rat(r) => r.to_f64(),
                    Value::Tensor(t) if t.shape == Shape::Scalar => {
                        let s = t.items.first().ok_or_else(|| self.ill_typed(exp_e.span))?;
                        self.algebra.concrete(exp_e, s)?.value
                    }
                    Value::Complex(er, ei) => {
                        let (er_v, ei_v) = (
                            self.algebra.concrete(exp_e, &er)?.value,
                            self.algebra.concrete(exp_e, &ei)?.value,
                        );
                        if re_v == 0.0 && im_v == 0.0 {
                            if er_v == 0.0 && ei_v == 0.0 {
                                return Ok(Value::Complex(
                                    self.algebra.number(1.0, expr.span),
                                    self.algebra.number(0.0, expr.span),
                                ));
                            }
                            if er_v <= 0.0 {
                                return Err(self.algebra.fail(
                                    expr.span,
                                    "0 raised to a complex power with Re(exp) <= 0 is undefined".to_owned(),
                                ));
                            }
                            return Ok(Value::Complex(
                                self.algebra.number(0.0, expr.span),
                                self.algebra.number(0.0, expr.span),
                            ));
                        }
                        let (ln_r, ln_i) = (re_v.hypot(im_v).ln(), im_v.atan2(re_v));
                        let (pr, pi) = (er_v * ln_r - ei_v * ln_i, er_v * ln_i + ei_v * ln_r);
                        return self.complex_unary(expr, "exp", pr, pi);
                    }
                    _ => return Err(self.ill_typed(exp_e.span)),
                };
                self.complex_pow_f64(expr, re_v, im_v, exp_v)
            }
            Value::Tensor(t) => {
                let exp_val = match self.eval(exp_e)? {
                    Value::Int(n) => self.algebra.number(n as f64, exp_e.span),
                    Value::Rat(r) => self.algebra.number(r.to_f64(), exp_e.span),
                    Value::Tensor(et) if et.shape == Shape::Scalar => {
                        et.items.into_iter().next().ok_or_else(|| self.ill_typed(exp_e.span))?
                    }
                    _ => return Err(self.ill_typed(exp_e.span)),
                };
                t.map(|item| self.algebra.power(expr, item, exp_val.clone(), int_exp))
                    .map(Value::Tensor)
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn vector(&mut self, expr: &'a Expr, items: &'a [Expr]) -> Outcome<Value<A::Scalar>> {
        let list_elem = match self.resolved_type(expr.span) {
            Some(ValueType::List(elem)) => Some((**elem).clone()),
            _ => None,
        };
        if items.is_empty() {
            return Ok(Value::List { elem_ty: list_elem, items: Vec::new() });
        }
        if let Some(elem_ty) = list_elem {
            let mut vals = Vec::with_capacity(items.len());
            for item in items {
                vals.push(self.eval_coerced(item, Some(&elem_ty))?);
            }
            return Ok(Value::List { elem_ty: Some(elem_ty), items: vals });
        }
        let vals = items.iter().map(|i| self.eval(i)).collect::<Outcome<Vec<_>>>()?;
        if vals.iter().all(|v| matches!(v, Value::Tensor(_))) {
            let mut shape = Shape::Vector(vals.len());
            let mut components = Vec::with_capacity(vals.len());
            for v in &vals {
                let Value::Tensor(t) = v else { return Err(self.ill_typed(expr.span)) };
                if let Shape::Vector(cols) = t.shape {
                    shape = Shape::Matrix(items.len(), cols);
                }
                components.extend(t.items.iter().cloned());
            }
            if components.len() == shape.size() {
                return Ok(Value::Tensor(Tensor { shape, items: components }));
            }
        }
        Ok(Value::List { elem_ty: None, items: vals })
    }

    pub(crate) fn index(&mut self, expr: &'a Expr, base: &'a Expr, index: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let base_val = self.eval(base)?;
        let pos = self.integer(index)?;
        if pos < 0.0 {
            return Err(self.algebra.fail(expr.span, format!("negative index {pos}")));
        }
        let idx = pos as usize;
        match base_val {
            Value::List { items, .. } => items.get(idx).cloned().ok_or_else(|| {
                self.algebra.fail(expr.span, format!("index {idx} out of bounds for list of length {}", items.len()))
            }),
            Value::Tensor(t) => t.item(idx).map(Value::Tensor).ok_or_else(|| {
                self.algebra.fail(expr.span, format!("{} has no component {pos}", t.shape))
            }),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn tuple_index(&mut self, expr: &'a Expr, base: &'a Expr, index: usize) -> Outcome<Value<A::Scalar>> {
        match self.eval(base)? {
            Value::Tuple(items) => items.get(index).cloned().ok_or_else(|| {
                self.algebra.fail(expr.span, format!("tuple has no field `.{index}`"))
            }),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn field_access(&mut self, expr: &'a Expr, base: &'a Expr, field: &Ident) -> Outcome<Value<A::Scalar>> {
        match self.eval(base)? {
            Value::Tensor(t) => {
                let idx = match field.name.as_str() {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    _ => return Err(self.ill_typed(expr.span)),
                };
                t.item(idx).map(Value::Tensor).ok_or_else(|| {
                    self.algebra.fail(expr.span, format!("{} has no component `{}`", t.shape, field.name))
                })
            }
            Value::Complex(re, im) => match field.name.as_str() {
                "re" => Ok(Value::Tensor(Tensor::scalar(re))),
                "im" => Ok(Value::Tensor(Tensor::scalar(im))),
                _ => Err(self.ill_typed(expr.span)),
            },
            Value::Struct { fields, .. } => fields.get(&field.name).cloned().ok_or_else(|| {
                self.algebra.fail(expr.span, format!("missing field `{}`", field.name))
            }),
            Value::System(sv) => self.eval_system_field(expr, &sv, field),
            Value::Network(net) => self.eval_network_field(expr, &net, field),
            Value::Molecule(mol) => self.eval_molecule_field(expr, &mol, field),
            Value::Species(net, sp) => self.eval_species_field(expr, &net, &sp, field),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn struct_lit(&mut self, name: &Ident, fields: &'a [(Ident, Expr)]) -> Outcome<Value<A::Scalar>> {
        if self.context.models.systems.contains_key(name.name.as_str()) {
            return self.instantiate_system(&name.name, fields, name.span);
        }
        let def = self.context.types.structs.get(&name.name);
        let mut map = BTreeMap::new();
        for (fname, fexpr) in fields {
            let expected = def.and_then(|d| d.field(&fname.name)).and_then(|t| t.as_ref());
            let val = self.eval_coerced(fexpr, expected)?;
            map.insert(fname.name.clone(), val);
        }
        Ok(Value::Struct { name: name.name.clone(), fields: map })
    }

    pub(crate) fn enum_variant(&mut self, enum_name: &Ident, variant: &Ident, args: &'a [Expr]) -> Outcome<Value<A::Scalar>> {
        let def = self.context.types.enums.get(&enum_name.name);
        let expected_tys = def.and_then(|d| d.variant(&variant.name));
        let mut vals = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let expected = expected_tys.and_then(|ts| ts.get(i)).and_then(|t| t.as_ref());
            vals.push(self.eval_coerced(arg, expected)?);
        }
        Ok(Value::Enum {
            name: enum_name.name.clone(),
            variant: variant.name.clone(),
            fields: vals,
        })
    }
}
