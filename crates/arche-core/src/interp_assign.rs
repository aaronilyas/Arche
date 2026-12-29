//! Execution of mutable assignments (`=`, `+=`, `-=`, `*=`, `/=`, `%=`, indexed, field) and list `push`.
//! Inputs: `&AssignTarget`, `Option<BinaryOp>`, `&Expr`; output: `Outcome<()>`.

use crate::algebra::{Algebra, Outcome, Value};
use crate::ast::{AssignTarget, BinaryOp, Expr, ExprKind};
use crate::interp::Interpreter;
use crate::span::Span;
use crate::types::ValueType;

const MAX_LIST_LEN: usize = 1_000_000;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn assign(
        &mut self,
        target: &'a AssignTarget,
        op: Option<BinaryOp>,
        value_expr: &'a Expr,
    ) -> Outcome<()> {
        let var = target.var_ident();
        let idx = match target {
            AssignTarget::Index { index, .. } => {
                let p = self.integer(index)?;
                if p < 0.0 {
                    return Err(self.algebra.fail(index.span, format!("negative index {p}")));
                }
                Some(p as usize)
            }
            _ => None,
        };
        let target_ty = self.target_type(target);
        let new_val = match op {
            Some(bin) => {
                let current = self.read_target(target, idx)?;
                let rhs = self.eval(value_expr)?;
                self.eval_binary_values(value_expr, bin, current, rhs)?
            }
            None => match target_ty.as_ref() {
                Some(ty) => self.eval_coerced(value_expr, Some(ty))?,
                None => {
                    let current = self.read_target(target, idx)?;
                    let raw = self.eval(value_expr)?;
                    self.coerce_matching(value_expr.span, &current, raw)?
                }
            },
        };
        self.write_target(target, idx, new_val, var.span)
    }

    fn target_type(&self, target: &AssignTarget) -> Option<ValueType> {
        let base_ty = self.find_local(&target.var_ident().name)?.ty.as_ref()?;
        match target {
            AssignTarget::Var(_) => Some(base_ty.clone()),
            AssignTarget::Index { .. } => match base_ty {
                ValueType::List(elem) => Some((**elem).clone()),
                _ => None,
            },
            AssignTarget::Field { field, .. } => match base_ty {
                ValueType::Struct(sname) => {
                    self.context.types.structs.get(sname)?.field(&field.name)?.clone()
                }
                _ => None,
            },
        }
    }

    fn coerce_matching(
        &mut self,
        span: Span,
        existing: &Value<A::Scalar>,
        val: Value<A::Scalar>,
    ) -> Outcome<Value<A::Scalar>> {
        match existing {
            Value::Int(_) => self.coerce_value(span, val, &ValueType::Int),
            Value::Rat(_) => self.coerce_value(span, val, &ValueType::Rat),
            Value::Complex(_, _) => {
                self.coerce_value(span, val, &ValueType::Complex(Default::default()))
            }
            _ => Ok(val),
        }
    }

    fn read_target(&self, target: &AssignTarget, idx: Option<usize>) -> Outcome<Value<A::Scalar>> {
        let var = target.var_ident();
        let val = &self
            .find_local(&var.name)
            .ok_or_else(|| self.ill_typed(var.span))?
            .value;
        match target {
            AssignTarget::Var(_) => Ok(val.clone()),
            AssignTarget::Index { .. } => match (val, idx) {
                (Value::List { items, .. }, Some(i)) => items.get(i).cloned().ok_or_else(|| {
                    self.algebra.fail(
                        var.span,
                        format!("index {i} out of bounds for list of length {}", items.len()),
                    )
                }),
                _ => Err(self.ill_typed(var.span)),
            },
            AssignTarget::Field { field, .. } => match val {
                Value::Struct { fields, .. } => fields
                    .get(&field.name)
                    .cloned()
                    .ok_or_else(|| self.ill_typed(field.span)),
                _ => Err(self.ill_typed(var.span)),
            },
        }
    }

    fn write_target(
        &mut self,
        target: &AssignTarget,
        idx: Option<usize>,
        new_val: Value<A::Scalar>,
        span: Span,
    ) -> Outcome<()> {
        let var_name = target.var_ident().name.as_str();
        let locals = self.locals.get_mut(self.frame..).unwrap_or_default();
        let Some(local) = locals.iter_mut().rev().find(|l| l.name == var_name) else {
            return Err(self.ill_typed(span));
        };
        match target {
            AssignTarget::Var(_) => local.value = new_val,
            AssignTarget::Index { .. } => {
                let (Value::List { items, .. }, Some(i)) = (&mut local.value, idx) else {
                    return Err(self.ill_typed(span));
                };
                let len = items.len();
                let Some(elem) = items.get_mut(i) else {
                    return Err(self.algebra.fail(span, format!("index {i} out of bounds for list of length {len}")));
                };
                *elem = new_val;
            }
            AssignTarget::Field { field, .. } => {
                let Value::Struct { fields, .. } = &mut local.value else {
                    return Err(self.ill_typed(span));
                };
                fields.insert(field.name.clone(), new_val);
            }
        }
        Ok(())
    }

    pub(crate) fn exec_push(&mut self, expr: &'a Expr) -> Outcome<()> {
        let (var_name, item_expr) = match &expr.kind {
            ExprKind::MethodCall(mc) if mc.method.name == "push" && mc.args.len() == 1 => {
                let ExprKind::Symbol(name) = &mc.receiver.kind else {
                    return Err(self.ill_typed(expr.span));
                };
                (name.as_str(), &mc.args[0])
            }
            ExprKind::Call { function, args } if function.name == "push" && args.len() == 2 => {
                let ExprKind::Symbol(name) = &args[0].kind else {
                    return Err(self.ill_typed(expr.span));
                };
                (name.as_str(), &args[1])
            }
            _ => return Err(self.ill_typed(expr.span)),
        };
        let elem_ty = self.find_local(var_name).and_then(|l| match (&l.ty, &l.value) {
            (Some(ValueType::List(elem)), _) => Some((**elem).clone()),
            (_, Value::List { elem_ty: Some(elem), .. }) => Some(elem.clone()),
            _ => None,
        });
        let item = if let Some(ty) = elem_ty.as_ref() {
            self.eval_coerced(item_expr, Some(ty))?
        } else {
            let sample = self.find_local(var_name).and_then(|l| match &l.value {
                Value::List { items, .. } => items.first().cloned(),
                _ => None,
            });
            let raw = self.eval(item_expr)?;
            match &sample {
                Some(existing) => self.coerce_matching(item_expr.span, existing, raw)?,
                None => raw,
            }
        };
        let locals = self.locals.get_mut(self.frame..).unwrap_or_default();
        let Some(local) = locals.iter_mut().rev().find(|l| l.name == var_name) else {
            return Err(self.ill_typed(expr.span));
        };
        let Value::List { items, .. } = &mut local.value else {
            return Err(self.ill_typed(expr.span));
        };
        if items.len() >= MAX_LIST_LEN {
            return Err(self
                .algebra
                .exhausted(expr.span, format!("list exceeds maximum length {MAX_LIST_LEN}")));
        }
        items.push(item);
        Ok(())
    }
}
