//! Execution of `while` loops, `for` loops (range and collection), and `match` arms with fuel limits.
//! Inputs: loop/match AST nodes on `Interpreter`; output: `Outcome<Flow<A::Scalar>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{Block, Expr, ExprKind, ForSource, Ident, MatchArm, Pattern};
use crate::interp::Interpreter;
use crate::interp_block::Flow;
use crate::interp_cmp::i64_eq_f64;
use crate::span::Span;
use crate::types::ValueType;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub(crate) fn exec_while(
        &mut self,
        span: Span,
        condition: &'a Expr,
        body: &'a Block,
    ) -> Outcome<Flow<A::Scalar>> {
        while self.truth(condition)? {
            self.charge(1, span)?;
            match self.block(body)? {
                Flow::End(_) | Flow::Continue => {}
                Flow::Break => break,
                Flow::Return(v) => return Ok(Flow::Return(v)),
            }
        }
        Ok(Flow::End(None))
    }

    pub(crate) fn exec_for(
        &mut self,
        span: Span,
        counter: &'a Ident,
        source: &'a ForSource,
        body: &'a Block,
    ) -> Outcome<Flow<A::Scalar>> {
        match source {
            ForSource::Range { start, end } => self.exec_for_range(span, counter, start, end, body),
            ForSource::Iterable(expr) => {
                let (elem_ty, items): (Option<ValueType>, Vec<Value<A::Scalar>>) = match self.eval(expr)? {
                    Value::List { elem_ty, items } => {
                        let ty = elem_ty.or_else(|| self.resolved_type(counter.span).cloned());
                        (ty, items)
                    }
                    Value::Tensor(t) => (
                        self.resolved_type(counter.span).cloned(),
                        t.items.into_iter().map(|s| Value::Tensor(Tensor::scalar(s))).collect(),
                    ),
                    _ => return Err(self.ill_typed(expr.span)),
                };
                for item in items {
                    self.charge(1, span)?;
                    let ty = elem_ty.clone().or_else(|| self.shallow_value_type(&item));
                    self.push_local(&counter.name, item, ty);
                    let res = self.block(body);
                    self.locals.pop();
                    match res? {
                        Flow::End(_) | Flow::Continue => {}
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                    }
                }
                Ok(Flow::End(None))
            }
        }
    }

    fn exec_for_range(
        &mut self,
        span: Span,
        counter: &'a Ident,
        start: &'a Expr,
        end: &'a Expr,
        body: &'a Block,
    ) -> Outcome<Flow<A::Scalar>> {
        let is_int = matches!(self.resolved_type(counter.span), Some(ValueType::Int));
        let (sv, ev) = (self.eval(start)?, self.eval(end)?);
        if is_int || matches!(sv, Value::Int(_)) || matches!(ev, Value::Int(_)) {
            let s = self.scalar_to_i64(start, sv)?;
            let e = self.scalar_to_i64(end, ev)?;
            return self.run_int_range(span, counter, s, e, body);
        }
        let s = match sv {
            Value::Tensor(t) => self.algebra.concrete(start, t.items.first().ok_or_else(|| self.ill_typed(start.span))?)?.value,
            _ => return Err(self.ill_typed(start.span)),
        };
        let e = match ev {
            Value::Tensor(t) => self.algebra.concrete(end, t.items.first().ok_or_else(|| self.ill_typed(end.span))?)?.value,
            _ => return Err(self.ill_typed(end.span)),
        };
        if s.fract() != 0.0 || e.fract() != 0.0 || s.abs() > 9e15 || e.abs() > 9e15 {
            return Err(self.algebra.fail(span, "for range bounds must be integers".to_owned()));
        }
        let mut i = s;
        while i < e {
            self.charge(1, span)?;
            let v = Value::Tensor(Tensor::scalar(self.algebra.number(i, counter.span)));
            self.push_local(&counter.name, v, None);
            let res = self.block(body);
            self.locals.pop();
            match res? {
                Flow::End(_) | Flow::Continue => {}
                Flow::Break => break,
                Flow::Return(v) => return Ok(Flow::Return(v)),
            }
            i += 1.0;
        }
        Ok(Flow::End(None))
    }

    fn run_int_range(
        &mut self,
        span: Span,
        counter: &'a Ident,
        s: i64,
        e: i64,
        body: &'a Block,
    ) -> Outcome<Flow<A::Scalar>> {
        let mut i = s;
        while i < e {
            self.charge(1, span)?;
            self.push_local(&counter.name, Value::Int(i), Some(ValueType::Int));
            let res = self.block(body);
            self.locals.pop();
            match res? {
                Flow::End(_) | Flow::Continue => {}
                Flow::Break => break,
                Flow::Return(v) => return Ok(Flow::Return(v)),
            }
            i = i
                .checked_add(1)
                .ok_or_else(|| self.algebra.fail(span, "loop counter overflow".to_owned()))?;
        }
        Ok(Flow::End(None))
    }

    pub(crate) fn exec_match_expected(
        &mut self,
        span: Span,
        scrutinee: &'a Expr,
        arms: &'a [MatchArm],
        expected: Option<&ValueType>,
    ) -> Outcome<Flow<A::Scalar>> {
        let target = self.eval(scrutinee)?;
        let scrutinee_ty = self
            .resolved_type(scrutinee.span)
            .cloned()
            .or_else(|| self.shallow_value_type(&target));
        for arm in arms {
            let outer = self.locals.len();
            let matched = match (&arm.pattern, &target) {
                (Pattern::Wildcard, _) => true,
                (Pattern::Ident(id), val) => {
                    let ty = self.resolved_type(id.span).cloned().or_else(|| scrutinee_ty.clone());
                    self.push_local(&id.name, val.clone(), ty);
                    true
                }
                (Pattern::Bool(p), Value::Bool(v)) => p == v,
                (Pattern::Int(p), Value::Int(v)) => p == v,
                (Pattern::Int(p), Value::Tensor(t)) if t.items.len() == 1 => {
                    let v = self.algebra.concrete(scrutinee, &t.items[0])?.value;
                    i64_eq_f64(*p, v)
                }
                (
                    Pattern::EnumVariant { enum_name, variant, bindings },
                    Value::Enum { name, variant: vname, fields },
                ) if enum_name.name == *name
                    && variant.name == *vname
                    && bindings.len() == fields.len() =>
                {
                    let field_tys = self
                        .context
                        .types
                        .enums
                        .get(&enum_name.name)
                        .and_then(|e| e.variant(&variant.name));
                    for (i, (b, fval)) in bindings.iter().zip(fields).enumerate() {
                        if b.name != "_" {
                            let fty = field_tys
                                .and_then(|ts| ts.get(i))
                                .and_then(|t| t.clone())
                                .or_else(|| self.shallow_value_type(fval));
                            self.push_local(&b.name, fval.clone(), fty);
                        }
                    }
                    true
                }
                _ => false,
            };
            if matched {
                let res = match &arm.body.kind {
                    ExprKind::Block(block) => self.block_expected(block, expected),
                    _ => self.eval_coerced(&arm.body, expected).map(|v| Flow::End(Some(v))),
                };
                self.locals.truncate(outer);
                return res;
            }
            self.locals.truncate(outer);
        }
        Err(self.algebra.fail(span, "non-exhaustive match at runtime".to_owned()))
    }
}
