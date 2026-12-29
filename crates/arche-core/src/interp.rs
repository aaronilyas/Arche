//! Interpreter entry point for type-checked expressions, generic over `Algebra` (`Numeric` or `Symbolic`).
//! Inputs: `&Expr`, `Context`, `Algebra`; output: `Outcome<Value<S>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{Expr, ExprKind, LogicOp};
use crate::eval::Halt;
use crate::geometry::Geometry;
use crate::rational::Rat;
use crate::signature::Context;
use crate::span::Span;
use crate::type_table::TypeTable;
use crate::types::{Shape, ValueType};
use std::borrow::Cow;

/// Deepest nesting of expressions, blocks, and calls while running, bounding native stack use.
const MAX_DEPTH: usize = 300;

/// One local variable slot, carrying its runtime value and resolved static type when known.
pub struct Local<'a, S> {
    pub name: Cow<'a, str>,
    pub value: Value<S>,
    pub ty: Option<ValueType>,
}

/// Calls live in `interp_call`/`interp_cast`, blocks/loops/assign in `interp_block`/`interp_loop`/`interp_assign`,
/// composites/pow in `interp_expr`, typed arithmetic/complex/cmp in `interp_ops`/`interp_complex`/`interp_cmp`.
pub struct Interpreter<'a, A: Algebra> {
    pub context: Context<'a>,
    pub local_types: Option<&'a TypeTable>,
    pub algebra: A,
    pub geometry: Geometry,
    pub locals: Vec<Local<'a, A::Scalar>>,
    pub current_return: Option<ValueType>,
    pub frame: usize,
    pub blocks: usize,
    remaining: usize,
    pub max_steps: usize,
    depth: usize,
}

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub const fn new(context: Context<'a>, algebra: A, geometry: Geometry) -> Self {
        Self {
            context,
            local_types: None,
            algebra,
            geometry,
            locals: Vec::new(),
            current_return: None,
            frame: 0,
            blocks: 0,
            remaining: A::MAX_STEPS,
            max_steps: A::MAX_STEPS,
            depth: 0,
        }
    }

    pub const fn with_local_types(mut self, types: &'a TypeTable) -> Self {
        self.local_types = Some(types);
        self
    }

    pub(crate) fn resolved_type(&self, span: Span) -> Option<&ValueType> {
        self.local_types
            .and_then(|t| t.get(span))
            .or_else(|| self.context.expr_types.get(span))
    }

    pub(crate) fn push_local(&mut self, name: &'a str, value: Value<A::Scalar>, ty: Option<ValueType>) {
        self.locals.push(Local { name: Cow::Borrowed(name), value, ty });
    }

    pub(crate) fn push_owned_local(&mut self, name: String, value: Value<A::Scalar>, ty: Option<ValueType>) {
        self.locals.push(Local { name: Cow::Owned(name), value, ty });
    }

    pub(crate) fn find_local(&self, name: &str) -> Option<&Local<'a, A::Scalar>> {
        self.locals
            .get(self.frame..)?
            .iter()
            .rev()
            .find(|local| local.name.as_ref() == name)
    }

    pub const fn with_step_limit(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self.remaining = max_steps;
        self
    }

    pub fn eval(&mut self, expr: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let result = self.nested(expr.span, |interpreter| interpreter.node(expr));
        self.settle(expr, result)
    }

    pub fn nested<T>(
        &mut self,
        span: Span,
        inner: impl FnOnce(&mut Self) -> Outcome<T>,
    ) -> Outcome<T> {
        if self.depth >= MAX_DEPTH {
            let reason = format!("calls are nested more than {MAX_DEPTH} levels deep");
            return Err(self.algebra.exhausted(span, reason));
        }
        self.depth += 1;
        let result = inner(self);
        self.depth -= 1;
        result
    }

    fn settle(
        &mut self,
        expr: &Expr,
        result: Outcome<Value<A::Scalar>>,
    ) -> Outcome<Value<A::Scalar>> {
        let value = match result {
            Err(Halt::Irreducible) if self.blocks == 0 => {
                self.algebra.recover(expr, self.geometry)?
            }
            result => result?,
        };
        let value = match self.resolved_type(expr.span).cloned() {
            Some(target) => self.coerce_shallow(expr.span, value, &target)?,
            None => value,
        };
        self.charge(value.step_size(), expr.span)?;
        Ok(value)
    }

    pub fn charge(&mut self, steps: usize, span: Span) -> Outcome<()> {
        if let Some(left) = self.remaining.checked_sub(steps) {
            self.remaining = left;
            return Ok(());
        }
        self.remaining = 0;
        let reason = format!("the run needs more than {} steps", self.max_steps);
        Err(self.algebra.exhausted(span, reason))
    }

    fn node(&mut self, expr: &'a Expr) -> Outcome<Value<A::Scalar>> {
        match &expr.kind {
            ExprKind::Literal { value, raw_int, unit } => {
                if unit.is_none() {
                    if let Some(n) = *raw_int {
                        match self.resolved_type(expr.span) {
                            Some(ValueType::Int) => return Ok(Value::Int(n)),
                            Some(ValueType::Rat) => {
                                return Ok(Value::Rat(Rat::from_int(i128::from(n))));
                            }
                            Some(ValueType::Complex(_)) => {
                                return Ok(Value::Complex(
                                    self.algebra.number(*value, expr.span),
                                    self.algebra.number(0.0, expr.span),
                                ));
                            }
                            _ => {}
                        }
                    }
                }
                let scalar = self.algebra.literal(expr, *value, unit.as_ref());
                scalar.map(|scalar| Value::Tensor(Tensor::scalar(scalar)))
            }
            ExprKind::Bool(value) => Ok(Value::Bool(*value)),
            ExprKind::Symbol(name) => self.symbol(expr, name),
            ExprKind::Neg(inner) => self.negate(expr, inner),
            ExprKind::Not(inner) => self.truth(inner).map(|value| Value::Bool(!value)),
            ExprKind::Binary { .. } => self.binary(expr),
            ExprKind::Pow { base, exponent } => self.eval_pow(expr, base, exponent),
            ExprKind::Call { function, args } => self.call(expr, function, args),
            ExprKind::CallExpr(ce) => self.eval_call_expr(expr, &ce.callee, &ce.args),
            ExprKind::MethodCall(mc) => self.method_call(expr, &mc.receiver, &mc.method, &mc.args),
            ExprKind::Closure(cl) => self.eval_closure(expr, cl),
            ExprKind::Compare { op, lhs, rhs } => {
                let (a, b) = (self.eval(lhs)?, self.eval(rhs)?);
                self.compare_values(*op, lhs, rhs, a, b).map(Value::Bool)
            }
            ExprKind::Logic { .. } => self.logic(expr).map(Value::Bool),
            ExprKind::Vector(items) => self.vector(expr, items),
            ExprKind::Tuple(items) => {
                let vals = items.iter().map(|i| self.eval(i)).collect::<Outcome<_>>()?;
                Ok(Value::Tuple(vals))
            }
            ExprKind::Index { base, index } => self.index(expr, base, index),
            ExprKind::TupleIndex { base, index } => self.tuple_index(expr, base, *index),
            ExprKind::Field(f) => self.field_access(expr, &f.base, &f.field),
            ExprKind::StructLit(sl) => self.struct_lit(&sl.name, &sl.fields),
            ExprKind::EnumVariant(ev) => self.enum_variant(&ev.enum_name, &ev.variant, &ev.args),
            ExprKind::If(branches) => self.branch_value(expr, branches),
            ExprKind::Match(m) => self.match_value(expr, &m.scrutinee, &m.arms),
            ExprKind::Block(block) => self.block_value(expr, block),
            ExprKind::Derive(db) => self.derive_value_expected(db, None),
        }
    }

    fn negate(&mut self, expr: &Expr, inner: &'a Expr) -> Outcome<Value<A::Scalar>> {
        match self.eval(inner)? {
            Value::Int(n) => n
                .checked_neg()
                .map(Value::Int)
                .ok_or_else(|| self.algebra.fail(expr.span, "integer overflow".to_owned())),
            Value::Rat(r) => r
                .neg()
                .map(Value::Rat)
                .ok_or_else(|| self.algebra.fail(expr.span, "rational overflow".to_owned())),
            Value::Complex(re, im) => Ok(Value::Complex(
                self.algebra.negate(expr, re)?,
                self.algebra.negate(expr, im)?,
            )),
            Value::Tensor(t) => t.map(|item| self.algebra.negate(expr, item)).map(Value::Tensor),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn binary(&mut self, expr: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let mut chain = Vec::new();
        let mut first = expr;
        while let ExprKind::Binary { op, lhs, rhs } = &first.kind {
            chain.push((first, *op, rhs));
            first = lhs;
        }
        let mut value = self.eval(first)?;
        let len = chain.len();
        for (idx, (node, op, rhs)) in chain.into_iter().rev().enumerate() {
            let rhs_val = self.eval(rhs)?;
            let result = self.eval_binary_values(node, op, value, rhs_val);
            value = if idx + 1 < len { self.settle(node, result)? } else { result? };
        }
        Ok(value)
    }

    fn logic(&mut self, expr: &'a Expr) -> Outcome<bool> {
        let mut chain = Vec::new();
        let mut first = expr;
        while let ExprKind::Logic { op, lhs, rhs } = &first.kind {
            chain.push((*op, rhs));
            first = lhs;
        }
        let mut value = self.truth(first)?;
        for (op, rhs) in chain.into_iter().rev() {
            if value == (op == LogicOp::And) {
                value = self.truth(rhs)?;
            }
        }
        Ok(value)
    }

    fn symbol(&mut self, expr: &'a Expr, name: &str) -> Outcome<Value<A::Scalar>> {
        if let Some(local) = self.find_local(name) {
            return Ok(local.value.clone());
        }
        if self.context.functions.contains_key(name) {
            return Ok(Value::FnRef(name.to_owned()));
        }
        if self.context.models.systems.contains_key(name) {
            return self.instantiate_system(name, &[], expr.span);
        }
        if self.context.models.networks.contains_key(name) {
            return Ok(Value::Network(name.to_owned()));
        }
        if self.context.models.molecules.contains_key(name) {
            return Ok(Value::Molecule(name.to_owned()));
        }
        self.algebra.free(expr, name)
    }

    pub fn tensor(&mut self, expr: &'a Expr) -> Outcome<Tensor<A::Scalar>> {
        match self.eval(expr)? {
            Value::Tensor(tensor) => Ok(tensor),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub fn truth(&mut self, expr: &'a Expr) -> Outcome<bool> {
        match self.eval(expr)? {
            Value::Bool(value) => Ok(value),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub fn integer(&mut self, expr: &'a Expr) -> Outcome<f64> {
        match self.eval(expr)? {
            Value::Int(n) => Ok(n as f64),
            Value::Tensor(t) if t.shape == Shape::Scalar => {
                let s = t.items.first().ok_or_else(|| self.ill_typed(expr.span))?;
                let value = self.algebra.concrete(expr, s)?.value;
                if value.fract() != 0.0 || value.abs() > 9e15 {
                    return Err(self.algebra.fail(expr.span, format!("{value} is not an integer")));
                }
                Ok(value)
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub fn ill_typed(&self, span: Span) -> Halt {
        self.algebra.fail(span, "operands have the wrong type".to_owned())
    }
}
