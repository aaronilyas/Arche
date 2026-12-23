//! The interpreter for type-checked expressions, generic over the arithmetic: numbers when a program runs,
//! symbolic terms when a system is lowered. Inputs: `&Expr`, `Context`, `Algebra`; output: `Outcome<Value<S>>`.

use crate::algebra::{combine, Algebra, Outcome, Tensor, Value};
use crate::ast::{CmpOp, Expr, ExprKind, LogicOp};
use crate::eval::Halt;
use crate::geometry::Geometry;
use crate::signature::Context;
use crate::span::Span;
use crate::types::Shape;

/// Deepest nesting of expressions, blocks, and calls while running, which bounds the use of the native stack.
const MAX_DEPTH: usize = 300;

/// Calls are evaluated in `interp_call`, and blocks and statements executed in `interp_block`.
pub struct Interpreter<'a, A: Algebra> {
    pub context: Context<'a>,
    pub algebra: A,
    pub geometry: Geometry,
    /// The variables of all active calls, innermost last.
    pub locals: Vec<(&'a str, Value<A::Scalar>)>,
    /// Where the variables of the current call start.
    pub frame: usize,
    /// How many blocks are being executed; outside of all blocks, names are global.
    pub blocks: usize,
    pub steps: usize,
    depth: usize,
}

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub const fn new(context: Context<'a>, algebra: A, geometry: Geometry) -> Self {
        Self {
            context,
            algebra,
            geometry,
            locals: Vec::new(),
            frame: 0,
            blocks: 0,
            steps: 0,
            depth: 0,
        }
    }

    /// Evaluates `expr`, whose type must have been checked.
    pub fn eval(&mut self, expr: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let result = self.nested(expr.span, |interpreter| interpreter.node(expr));
        self.settle(expr, result)
    }

    /// Runs `inner` one level deeper, unless that is too deep.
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

    /// Lets the algebra replace a value it cannot express, unless it depends on local variables, and counts
    /// the components of the result as steps.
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
        let size = match &value {
            Value::Tensor(tensor) => tensor.items.len(),
            Value::Bool(_) => 1,
        };
        self.charge(size, expr.span)?;
        Ok(value)
    }

    /// Counts `steps` towards the limit.
    pub fn charge(&mut self, steps: usize, span: Span) -> Outcome<()> {
        self.steps = self.steps.saturating_add(steps);
        if self.steps <= A::MAX_STEPS {
            return Ok(());
        }
        let reason = format!("the run needs more than {} steps", A::MAX_STEPS);
        Err(self.algebra.exhausted(span, reason))
    }

    /// Only dispatches, as its stack frame is repeated at every level of nesting.
    fn node(&mut self, expr: &'a Expr) -> Outcome<Value<A::Scalar>> {
        match &expr.kind {
            ExprKind::Literal { value, unit } => {
                let scalar = self.algebra.literal(expr, *value, unit.as_ref());
                scalar.map(|scalar| Value::Tensor(Tensor::scalar(scalar)))
            }
            ExprKind::Bool(value) => Ok(Value::Bool(*value)),
            ExprKind::Symbol(name) => self.symbol(expr, name),
            ExprKind::Neg(inner) => self.negate(expr, inner),
            ExprKind::Not(inner) => self.truth(inner).map(|value| Value::Bool(!value)),
            ExprKind::Binary { .. } => self.binary(expr),
            ExprKind::Pow { base, exponent } => self.power(expr, base, *exponent),
            ExprKind::Call { function, args } => self.call(expr, function, args),
            ExprKind::Compare { op, lhs, rhs } => self.compare(*op, lhs, rhs).map(Value::Bool),
            ExprKind::Logic { .. } => self.logic(expr).map(Value::Bool),
            ExprKind::Vector(items) => self.vector(expr, items),
            ExprKind::Index { base, index } => self.index(expr, base, index),
            ExprKind::If(branches) => self.branch_value(expr, branches),
        }
    }

    fn negate(&mut self, expr: &Expr, inner: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let operand = self.tensor(inner)?;
        let negated = operand.map(|item| self.algebra.negate(expr, item));
        negated.map(Value::Tensor)
    }

    fn power(&mut self, expr: &Expr, base: &'a Expr, by: i8) -> Outcome<Value<A::Scalar>> {
        let base = self.tensor(base)?;
        let power = base.map(|item| self.algebra.power(expr, item, by));
        power.map(Value::Tensor)
    }

    /// Runs along `a + b + c + ...` without recursion, as such chains are the only way to nest deeply.
    fn binary(&mut self, expr: &'a Expr) -> Outcome<Value<A::Scalar>> {
        let mut chain = Vec::new();
        let mut first = expr;
        while let ExprKind::Binary { op, lhs, rhs } = &first.kind {
            chain.push((first, *op, rhs));
            first = lhs;
        }
        let mut value = self.eval(first)?;
        for (node, op, rhs) in chain.into_iter().rev() {
            let Value::Tensor(lhs) = value else {
                return Err(self.ill_typed(node.span));
            };
            let rhs = self.tensor(rhs)?;
            let result = combine(&mut self.algebra, node, op, lhs, rhs);
            value = self.settle(node, result.map(Value::Tensor))?;
        }
        Ok(value)
    }

    /// Runs along `a && b || c ...`. The right side is only evaluated if it matters, so that
    /// `x != 0 && 1 / x > 2` is safe.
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
        let locals = self.locals.get(self.frame..).unwrap_or_default();
        match locals.iter().rev().find(|(local, _)| *local == name) {
            Some((_, value)) => Ok(value.clone()),
            None => self.algebra.free(expr, name),
        }
    }

    pub fn tensor(&mut self, expr: &'a Expr) -> Outcome<Tensor<A::Scalar>> {
        match self.eval(expr)? {
            Value::Tensor(tensor) => Ok(tensor),
            Value::Bool(_) => Err(self.ill_typed(expr.span)),
        }
    }

    pub fn truth(&mut self, expr: &'a Expr) -> Outcome<bool> {
        match self.eval(expr)? {
            Value::Bool(value) => Ok(value),
            Value::Tensor(_) => Err(self.ill_typed(expr.span)),
        }
    }

    /// Evaluates an integer: an index or the bound of a range.
    pub fn integer(&mut self, expr: &'a Expr) -> Outcome<f64> {
        let scalar = self.scalar(expr)?;
        let value = self.algebra.concrete(expr, &scalar)?.value;
        // Integers up to this size are exact.
        if value.fract() != 0.0 || value.abs() > 9e15 {
            return Err(self
                .algebra
                .fail(expr.span, format!("{value} is not an integer")));
        }
        Ok(value)
    }

    fn scalar(&mut self, expr: &'a Expr) -> Outcome<A::Scalar> {
        let tensor = self.tensor(expr)?;
        match (tensor.shape, tensor.items.into_iter().next()) {
            (Shape::Scalar, Some(scalar)) => Ok(scalar),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn compare(&mut self, op: CmpOp, lhs: &'a Expr, rhs: &'a Expr) -> Outcome<bool> {
        match (self.eval(lhs)?, self.eval(rhs)?) {
            (Value::Bool(a), Value::Bool(b)) => Ok((a == b) == (op == CmpOp::Eq)),
            (Value::Tensor(a), Value::Tensor(b)) => {
                let (Some(a), Some(b)) = (a.items.first(), b.items.first()) else {
                    return Err(self.ill_typed(lhs.span));
                };
                let a = self.algebra.concrete(lhs, a)?.value;
                let b = self.algebra.concrete(rhs, b)?.value;
                Ok(match op {
                    CmpOp::Lt => a < b,
                    CmpOp::Le => a <= b,
                    CmpOp::Gt => a > b,
                    CmpOp::Ge => a >= b,
                    CmpOp::Eq => a == b,
                    CmpOp::Ne => a != b,
                })
            }
            _ => Err(self.ill_typed(rhs.span)),
        }
    }

    fn vector(&mut self, expr: &'a Expr, items: &'a [Expr]) -> Outcome<Value<A::Scalar>> {
        let mut shape = Shape::Vector(items.len());
        let mut components = Vec::with_capacity(items.len());
        for item in items {
            let item = self.tensor(item)?;
            if let Shape::Vector(cols) = item.shape {
                shape = Shape::Matrix(items.len(), cols);
            }
            components.extend(item.items);
        }
        if components.len() != shape.size() {
            return Err(self.ill_typed(expr.span));
        }
        Ok(Value::Tensor(Tensor {
            shape,
            items: components,
        }))
    }

    fn index(
        &mut self,
        expr: &'a Expr,
        base: &'a Expr,
        index: &'a Expr,
    ) -> Outcome<Value<A::Scalar>> {
        let base = self.tensor(base)?;
        let position = self.integer(index)?;
        let item = if position < 0.0 {
            None
        } else {
            base.item(position as usize)
        };
        item.map(Value::Tensor).ok_or_else(|| {
            let reason = format!("{} has no component {position}", base.shape);
            self.algebra.fail(expr.span, reason)
        })
    }

    /// Unreachable for checked programs, but reported rather than assumed.
    pub fn ill_typed(&self, span: Span) -> Halt {
        self.algebra
            .fail(span, "operands have the wrong type".to_owned())
    }
}
