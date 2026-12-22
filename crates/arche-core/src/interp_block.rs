//! Execution of calls, blocks, and statements by the interpreter, with a cap on the number of steps.
//! Inputs: `&Signature` with argument `Value`s, `&Block`, `&Stmt`; outputs: `Outcome<Value<S>>` and `Outcome<Flow<S>>`.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{Block, Branches, Expr, ExprKind, Ident, Stmt, StmtKind};
use crate::interp::Interpreter;
use crate::signature::Signature;
use crate::span::Span;

/// How a block ended.
enum Flow<S> {
    /// At its end, with the value of its last expression if it has one.
    End(Option<Value<S>>),
    /// At a `return`.
    Return(Value<S>),
}

impl<'a, A: Algebra> Interpreter<'a, A> {
    /// Calls a user-defined function with one value per parameter.
    pub fn invoke(
        &mut self,
        signature: &'a Signature<'a>,
        args: Vec<Value<A::Scalar>>,
        span: Span,
    ) -> Outcome<Value<A::Scalar>> {
        self.charge(1, span)?;
        let base = self.locals.len();
        let frame = std::mem::replace(&mut self.frame, base);
        let geometry = std::mem::replace(&mut self.geometry, signature.geometry);
        let names = signature.decl.params.iter();
        let params = names.map(|param| param.name.name.as_str());
        self.locals.extend(params.zip(args));
        let result = self.block(&signature.decl.body);
        self.locals.truncate(base);
        self.frame = frame;
        self.geometry = geometry;
        match result? {
            Flow::End(Some(value)) | Flow::Return(value) => Ok(value),
            Flow::End(None) => Err(self.ill_typed(span)),
        }
    }

    /// The value of an `if` expression.
    pub fn branch_value(
        &mut self,
        expr: &'a Expr,
        branches: &'a Branches,
    ) -> Outcome<Value<A::Scalar>> {
        match self.branch(branches)? {
            Flow::End(Some(value)) => Ok(value),
            Flow::End(None) | Flow::Return(_) => Err(self.ill_typed(expr.span)),
        }
    }

    fn branch(&mut self, branches: &'a Branches) -> Outcome<Flow<A::Scalar>> {
        if self.truth(&branches.condition)? {
            return self.block(&branches.then);
        }
        let otherwise = branches.otherwise.as_ref();
        otherwise.map_or(Ok(Flow::End(None)), |block| self.block(block))
    }

    /// Runs a block; its variables disappear at its end, even after an error.
    fn block(&mut self, block: &'a Block) -> Outcome<Flow<A::Scalar>> {
        let outer = self.locals.len();
        self.blocks += 1;
        let result = self.nested(block.span, |interpreter| interpreter.run(block));
        self.blocks -= 1;
        self.locals.truncate(outer);
        result
    }

    fn run(&mut self, block: &'a Block) -> Outcome<Flow<A::Scalar>> {
        for statement in &block.statements {
            if let Flow::Return(value) = self.statement(statement)? {
                return Ok(Flow::Return(value));
            }
        }
        let Some(tail) = &block.tail else {
            return Ok(Flow::End(None));
        };
        match &tail.kind {
            // Unlike elsewhere in an expression, the branches may return.
            ExprKind::If(branches) => self.branch(branches),
            _ => Ok(Flow::End(Some(self.eval(tail)?))),
        }
    }

    fn statement(&mut self, statement: &'a Stmt) -> Outcome<Flow<A::Scalar>> {
        self.charge(1, statement.span)?;
        match &statement.kind {
            StmtKind::Let { name, value, .. } => {
                let value = self.eval(value)?;
                self.locals.push((&name.name, value));
            }
            StmtKind::Assign { name, value } => {
                let value = self.eval(value)?;
                self.assign(name, value)?;
            }
            StmtKind::If(branches) => return self.branch(branches),
            StmtKind::For {
                counter,
                start,
                end,
                body,
            } => return self.repeat(statement.span, counter, start, end, body),
            StmtKind::Return(value) => return Ok(Flow::Return(self.eval(value)?)),
        }
        Ok(Flow::End(None))
    }

    fn assign(&mut self, name: &Ident, value: Value<A::Scalar>) -> Outcome<()> {
        let locals = self.locals.get_mut(self.frame..).unwrap_or_default();
        let mut newest = locals.iter_mut().rev();
        match newest.find(|(local, _)| *local == name.name) {
            Some((_, variable)) => {
                *variable = value;
                Ok(())
            }
            None => Err(self.ill_typed(name.span)),
        }
    }

    fn repeat(
        &mut self,
        span: Span,
        counter: &'a Ident,
        start: &'a Expr,
        end: &'a Expr,
        body: &'a Block,
    ) -> Outcome<Flow<A::Scalar>> {
        let (start, end) = (self.integer(start)?, self.integer(end)?);
        // Every iteration takes a step, so a loop that is too long need not be started.
        if end - start > A::MAX_STEPS as f64 {
            self.charge(A::MAX_STEPS, span)?;
        }
        let mut index = start;
        while index < end {
            self.charge(1, span)?;
            let value = Tensor::scalar(self.algebra.number(index, counter.span));
            self.locals.push((&counter.name, Value::Tensor(value)));
            let result = self.block(body);
            self.locals.pop();
            if let Flow::Return(value) = result? {
                return Ok(Flow::Return(value));
            }
            index += 1.0;
        }
        Ok(Flow::End(None))
    }
}
