//! Execution of function invocations, blocks, branches, and statement dispatch by the interpreter.
//! Inputs: `&Signature` with arguments, `&Block`, `&Stmt`; outputs: `Outcome<Value<S>>` and `Outcome<Flow<S>>`.

use crate::algebra::{Algebra, Outcome, Value};
use crate::ast::{
    Block, Branches, DeriveBody, DeriveStepKind, Expr, ExprKind, LetTarget, MatchArm, Stmt,
    StmtKind,
};
use crate::interp::Interpreter;
use crate::parse_derive::symbolic_only_step_indices;
use crate::signature::Signature;
use crate::span::Span;
use crate::types::ValueType;

pub(crate) enum Flow<S> {
    End(Option<Value<S>>),
    Return(Value<S>),
    Break,
    Continue,
}

impl<'a, A: Algebra> Interpreter<'a, A> {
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
        let prev_ret = std::mem::replace(&mut self.current_return, signature.returns.clone());
        for ((param, ty), arg) in signature
            .decl
            .params
            .iter()
            .zip(&signature.params)
            .zip(args)
        {
            self.push_local(&param.name.name, arg, ty.clone());
        }
        let result = match self.check_runtime_contracts(signature, span) {
            Ok(()) => self.block_expected(&signature.decl.body, signature.returns.as_ref()),
            Err(err) => Err(err),
        };
        let value = match result {
            Ok(Flow::End(Some(value)) | Flow::Return(value)) => {
                let coerced = match &signature.returns {
                    Some(ret_ty) => self.coerce_value(span, value, ret_ty),
                    None => Ok(value),
                };
                match coerced {
                    Ok(val) => {
                        let has_ensures = signature
                            .decl
                            .contracts
                            .iter()
                            .any(|c| c.kind == crate::ast::ConstraintKind::Ensures);
                        if has_ensures {
                            self.push_local("result", val.clone(), signature.returns.clone());
                            let mut post = Ok(());
                            for c in &signature.decl.contracts {
                                if c.kind == crate::ast::ConstraintKind::Ensures {
                                    if let Err(err) = self.eval_contract_constraint(c, span) {
                                        post = Err(err);
                                        break;
                                    }
                                }
                            }
                            post.map(|()| val)
                        } else {
                            Ok(val)
                        }
                    }
                    Err(err) => Err(err),
                }
            }
            Ok(_) => Err(self.ill_typed(span)),
            Err(err) => Err(err),
        };
        self.locals.truncate(base);
        self.frame = frame;
        self.geometry = geometry;
        self.current_return = prev_ret;
        value
    }

    pub fn block_value(&mut self, expr: &'a Expr, block: &'a Block) -> Outcome<Value<A::Scalar>> {
        self.block_value_expected(expr, block, None)
    }

    pub fn block_value_expected(
        &mut self,
        expr: &'a Expr,
        block: &'a Block,
        expected: Option<&ValueType>,
    ) -> Outcome<Value<A::Scalar>> {
        match self.block_expected(block, expected)? {
            Flow::End(Some(value)) => Ok(value),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub fn derive_value_expected(
        &mut self,
        body: &'a DeriveBody,
        expected: Option<&ValueType>,
    ) -> Outcome<Value<A::Scalar>> {
        let outer = self.locals.len();
        self.blocks += 1;
        let skipped = symbolic_only_step_indices(body);
        let result = self.nested(body.span, |interp| {
            for (idx, step) in body.steps.iter().enumerate() {
                if skipped.contains(&idx) {
                    continue;
                }
                if let DeriveStepKind::Bind { name, ty, expr } = &step.kind {
                    let declared = ty.as_ref().and_then(|t| {
                        ValueType::resolve(interp.context.source, t, interp.context.types, &mut Vec::new())
                    });
                    let val = interp.eval_coerced(expr, declared.as_ref())?;
                    let inferred = declared
                        .or_else(|| interp.resolved_type(expr.span).cloned())
                        .or_else(|| interp.shallow_value_type(&val));
                    let bind_ty = interp.resolved_type(name.span).cloned().or(inferred);
                    interp.push_local(&name.name, val, bind_ty);
                }
            }
            interp.eval_coerced(&body.conclude, expected)
        });
        self.blocks -= 1;
        self.locals.truncate(outer);
        result
    }

    pub fn branch_value(&mut self, expr: &'a Expr, branches: &'a Branches) -> Outcome<Value<A::Scalar>> {
        self.branch_value_expected(expr, branches, None)
    }

    pub fn branch_value_expected(
        &mut self,
        expr: &'a Expr,
        branches: &'a Branches,
        expected: Option<&ValueType>,
    ) -> Outcome<Value<A::Scalar>> {
        match self.branch_expected(branches, expected)? {
            Flow::End(Some(value)) => Ok(value),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub fn match_value(
        &mut self,
        expr: &'a Expr,
        scrutinee: &'a Expr,
        arms: &'a [MatchArm],
    ) -> Outcome<Value<A::Scalar>> {
        self.match_value_expected(expr, scrutinee, arms, None)
    }

    pub fn match_value_expected(
        &mut self,
        expr: &'a Expr,
        scrutinee: &'a Expr,
        arms: &'a [MatchArm],
        expected: Option<&ValueType>,
    ) -> Outcome<Value<A::Scalar>> {
        match self.exec_match_expected(expr.span, scrutinee, arms, expected)? {
            Flow::End(Some(value)) => Ok(value),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn branch(&mut self, branches: &'a Branches) -> Outcome<Flow<A::Scalar>> {
        self.branch_expected(branches, None)
    }

    pub(crate) fn branch_expected(
        &mut self,
        branches: &'a Branches,
        expected: Option<&ValueType>,
    ) -> Outcome<Flow<A::Scalar>> {
        if self.truth(&branches.condition)? {
            return self.block_expected(&branches.then, expected);
        }
        branches
            .otherwise
            .as_ref()
            .map_or(Ok(Flow::End(None)), |block| self.block_expected(block, expected))
    }

    pub(crate) fn block(&mut self, block: &'a Block) -> Outcome<Flow<A::Scalar>> {
        self.block_expected(block, None)
    }

    pub(crate) fn block_expected(
        &mut self,
        block: &'a Block,
        expected: Option<&ValueType>,
    ) -> Outcome<Flow<A::Scalar>> {
        let outer = self.locals.len();
        self.blocks += 1;
        let result = self.nested(block.span, |interpreter| interpreter.run(block, expected));
        self.blocks -= 1;
        self.locals.truncate(outer);
        result
    }

    fn run(&mut self, block: &'a Block, expected: Option<&ValueType>) -> Outcome<Flow<A::Scalar>> {
        for statement in &block.statements {
            match self.statement(statement)? {
                Flow::End(_) => {}
                other => return Ok(other),
            }
        }
        let Some(tail) = &block.tail else {
            return Ok(Flow::End(None));
        };
        match &tail.kind {
            ExprKind::If(branches) => self.branch_expected(branches, expected),
            ExprKind::Match(m) => self.exec_match_expected(tail.span, &m.scrutinee, &m.arms, expected),
            _ => Ok(Flow::End(Some(self.eval_coerced(tail, expected)?))),
        }
    }

    fn statement(&mut self, statement: &'a Stmt) -> Outcome<Flow<A::Scalar>> {
        self.charge(1, statement.span)?;
        match &statement.kind {
            StmtKind::Let { target, ty, value, .. } => {
                let declared = ty.as_ref().and_then(|t| {
                    ValueType::resolve(self.context.source, t, self.context.types, &mut Vec::new())
                });
                let val = self.eval_coerced(value, declared.as_ref())?;
                let inferred = declared
                    .or_else(|| self.resolved_type(value.span).cloned())
                    .or_else(|| self.shallow_value_type(&val));
                match target {
                    LetTarget::Ident(name) => {
                        let ty = self.resolved_type(name.span).cloned().or(inferred);
                        self.push_local(&name.name, val, ty);
                    }
                    LetTarget::Tuple(names) => {
                        let Value::Tuple(items) = val else {
                            return Err(self.ill_typed(value.span));
                        };
                        let elem_tys = match inferred {
                            Some(ValueType::Tuple(ts)) => Some(ts),
                            _ => None,
                        };
                        for (i, (name, item)) in names.iter().zip(items).enumerate() {
                            let ety = self
                                .resolved_type(name.span)
                                .cloned()
                                .or_else(|| elem_tys.as_ref().and_then(|ts| ts.get(i).cloned()))
                                .or_else(|| self.shallow_value_type(&item));
                            self.push_local(&name.name, item, ety);
                        }
                    }
                }
            }
            StmtKind::Assign { target, op, value } => self.assign(target, *op, value)?,
            StmtKind::If(branches) => return self.branch(branches),
            StmtKind::While { condition, body } => {
                return self.exec_while(statement.span, condition, body);
            }
            StmtKind::For { counter, source, body } => {
                return self.exec_for(statement.span, counter, source, body);
            }
            StmtKind::Match { scrutinee, arms } => {
                return self.exec_match_expected(statement.span, scrutinee, arms, None);
            }
            StmtKind::Expr(expr) => self.exec_push(expr)?,
            StmtKind::Break => return Ok(Flow::Break),
            StmtKind::Continue => return Ok(Flow::Continue),
            StmtKind::Return(value) => {
                let ret_ty = self.current_return.clone();
                return Ok(Flow::Return(self.eval_coerced(value, ret_ty.as_ref())?));
            }
        }
        Ok(Flow::End(None))
    }
}
