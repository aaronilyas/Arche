//! Evaluation of calls to built-in and user-defined functions by the interpreter.
//! Inputs: `&Ident` function names and `&[Expr]` arguments; output: `Outcome<Value<S>>`.

use crate::algebra::{contract, cross, Algebra, Outcome, Tensor, Value};
use crate::ast::{Expr, Ident};
use crate::functions::{lookup, Function};
use crate::interp::Interpreter;

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub fn call(
        &mut self,
        expr: &'a Expr,
        function: &'a Ident,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        match lookup(&function.name) {
            Some(builtin) => self.call_builtin(expr, &function.name, builtin, args),
            None => self.call_function(expr, function, args),
        }
    }

    fn call_function(
        &mut self,
        expr: &'a Expr,
        function: &'a Ident,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let functions = self.context.functions;
        let Some(signature) = functions.get(function.name.as_str()) else {
            return Err(self.ill_typed(function.span));
        };
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            values.push(self.eval(arg)?);
        }
        self.invoke(signature, values, expr.span)
    }

    fn call_builtin(
        &mut self,
        expr: &'a Expr,
        name: &str,
        builtin: Function,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let first = match args.first() {
            Some(arg) => self.tensor(arg)?,
            None => return Err(self.ill_typed(expr.span)),
        };
        let second = match args.get(1) {
            Some(arg) => Some(self.tensor(arg)?),
            None => None,
        };
        let algebra = &mut self.algebra;
        let result = match (builtin, second) {
            (Function::Derivative(operator, _), None) => {
                algebra.differentiate(expr, name, operator, self.geometry, first)?
            }
            (Function::Norm, None) => Tensor::scalar(algebra.norm(expr, first.items)?),
            (Function::Dot, Some(second)) => {
                let pairs = first.items.iter().zip(&second.items);
                Tensor::scalar(contract(algebra, expr, pairs)?)
            }
            (Function::Cross, Some(second)) => cross(algebra, expr, &first, &second)?,
            (Function::Transcendental(_) | Function::Abs | Function::Sqrt, None) => {
                first.map(|item| algebra.apply(expr, name, builtin, item))?
            }
            _ => return Err(self.ill_typed(expr.span)),
        };
        Ok(Value::Tensor(result))
    }
}
