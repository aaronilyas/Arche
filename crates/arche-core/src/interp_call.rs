//! Evaluation of built-in functions, methods (`len`), and user-defined calls by the interpreter.
//! Inputs: `&Ident` function/method names and `&[Expr]` arguments; output: `Outcome<Value<S>>`.

use crate::algebra::{contract, cross, Algebra, Outcome, Tensor, Value};
use crate::ast::{BinaryOp, Expr, Ident};
use crate::functions::{lookup, Function};
use crate::interp::Interpreter;
use crate::rational::Rat;
use crate::span::Span;
use crate::types::{Shape, ValueType};

impl<'a, A: Algebra> Interpreter<'a, A> {
    pub fn call(
        &mut self,
        expr: &'a Expr,
        function: &'a Ident,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        if let Some(local) = self.find_local(&function.name) {
            if matches!(local.value, Value::FnRef(_) | Value::Closure(_)) {
                let callee = local.value.clone();
                let vals = args.iter().map(|a| self.eval(a)).collect::<Outcome<Vec<_>>>()?;
                return self.invoke_callable(callee, vals, expr.span);
            }
        }
        match lookup(&function.name) {
            Some(builtin) => self.call_builtin(expr, &function.name, builtin, args),
            None => self.call_function(expr, function, args),
        }
    }

    pub fn method_call(
        &mut self,
        expr: &'a Expr,
        receiver: &'a Expr,
        method: &Ident,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let val = self.eval(receiver)?;
        match val {
            Value::System(sv) => self.eval_system_method(expr, *sv, method, args),
            Value::Network(net) => self.eval_network_method(expr, &net, method, args),
            other if method.name == "len" && args.is_empty() => self.len_value(expr, &other),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn call_function(
        &mut self,
        expr: &'a Expr,
        function: &'a Ident,
        args: &'a [Expr],
    ) -> Outcome<Value<A::Scalar>> {
        let Some(signature) = self.context.functions.get(function.name.as_str()) else {
            return Err(self.ill_typed(function.span));
        };
        let mut values = Vec::with_capacity(args.len());
        for (arg, expected) in args.iter().zip(&signature.params) {
            values.push(self.eval_coerced(arg, expected.as_ref())?);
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
        match builtin {
            Function::Pow => self.eval_pow(expr, &args[0], &args[1]),
            Function::RatCtor => self.eval_rat_ctor(expr, args),
            Function::ComplexCtor => self.eval_complex_ctor(expr, args),
            Function::Numer | Function::Denom => self.eval_rat_part(expr, builtin, &args[0]),
            Function::IntCast => self.eval_int_cast(expr, &args[0]),
            Function::FloatCast => self.eval_float_cast(expr, &args[0]),
            Function::Len => {
                let val = self.eval(&args[0])?;
                self.len_value(expr, &val)
            }
            Function::Sum => self.eval_sum_prod(expr, &args[0], true),
            Function::Prod => self.eval_sum_prod(expr, &args[0], false),
            Function::Re | Function::Im | Function::Conj => {
                self.eval_complex_proj(expr, builtin, &args[0])
            }
            Function::Min | Function::Max => self.eval_min_max(expr, name, builtin, &args[0], &args[1]),
            Function::Atan2 => {
                let (a, b) = (self.scalar_arg(&args[0])?, self.scalar_arg(&args[1])?);
                self.algebra.apply2(expr, name, builtin, a, b).map(|s| Value::Tensor(Tensor::scalar(s)))
            }
            Function::Floor | Function::Ceil | Function::Round => {
                self.eval_rounding(expr, name, builtin, &args[0])
            }
            Function::Abs | Function::Sqrt | Function::Transcendental(_) => {
                self.eval_unary_math(expr, name, builtin, &args[0])
            }
            Function::Derivative(operator, _) => {
                let first = self.tensor(&args[0])?;
                self.algebra
                    .differentiate(expr, name, operator, self.geometry, first)
                    .map(Value::Tensor)
            }
            Function::Norm => {
                let first = self.tensor(&args[0])?;
                self.algebra
                    .norm(expr, first.items)
                    .map(|s| Value::Tensor(Tensor::scalar(s)))
            }
            Function::Dot => {
                let (a, b) = (self.tensor(&args[0])?, self.tensor(&args[1])?);
                contract(&mut self.algebra, expr, a.items.iter().zip(&b.items))
                    .map(|s| Value::Tensor(Tensor::scalar(s)))
            }
            Function::Cross => {
                let (a, b) = (self.tensor(&args[0])?, self.tensor(&args[1])?);
                cross(&mut self.algebra, expr, &a, &b).map(Value::Tensor)
            }
            Function::Integrate => self.eval_integrate(expr, args),
            Function::SolveRoot => self.eval_solve_root(expr, args),
            Function::LinearSolve => self.eval_linear_solve(expr, args),
            Function::OdeStep => self.eval_ode_step(expr, args),
            Function::Simulate => self.eval_simulate_builtin(expr, args),
            Function::Push => Err(self.ill_typed(expr.span)),
        }
    }

    pub(crate) fn scalar_arg(&mut self, arg: &'a Expr) -> Outcome<A::Scalar> {
        let t = self.tensor(arg)?;
        t.items.into_iter().next().ok_or_else(|| self.ill_typed(arg.span))
    }

    fn len_value(&self, expr: &Expr, val: &Value<A::Scalar>) -> Outcome<Value<A::Scalar>> {
        let len = match val {
            Value::List { items, .. } => items.len(),
            Value::Tensor(t) if matches!(t.shape, Shape::Vector(_)) => t.items.len(),
            _ => return Err(self.ill_typed(expr.span)),
        };
        Ok(Value::Int(len as i64))
    }

    fn eval_rounding(&mut self, expr: &Expr, name: &str, builtin: Function, arg: &'a Expr) -> Outcome<Value<A::Scalar>> {
        match self.eval(arg)? {
            Value::Int(n) => Ok(Value::Int(n)),
            Value::Rat(r) => {
                let res = match builtin {
                    Function::Floor => r.floor_i64(),
                    Function::Ceil => r.ceil_i64(),
                    _ => r.round_i64(),
                };
                res.map(Value::Int)
                    .ok_or_else(|| self.algebra.fail(expr.span, "integer overflow".to_owned()))
            }
            Value::Tensor(t) => t
                .map(|s| self.algebra.apply(expr, name, builtin, s))
                .map(Value::Tensor),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn eval_unary_math(&mut self, expr: &Expr, name: &str, builtin: Function, arg: &'a Expr) -> Outcome<Value<A::Scalar>> {
        match (builtin, self.eval(arg)?) {
            (Function::Abs, Value::Int(n)) => n
                .checked_abs()
                .map(Value::Int)
                .ok_or_else(|| self.algebra.fail(expr.span, "integer overflow".to_owned())),
            (Function::Abs, Value::Rat(r)) => r
                .abs()
                .map(Value::Rat)
                .ok_or_else(|| self.algebra.fail(expr.span, "rational overflow".to_owned())),
            (Function::Abs, Value::Complex(re, im)) => {
                let (a, b) = (self.algebra.concrete(arg, &re)?.value, self.algebra.concrete(arg, &im)?.value);
                Ok(Value::Tensor(Tensor::scalar(self.algebra.number(a.hypot(b), expr.span))))
            }
            (Function::Sqrt | Function::Transcendental(_), Value::Complex(re, im)) => {
                let (a, b) = (self.algebra.concrete(arg, &re)?.value, self.algebra.concrete(arg, &im)?.value);
                self.complex_unary(expr, name, a, b)
            }
            (_, Value::Tensor(t)) => t
                .map(|s| self.algebra.apply(expr, name, builtin, s))
                .map(Value::Tensor),
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn eval_min_max(
        &mut self,
        expr: &Expr,
        name: &str,
        builtin: Function,
        lhs: &'a Expr,
        rhs: &'a Expr,
    ) -> Outcome<Value<A::Scalar>> {
        let (a, b) = (self.eval(lhs)?, self.eval(rhs)?);
        let is_min = matches!(builtin, Function::Min);
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => Ok(Value::Int(if is_min { x.min(y) } else { x.max(y) })),
            (Value::Int(x), y @ Value::Tensor(_)) => {
                let y = self.scalar_to_i64(rhs, y)?;
                Ok(Value::Int(if is_min { x.min(y) } else { x.max(y) }))
            }
            (x @ Value::Tensor(_), Value::Int(y)) => {
                let x = self.scalar_to_i64(lhs, x)?;
                Ok(Value::Int(if is_min { x.min(y) } else { x.max(y) }))
            }
            (Value::Rat(x), Value::Rat(y)) => Ok(Value::Rat(if is_min { x.min(y) } else { x.max(y) })),
            (Value::Rat(x), y @ (Value::Int(_) | Value::Tensor(_))) => {
                let y = Rat::from_int(i128::from(self.scalar_to_i64(rhs, y)?));
                Ok(Value::Rat(if is_min { x.min(y) } else { x.max(y) }))
            }
            (x @ (Value::Int(_) | Value::Tensor(_)), Value::Rat(y)) => {
                let x = Rat::from_int(i128::from(self.scalar_to_i64(lhs, x)?));
                Ok(Value::Rat(if is_min { x.min(y) } else { x.max(y) }))
            }
            (Value::Tensor(x), Value::Tensor(y)) if x.shape == Shape::Scalar && y.shape == Shape::Scalar => {
                let (Some(xs), Some(ys)) = (x.items.into_iter().next(), y.items.into_iter().next()) else {
                    return Err(self.ill_typed(expr.span));
                };
                self.algebra.apply2(expr, name, builtin, xs, ys).map(|s| Value::Tensor(Tensor::scalar(s)))
            }
            _ => Err(self.ill_typed(expr.span)),
        }
    }

    fn eval_sum_prod(&mut self, expr: &Expr, arg: &'a Expr, is_sum: bool) -> Outcome<Value<A::Scalar>> {
        let op = if is_sum { BinaryOp::Add } else { BinaryOp::Mul };
        let (elem_ty, items): (Option<ValueType>, Vec<Value<A::Scalar>>) = match self.eval(arg)? {
            Value::List { elem_ty, items } => (elem_ty, items),
            Value::Tensor(t) if matches!(t.shape, Shape::Vector(_)) => (
                None,
                t.items.into_iter().map(|s| Value::Tensor(Tensor::scalar(s))).collect(),
            ),
            _ => return Err(self.ill_typed(expr.span)),
        };
        let mut iter = items.into_iter();
        let Some(mut acc) = iter.next() else {
            let elem = elem_ty.or_else(|| match self.resolved_type(arg.span) {
                Some(ValueType::List(e)) => Some((**e).clone()),
                _ => None,
            });
            return Ok(self.empty_identity(expr.span, elem.as_ref(), is_sum));
        };
        for item in iter {
            self.charge(1, expr.span)?;
            acc = self.eval_binary_values(expr, op, acc, item)?;
        }
        Ok(acc)
    }

    fn empty_identity(&mut self, span: Span, elem: Option<&ValueType>, is_sum: bool) -> Value<A::Scalar> {
        match elem {
            Some(ValueType::Int) => Value::Int(i64::from(!is_sum)),
            Some(ValueType::Rat) => Value::Rat(if is_sum { Rat::ZERO } else { Rat::ONE }),
            Some(ValueType::Complex(_)) => Value::Complex(
                self.algebra.number(if is_sum { 0.0 } else { 1.0 }, span),
                self.algebra.number(0.0, span),
            ),
            _ => Value::Tensor(Tensor::scalar(
                self.algebra.number(if is_sum { 0.0 } else { 1.0 }, span),
            )),
        }
    }
}
