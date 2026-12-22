//! Typing of calls to built-in and user-defined functions, vector literals, and component access.
//! Inputs: `&Expr` nodes and their parts; outputs: `Typing` and pushed `Diagnostic`s.

use crate::ast::{Expr, ExprKind, Ident};
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::functions::{lookup, Function, Operator};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::parse_type::MAX_COMPONENTS;
use crate::types::{Shape, Typing};
use crate::units::Dimension;

/// The operand and result shape of vector calculus in three dimensions.
const VEC3: Shape = Shape::Vector(3);

impl Inference<'_> {
    pub fn call(&mut self, expr: &Expr, function: &Ident, args: &[Expr]) -> Typing {
        let builtin = lookup(&function.name);
        let signature = self.context.functions.get(function.name.as_str());
        let arity = match (builtin, signature) {
            (Some(builtin), _) => Some(builtin.arity()),
            (None, Some(signature)) => Some(signature.params.len()),
            (None, None) => None,
        };
        let types: Vec<_> = args.iter().map(|arg| self.infer(arg)).collect();
        let Some(arity) = arity else {
            let error = unresolved(&function.name, "function");
            self.diagnostics.push(Diagnostic::new(error, function.span));
            return Typing::Unknown;
        };
        if arity != args.len() {
            let plural = if arity == 1 { "" } else { "s" };
            let (name, count) = (&function.name, args.len());
            let reason = format!("`{name}` takes {arity} argument{plural}, found {count}");
            return self.invalid(expr, reason);
        }
        match (builtin, args, types.as_slice()) {
            (Some(builtin), [arg], [ty]) => self.unary_call(expr, function, builtin, arg, *ty),
            (Some(builtin), [lhs, rhs], [a, b]) => {
                self.vector_product(expr, function, builtin, (lhs, *a), (rhs, *b))
            }
            _ => self.user_call(function, args, &types),
        }
    }

    fn user_call(&mut self, function: &Ident, args: &[Expr], types: &[Typing]) -> Typing {
        let functions = self.context.functions;
        let Some(signature) = functions.get(function.name.as_str()) else {
            return Typing::Unknown;
        };
        let params = signature.decl.params.iter().zip(&signature.params);
        for ((param, expected), (arg, found)) in params.zip(args.iter().zip(types)) {
            let expected = Typing::from(*expected);
            if expected.unify(*found).is_none() {
                let operation = format!("argument {} of {}", param.name.name, function.name);
                self.conflict(&operation, expected, *found, arg.span);
            }
        }
        Typing::from(signature.returns)
    }

    fn unary_call(
        &mut self,
        expr: &Expr,
        function: &Ident,
        builtin: Function,
        arg: &Expr,
        ty: Typing,
    ) -> Typing {
        let name = function.name.as_str();
        match builtin {
            Function::Transcendental(_) => {
                let number = Typing::scalar(Some(Dimension::DIMENSIONLESS));
                if number.unify(ty).is_none() {
                    self.conflict(name, number, ty, arg.span);
                }
                number
            }
            Function::Abs => match self.scalar(name, ty, arg.span) {
                Some(dimension) => Typing::scalar(dimension),
                None => Typing::Unknown,
            },
            Function::Sqrt => {
                let Some(dimension) = self.scalar(name, ty, arg.span) else {
                    return Typing::Unknown;
                };
                let exponents = dimension.unwrap_or_default().exponents();
                if exponents.iter().any(|exponent| exponent % 2 != 0) {
                    let dimension = dimension.unwrap_or_default();
                    let reason = format!("`{dimension}` has no square root dimension");
                    return self.invalid(expr, reason);
                }
                let root = |_| Some(Dimension::new(exponents.map(|exponent| exponent / 2)));
                self.derived(expr, Shape::Scalar, dimension, root)
            }
            Function::Derivative(operator, by) => {
                let Some((shape, dimension)) = self.differentiate(name, operator, arg, ty) else {
                    return Typing::Unknown;
                };
                self.derived(expr, shape, dimension, |d| d.checked_div(by))
            }
            Function::Norm => match ty {
                Typing::Tensor(Shape::Vector(_), dimension) => Typing::scalar(dimension),
                _ => self.expected_vector(name, "vector", arg, ty),
            },
            Function::Dot | Function::Cross => Typing::Unknown,
        }
    }

    /// The shape of a derivative and the dimension of its argument, or `None` after reporting a mismatch.
    fn differentiate(
        &mut self,
        name: &str,
        operator: Operator,
        arg: &Expr,
        ty: Typing,
    ) -> Option<(Shape, Option<Dimension>)> {
        if ty == Typing::Unknown {
            return None;
        }
        let line = self.geometry == Geometry::Line;
        match (operator, ty) {
            (Operator::Componentwise, Typing::Tensor(shape, dimension)) => Some((shape, dimension)),
            (Operator::Grad, _) => {
                let dimension = self.scalar(name, ty, arg.span)?;
                Some((if line { Shape::Scalar } else { VEC3 }, dimension))
            }
            (Operator::Div, Typing::Tensor(VEC3, dimension)) => Some((Shape::Scalar, dimension)),
            (Operator::Curl, Typing::Tensor(VEC3, dimension)) => Some((VEC3, dimension)),
            (Operator::Div | Operator::Curl, Typing::Tensor(Shape::Scalar, dimension)) if line => {
                Some((Shape::Scalar, dimension))
            }
            (Operator::Div | Operator::Curl, _) => {
                self.conflict(name, Typing::Tensor(VEC3, None), ty, arg.span);
                None
            }
            (Operator::Componentwise, _) => {
                self.scalar(name, ty, arg.span);
                None
            }
        }
    }

    /// `dot` and `cross`, whose dimension is the product of those of the operands.
    fn vector_product(
        &mut self,
        expr: &Expr,
        function: &Ident,
        builtin: Function,
        (lhs, left): (&Expr, Typing),
        (rhs, right): (&Expr, Typing),
    ) -> Typing {
        let name = function.name.as_str();
        let cross = matches!(builtin, Function::Cross);
        let mut operands = Vec::new();
        for (operand, ty) in [(lhs, left), (rhs, right)] {
            match ty {
                Typing::Unknown => {}
                Typing::Tensor(VEC3, dimension) if cross => operands.push((VEC3, dimension)),
                Typing::Tensor(shape @ Shape::Vector(_), dimension) if !cross => {
                    operands.push((shape, dimension));
                }
                _ => {
                    self.expected_vector(name, if cross { "vec3" } else { "vector" }, operand, ty);
                }
            }
        }
        let [(a, left_dimension), (b, right_dimension)] = operands.as_slice() else {
            return Typing::Unknown;
        };
        if a != b {
            // Only the lengths matter, so that this is never a unit mismatch.
            self.conflict(name, Typing::Tensor(*a, None), right, rhs.span);
            return Typing::Unknown;
        }
        let shape = if cross { VEC3 } else { Shape::Scalar };
        match (left_dimension, right_dimension) {
            (Some(left), Some(right)) => {
                self.derived(expr, shape, Some(*left), |left| left.checked_mul(*right))
            }
            _ => Typing::Tensor(shape, None),
        }
    }

    fn expected_vector(&mut self, name: &str, expected: &str, arg: &Expr, ty: Typing) -> Typing {
        if ty != Typing::Unknown {
            let error = ArcheError::TypeMismatch {
                operation: name.to_owned(),
                expected: expected.to_owned(),
                found: ty.to_string(),
            };
            self.diagnostics.push(Diagnostic::new(error, arg.span));
        }
        Typing::Unknown
    }

    /// `[a, b]` is a vector of scalars, or a matrix given by its rows.
    pub fn vector(&mut self, expr: &Expr, items: &[Expr]) -> Typing {
        let mut common = Typing::Unknown;
        for item in items {
            let found = self.infer(item);
            match common.unify(found) {
                Some(ty) => common = ty,
                None => self.conflict("vector literal", common, found, item.span),
            }
        }
        let shape = match common {
            Typing::Unknown => return Typing::Unknown,
            Typing::Tensor(Shape::Scalar, _) => Shape::Vector(items.len()),
            Typing::Tensor(Shape::Vector(cols), _) => Shape::Matrix(items.len(), cols),
            Typing::Bool | Typing::Tensor(Shape::Matrix(..), _) => {
                return self.invalid(
                    expr,
                    format!("a vector cannot have elements of type {common}"),
                )
            }
        };
        if shape.size() > MAX_COMPONENTS {
            return self.invalid(expr, "too many components".to_owned());
        }
        match common {
            Typing::Tensor(_, dimension) => Typing::Tensor(shape, dimension),
            _ => Typing::Unknown,
        }
    }

    pub fn index(&mut self, expr: &Expr, base: &Expr, index: &Expr) -> Typing {
        let (ty, position) = (self.infer(base), self.infer(index));
        let number = Typing::scalar(Some(Dimension::DIMENSIONLESS));
        if number.unify(position).is_none() {
            self.conflict("index", number, position, index.span);
        }
        let Typing::Tensor(shape, dimension) = ty else {
            if ty == Typing::Bool {
                return self.invalid(expr, "a bool has no components".to_owned());
            }
            return Typing::Unknown;
        };
        let Some((item, length)) = shape.item() else {
            return self.invalid(expr, format!("{ty} has no components"));
        };
        if let ExprKind::Literal { value, .. } = index.kind {
            if value.fract() != 0.0 || !(0.0..length as f64).contains(&value) {
                return self.invalid(expr, format!("{shape} has no component {value}"));
            }
        }
        Typing::Tensor(item, dimension)
    }
}
