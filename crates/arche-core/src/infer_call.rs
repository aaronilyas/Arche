//! Typing of user/built-in function dispatch, vector products, vector/list literals, and indexing.
//! Inputs: `&Expr` nodes and their parts; outputs: `Typing` and pushed `Diagnostic`s.

use crate::ast::{Expr, Ident};
use crate::declarations::unresolved;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::functions::{lookup, Function};
use crate::infer::{literal_number, Inference};
use crate::parse_type::MAX_COMPONENTS;
use crate::span::Span;
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;

pub(crate) const VEC3: Shape = Shape::Vector(3);
pub(crate) const DIMLESS: Typing = Typing::scalar(Some(Dimension::DIMENSIONLESS));

impl Inference<'_> {
    pub fn call(&mut self, expr: &Expr, function: &Ident, args: &[Expr]) -> Typing {
        if let Some(sym) = self.scope.symbols.get(&function.name) {
            if let Some(ty @ ValueType::Fn(_)) = &sym.ty {
                return self.call_fn_typing(expr, &function.name, Typing::from(ty), args);
            }
        }
        if let Some(builtin) = lookup(&function.name) {
            let (min, max) = builtin.arity_range();
            if args.len() < min || args.len() > max {
                for arg in args {
                    self.infer(arg);
                }
                let expected = if min == max {
                    format!("{min} argument{}", if min == 1 { "" } else { "s" })
                } else {
                    format!("{min} to {max} arguments")
                };
                return self.invalid(
                    expr,
                    format!("`{}` takes {expected}, found {}", function.name, args.len()),
                );
            }
            return self.builtin_call(expr, function, builtin, args);
        }
        let Some(signature) = self.context.functions.get(function.name.as_str()) else {
            for arg in args {
                self.infer(arg);
            }
            let error = unresolved(&function.name, "function");
            self.diagnostics.push(Diagnostic::new(error, function.span));
            return Typing::Unknown;
        };
        let arity = signature.params.len();
        if arity != args.len() {
            for arg in args {
                self.infer(arg);
            }
            let plural = if arity == 1 { "" } else { "s" };
            let reason = format!(
                "`{}` takes {arity} argument{plural}, found {}",
                function.name,
                args.len()
            );
            return self.invalid(expr, reason);
        }
        let params: Vec<_> = signature
            .decl
            .params
            .iter()
            .zip(&signature.params)
            .map(|(p, t)| (p.name.name.as_str(), Typing::from(t.as_ref())))
            .collect();
        let ret = Typing::from(signature.returns.as_ref());
        for ((pname, expected), arg) in params.iter().zip(args) {
            let found = self.infer_expected(arg, Some(expected));
            if expected.unify(&found).is_none() {
                let operation = format!("argument {pname} of {}", function.name);
                self.conflict(&operation, expected, &found, arg.span);
            }
        }
        ret
    }

    pub(crate) fn vector_product(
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
        for (operand, ty) in [(lhs, &left), (rhs, &right)] {
            match ty {
                Typing::Unknown => {}
                Typing::Tensor(VEC3, dimension) if cross => operands.push((VEC3, *dimension)),
                Typing::Tensor(shape @ Shape::Vector(_), dimension) if !cross => {
                    operands.push((*shape, *dimension));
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
            self.conflict(name, &Typing::Tensor(*a, None), &right, rhs.span);
            return Typing::Unknown;
        }
        let shape = if cross { VEC3 } else { Shape::Scalar };
        let left = left_dimension.unwrap_or_default();
        let right = right_dimension.unwrap_or_default();
        self.derived(expr, shape, Some(left), |left| left.checked_mul(right))
    }

    pub(crate) fn expected_vector(&mut self, name: &str, expected: &str, arg: &Expr, ty: &Typing) -> Typing {
        if *ty != Typing::Unknown {
            let error = ArcheError::TypeMismatch {
                operation: name.to_owned(),
                expected: expected.to_owned(),
                found: ty.to_string(),
            };
            self.diagnostics.push(Diagnostic::new(error, arg.span));
        }
        Typing::Unknown
    }

    pub fn list_literal(&mut self, expr: &Expr, items: &[Expr], elem: &Typing) -> Typing {
        for item in items {
            let found = self.infer_expected(item, Some(elem));
            if elem.unify(&found).is_none() {
                self.conflict("list literal", elem, &found, item.span);
            }
        }
        if let Some(elem_vt) = elem.settled_concrete() {
            self.record_type(expr.span, ValueType::List(Box::new(elem_vt)));
        }
        Typing::List(Some(Box::new(elem.clone())))
    }

    pub fn vector(&mut self, expr: &Expr, items: &[Expr]) -> Typing {
        if items.is_empty() {
            return Typing::List(None);
        }
        let mut common = Typing::Unknown;
        for item in items {
            let found = self.infer(item);
            match common.unify(&found) {
                Some(ty) => common = ty,
                None => self.conflict("vector literal", &common, &found, item.span),
            }
        }
        match common {
            Typing::Unknown => Typing::Unknown,
            Typing::Tensor(Shape::Scalar, dim) => {
                if items.len() > MAX_COMPONENTS {
                    return self.invalid(expr, "too many components".to_owned());
                }
                if let Some(d) = dim {
                    let elem_vt = ValueType::Scalar(d);
                    for item in items { self.concretize(item, &elem_vt); }
                    self.record_type(expr.span, ValueType::Vector(items.len(), d));
                }
                Typing::Tensor(Shape::Vector(items.len()), dim)
            }
            Typing::ZeroLit => Typing::Tensor(Shape::Vector(items.len()), None),
            Typing::IntLit => {
                let elem_vt = ValueType::Scalar(Dimension::DIMENSIONLESS);
                for item in items { self.concretize(item, &elem_vt); }
                self.record_type(expr.span, ValueType::Vector(items.len(), Dimension::DIMENSIONLESS));
                Typing::Tensor(Shape::Vector(items.len()), Some(Dimension::DIMENSIONLESS))
            }
            Typing::Tensor(Shape::Vector(cols), dim) => {
                let shape = Shape::Matrix(items.len(), cols);
                if shape.size() > MAX_COMPONENTS {
                    return self.invalid(expr, "too many components".to_owned());
                }
                if let Some(d) = dim {
                    let row_vt = ValueType::Vector(cols, d);
                    for item in items { self.concretize(item, &row_vt); }
                    self.record_type(expr.span, ValueType::Matrix(items.len(), cols, d));
                }
                Typing::Tensor(shape, dim)
            }
            other => {
                if let Some(elem_vt) = other.settled_concrete() {
                    for item in items { self.concretize(item, &elem_vt); }
                    self.record_type(expr.span, ValueType::List(Box::new(elem_vt)));
                }
                Typing::List(Some(Box::new(other)))
            }
        }
    }

    pub fn check_index_type(&mut self, span: Span, position: &Typing) {
        let ok = *position == Typing::Int || DIMLESS.unify(position).is_some();
        if !ok {
            self.conflict("index", &Typing::Int, position, span);
        }
    }

    pub fn index(&mut self, expr: &Expr, base: &Expr, index: &Expr) -> Typing {
        let (ty, position) = (self.infer(base), self.infer(index));
        self.check_index_type(index.span, &position);
        if matches!(position, Typing::IntLit | Typing::ZeroLit) {
            self.concretize(index, &ValueType::Int);
        }
        if let Some(value) = literal_number(index) {
            if value.fract() != 0.0 || value < 0.0 {
                return self.invalid(expr, format!("index {value} must be a non-negative integer"));
            }
        }
        match ty {
            Typing::Unknown => Typing::Unknown,
            Typing::List(Some(elem)) => *elem,
            Typing::List(None) => self.invalid(expr, "cannot index into an empty untyped list".to_owned()),
            Typing::Tensor(shape, dimension) => {
                let Some((item, length)) = shape.item() else {
                    return self.invalid(expr, format!("{ty} has no components"));
                };
                if let Some(value) = literal_number(index) {
                    if value >= length as f64 {
                        return self.invalid(expr, format!("{shape} has no component {value}"));
                    }
                }
                Typing::Tensor(item, dimension)
            }
            other => self.invalid(expr, format!("{other} has no components")),
        }
    }
}
