//! Reduction of expressions of any type to scalar arithmetic on named quantities, one expression per component.
//! Inputs: type-checked `&Expr`, `Geometry`, `&Scope`; outputs: `Outcome<Tensor<Expr>>` and the opaque quantities used.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{BinaryOp, Expr, ExprKind, Ident, UnitExpr};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Evaluation, Halt, Number};
use crate::functions::{lookup, Function, Operator};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::interp::Interpreter;
use crate::scope::{collect_symbols, Binding, Scope};
use crate::signature::Context;
use crate::span::Span;
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;
use std::collections::BTreeMap;

/// Most nodes in one reduced expression. Written expressions stay well below it, but inlining can exceed it.
const MAX_TERM: usize = 1024;

/// Reduces the expressions of one system or field.
///
/// Calls are inlined, loops unrolled, and conditions decided from the values known in `scope`. What cannot be
/// expressed this way becomes an opaque quantity named by its source text, such as `f(x)` or `grad(c).x`: an
/// unknown about which nothing is assumed, except that the same text means the same value within a system.
pub struct Reducer<'a> {
    pub context: Context<'a>,
    pub scope: &'a Scope,
    /// The opaque quantities used so far.
    pub opaque: BTreeMap<String, Option<Dimension>>,
}

/// A scalar expression with its number of nodes.
#[derive(Clone)]
pub struct Term {
    expr: Expr,
    size: usize,
}

impl<'a> Reducer<'a> {
    pub const fn new(context: Context<'a>, scope: &'a Scope) -> Self {
        Self {
            context,
            scope,
            opaque: BTreeMap::new(),
        }
    }

    /// Reduces `expr` to its components in order, preserving its tensor shape; a `bool` is 0 or 1.
    pub fn reduce(&mut self, expr: &'a Expr, geometry: Geometry) -> Outcome<Tensor<Expr>> {
        if geometry == Geometry::Line && self.is_plain(expr) {
            return Ok(Tensor::scalar(expr.clone()));
        }
        let algebra = Symbolic(&mut *self);
        let value = match Interpreter::new(algebra.0.context, algebra, geometry).eval(expr) {
            Err(Halt::Irreducible) => {
                self.require_sound(expr)?;
                let name = match &expr.kind {
                    ExprKind::Symbol(name) => name.clone(),
                    _ => self.opaque_name(expr),
                };
                let dimension = Some(Dimension::DIMENSIONLESS);
                self.opaque.insert(name.clone(), dimension);
                return Ok(Tensor::scalar(symbol(name, expr.span)));
            }
            result => result?,
        };
        Ok(match value {
            Value::Tensor(tensor) => Tensor {
                shape: tensor.shape,
                items: tensor.items.into_iter().map(|term| term.expr).collect(),
            },
            Value::Bool(value) => Tensor::scalar(number(f64::from(u8::from(value)), expr.span)),
        })
    }

    /// Whether `expr` is already scalar arithmetic.
    fn is_plain(&self, expr: &Expr) -> bool {
        let mut plain = true;
        let mut visit = |expr: &Expr| {
            plain &= match &expr.kind {
                ExprKind::Literal { .. }
                | ExprKind::Neg(_)
                | ExprKind::Binary { .. }
                | ExprKind::Pow { .. } => true,
                ExprKind::Symbol(name) => {
                    let ty = self.scope.symbols.get(name).and_then(|symbol| symbol.ty);
                    matches!(ty, None | Some(ValueType::Scalar(_)))
                }
                ExprKind::Call { function, .. } => matches!(
                    lookup(&function.name),
                    Some(
                        Function::Transcendental(_)
                            | Function::Abs
                            | Function::Sqrt
                            | Function::Derivative(..)
                    )
                ),
                _ => false,
            }
        };
        expr.walk(&mut visit, &mut |_| {});
        plain
    }

    /// Fails if `expr` depends on a parameter whose error has already been reported.
    fn require_sound(&self, expr: &Expr) -> Outcome<()> {
        let mut symbols = Vec::new();
        collect_symbols(expr, &mut symbols);
        let failed = symbols.iter().any(|(name, _)| {
            let symbol = self.scope.symbols.get(*name);
            symbol.is_some_and(|symbol| symbol.binding == Binding::Failed)
        });
        if failed {
            return Err(Halt::Blocked);
        }
        Ok(())
    }

    /// The source text on one line. Oracles recognise opaque quantities by a parenthesis in their name.
    fn opaque_name(&self, expr: &Expr) -> String {
        let text = expr.span.slice(self.context.source);
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if text.contains('(') {
            text
        } else {
            format!("({text})")
        }
    }

    fn evaluate(&self, term: &Term) -> Outcome<Option<Number>> {
        let mut evaluation = Evaluation {
            source: self.context.source,
            scope: self.scope,
            unknowns: Vec::new(),
        };
        evaluation.eval(&term.expr)
    }
}

/// Arithmetic that builds expressions instead of computing numbers.
struct Symbolic<'r, 'a>(&'r mut Reducer<'a>);

impl Symbolic<'_, '_> {
    /// Builds a node; one that gets too large is replaced by its value.
    fn term(&self, kind: ExprKind, span: Span, size: usize) -> Outcome<Term> {
        let expr = Expr { kind, span };
        let term = Term { expr, size };
        if size <= MAX_TERM {
            return Ok(term);
        }
        let value = self.0.evaluate(&term)?.ok_or(Halt::Irreducible)?;
        Ok(leaf(number(value.value, span)))
    }

    fn call(&self, expr: &Expr, name: &str, arg: Term) -> Outcome<Term> {
        let function = Ident {
            name: name.to_owned(),
            span: expr.span,
        };
        let args = vec![arg.expr];
        self.term(ExprKind::Call { function, args }, expr.span, arg.size + 1)
    }
}

impl Algebra for Symbolic<'_, '_> {
    type Scalar = Term;

    /// Verification must stay fast, so longer computations are left to the oracles.
    const MAX_STEPS: usize = 20_000;

    fn literal(&mut self, expr: &Expr, _: f64, _: Option<&UnitExpr>) -> Outcome<Term> {
        Ok(leaf(expr.clone()))
    }

    fn number(&mut self, value: f64, span: Span) -> Term {
        leaf(number(value, span))
    }

    fn free(&mut self, expr: &Expr, name: &str) -> Outcome<Value<Term>> {
        let found = self.0.scope.symbols.get(name);
        let shape = match found.and_then(|symbol| symbol.ty) {
            Some(ValueType::Bool) => {
                return match found.map(|symbol| symbol.binding) {
                    Some(Binding::Known(value)) => Ok(Value::Bool(value != 0.0)),
                    Some(Binding::Failed) => Err(Halt::Blocked),
                    _ => Err(Halt::Irreducible),
                }
            }
            ty => ty.map_or(Shape::Scalar, ValueType::shape),
        };
        let names = shape.component_names(name).into_iter();
        let items = names.map(|name| leaf(symbol(name, expr.span))).collect();
        Ok(Value::Tensor(Tensor { shape, items }))
    }

    fn negate(&mut self, expr: &Expr, operand: Term) -> Outcome<Term> {
        let kind = ExprKind::Neg(Box::new(operand.expr));
        self.term(kind, expr.span, operand.size + 1)
    }

    fn binary(&mut self, expr: &Expr, op: BinaryOp, lhs: Term, rhs: Term) -> Outcome<Term> {
        let size = lhs.size + rhs.size + 1;
        let (lhs, rhs) = (Box::new(lhs.expr), Box::new(rhs.expr));
        self.term(ExprKind::Binary { op, lhs, rhs }, expr.span, size)
    }

    fn power(&mut self, expr: &Expr, base: Term, exponent: i8) -> Outcome<Term> {
        let size = base.size + 1;
        let base = Box::new(base.expr);
        self.term(ExprKind::Pow { base, exponent }, expr.span, size)
    }

    fn apply(&mut self, expr: &Expr, name: &str, _: Function, arg: Term) -> Outcome<Term> {
        self.call(expr, name, arg)
    }

    fn differentiate(
        &mut self,
        expr: &Expr,
        name: &str,
        operator: Operator,
        geometry: Geometry,
        arg: Tensor<Term>,
    ) -> Outcome<Tensor<Term>> {
        // Oracles and simulators know the operators on scalars in one dimension only.
        let known = match operator {
            Operator::Componentwise => true,
            Operator::Grad => geometry == Geometry::Line,
            Operator::Div | Operator::Curl => arg.shape == Shape::Scalar,
        };
        if !known {
            return Err(Halt::Irreducible);
        }
        arg.map(|item| self.call(expr, name, item))
    }

    fn concrete(&mut self, _: &Expr, scalar: &Term) -> Outcome<Number> {
        self.0.evaluate(scalar)?.ok_or(Halt::Irreducible)
    }

    fn recover(&mut self, expr: &Expr, geometry: Geometry) -> Outcome<Value<Term>> {
        self.0.require_sound(expr)?;
        let mut ignored = Vec::new();
        let (context, scope) = (self.0.context, self.0.scope);
        let ty = Inference::new(context, scope, geometry, &mut ignored).infer(expr);
        let Typing::Tensor(shape, dimension) = ty else {
            return Err(Halt::Irreducible);
        };
        let names = shape.component_names(&self.0.opaque_name(expr));
        let known = names.iter().map(|name| (name.clone(), dimension));
        self.0.opaque.extend(known);
        let items = names.into_iter().map(|name| leaf(symbol(name, expr.span)));
        let items = items.collect();
        Ok(Value::Tensor(Tensor { shape, items }))
    }

    fn fail(&self, span: Span, reason: String) -> Halt {
        let expression = span.slice(self.0.context.source).to_owned();
        let error = ArcheError::InvalidExpression { expression, reason };
        Halt::Invalid(vec![Diagnostic::new(error, span)])
    }

    fn exhausted(&self, _: Span, _: String) -> Halt {
        Halt::Irreducible
    }
}

const fn leaf(expr: Expr) -> Term {
    Term { expr, size: 1 }
}

const fn symbol(name: String, span: Span) -> Expr {
    let kind = ExprKind::Symbol(name);
    Expr { kind, span }
}

const fn number(value: f64, span: Span) -> Expr {
    let kind = ExprKind::Literal { value, unit: None };
    Expr { kind, span }
}
