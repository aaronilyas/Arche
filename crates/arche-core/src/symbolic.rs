//! Reduction of expressions of any type to scalar arithmetic on named quantities, one expression per component.
//! Inputs: type-checked `&Expr`, `Geometry`, `&Scope`; outputs: `Outcome<Tensor<Expr>>` and the opaque quantities used.

use crate::algebra::{Algebra, Outcome, Tensor, Value};
use crate::ast::{BinaryOp, Expr, ExprKind, Ident, UnitExpr};
use crate::constants;
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Evaluation, Halt, Number};
use crate::functions::{lookup, Function, Operator};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::interp::Interpreter;
use crate::rational::Rat;
use crate::scope::{collect_symbols, Binding, Scope};
use crate::signature::Context;
use crate::span::Span;
use crate::type_table::TypeTable;
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;
use std::collections::BTreeMap;

const MAX_TERM: usize = 1024;

pub struct Reducer<'a> {
    pub context: Context<'a>,
    pub local_types: Option<&'a TypeTable>,
    pub scope: &'a Scope,
    pub opaque: BTreeMap<String, Option<Dimension>>,
    pub preserve_constants: bool,
}

#[derive(Clone)]
pub struct Term {
    expr: Expr,
    size: usize,
}

impl<'a> Reducer<'a> {
    pub const fn new(context: Context<'a>, scope: &'a Scope) -> Self {
        Self { context, local_types: None, scope, opaque: BTreeMap::new(), preserve_constants: false }
    }

    pub const fn with_types(mut self, types: &'a TypeTable) -> Self { self.local_types = Some(types); self }

    pub const fn preserve_constants(mut self) -> Self { self.preserve_constants = true; self }

    /// Evaluates `expr` symbolically while preserving `Int`, `Rat`, `Bool`, and `Complex` values.
    pub fn reduce_value(&mut self, expr: &'a Expr, geometry: Geometry) -> Outcome<Value<Expr>> {
        if self.can_bypass(expr, geometry) {
            return Ok(Value::Tensor(Tensor::scalar(expr.clone())));
        }
        let (context, local_types) = (self.context, self.local_types);
        let mut interp = Interpreter::new(context, Symbolic(self), geometry);
        if let Some(t) = local_types { interp = interp.with_local_types(t); }
        let value = match interp.eval(expr) {
            Err(Halt::Irreducible) => {
                self.require_sound(expr)?;
                let name = match &expr.kind {
                    ExprKind::Symbol(name) => name.clone(),
                    _ => self.opaque_name(expr),
                };
                self.opaque.insert(name.clone(), Some(Dimension::DIMENSIONLESS));
                return Ok(Value::Tensor(Tensor::scalar(symbol(name, expr.span))));
            }
            result => result?,
        };
        Ok(match value {
            Value::Tensor(t) => Value::Tensor(Tensor {
                shape: t.shape,
                items: t.items.into_iter().map(|term| term.expr).collect(),
            }),
            Value::Bool(v) => Value::Bool(v),
            Value::Int(n) => Value::Int(n),
            Value::Rat(r) => Value::Rat(r),
            Value::Complex(re, im) => Value::Complex(re.expr, im.expr),
            _ => return Err(Halt::Irreducible),
        })
    }

    /// Reduces a function `Block` symbolically to its scalar component expressions.
    pub fn reduce_block(&mut self, block: &'a crate::ast::Block, geometry: Geometry) -> Outcome<Tensor<Expr>> {
        let (ctx, lt) = (self.context, self.local_types);
        let mut interp = Interpreter::new(ctx, Symbolic(self), geometry);
        if let Some(t) = lt { interp = interp.with_local_types(t); }
        let val = match interp.block(block)? {
            crate::interp_block::Flow::End(Some(v)) | crate::interp_block::Flow::Return(v) => v,
            _ => return Err(Halt::Irreducible),
        };
        match val {
            Value::Tensor(t) => Ok(Tensor { shape: t.shape, items: t.items.into_iter().map(|t| t.expr).collect() }),
            Value::Bool(v) => Ok(Tensor::scalar(number(f64::from(u8::from(v)), block.span))),
            Value::Int(n) => Ok(Tensor::scalar(number(n as f64, block.span))),
            Value::Rat(r) => Ok(Tensor::scalar(number(r.to_f64(), block.span))),
            _ => Err(Halt::Irreducible),
        }
    }

    /// Reduces `expr` to its components in order, preserving its tensor shape; a `bool` is 0 or 1.
    pub fn reduce(&mut self, expr: &'a Expr, geometry: Geometry) -> Outcome<Tensor<Expr>> {
        Ok(match self.reduce_value(expr, geometry)? {
            Value::Tensor(tensor) => tensor,
            Value::Bool(v) => Tensor::scalar(number(f64::from(u8::from(v)), expr.span)),
            Value::Int(n) => Tensor::scalar(number(n as f64, expr.span)),
            Value::Rat(r) => Tensor::scalar(number(r.to_f64(), expr.span)),
            Value::Complex(re, im) => Tensor { shape: Shape::Vector(2), items: vec![re, im] },
            _ => return Err(Halt::Irreducible),
        })
    }

    /// Whether `expr` is already plain 1D scalar arithmetic that needs no symbolic reduction or cloning.
    pub fn can_bypass(&self, expr: &Expr, geometry: Geometry) -> bool {
        if geometry != Geometry::Line {
            return false;
        }
        let non_scalar = self.local_types.and_then(|t| t.get(expr.span))
            .or_else(|| self.context.expr_types.get(expr.span))
            .is_some_and(|vt| !matches!(vt, ValueType::Scalar(_)));
        !non_scalar && is_plain_scalar(self.scope, expr)
    }

    fn require_sound(&self, expr: &Expr) -> Outcome<()> {
        let mut symbols = Vec::new();
        collect_symbols(expr, &mut symbols);
        let failed = symbols.iter().any(|(name, _)| {
            self.scope.symbols.get(*name).is_some_and(|s| s.binding == Binding::Failed)
        });
        if failed { Err(Halt::Blocked) } else { Ok(()) }
    }

    fn opaque_name(&self, expr: &Expr) -> String {
        let text = expr.span.slice(self.context.source).split_whitespace().collect::<Vec<_>>().join(" ");
        if text.contains('(') { text } else { format!("({text})") }
    }

    fn evaluate(&self, term: &Term) -> Outcome<Option<Number>> {
        Evaluation { source: self.context.source, scope: self.scope, unknowns: Vec::new() }.eval(&term.expr)
    }
}

struct Symbolic<'r, 'a>(&'r mut Reducer<'a>);

impl Symbolic<'_, '_> {
    fn term(&self, kind: ExprKind, span: Span, size: usize) -> Outcome<Term> {
        let expr = Expr { kind, span };
        let term = Term { expr, size };
        if size <= MAX_TERM {
            return Ok(term);
        }
        let value = self.0.evaluate(&term)?.ok_or(Halt::Irreducible)?;
        Ok(leaf(number(value.value, span)))
    }

    fn call_args(&self, expr: &Expr, name: &str, args: Vec<Term>) -> Outcome<Term> {
        let function = Ident { name: name.to_owned(), span: expr.span };
        let size = args.iter().map(|t| t.size).sum::<usize>() + 1;
        let args = args.into_iter().map(|t| t.expr).collect();
        self.term(ExprKind::Call { function, args }, expr.span, size)
    }
}

impl Algebra for Symbolic<'_, '_> {
    type Scalar = Term;
    const MAX_STEPS: usize = 20_000;

    fn literal(&mut self, expr: &Expr, _: f64, _: Option<&UnitExpr>) -> Outcome<Term> { Ok(leaf(expr.clone())) }
    fn number(&mut self, value: f64, span: Span) -> Term { leaf(number(value, span)) }

    fn free(&mut self, expr: &Expr, name: &str) -> Outcome<Value<Term>> {
        let Some(found) = self.0.scope.symbols.get(name) else {
            if !self.0.preserve_constants {
                if let Some(constant) = constants::lookup(name) {
                    return Ok(Value::Tensor(Tensor::scalar(leaf(number(constant.value, expr.span)))));
                }
            }
            let items = vec![leaf(symbol(name.to_owned(), expr.span))];
            return Ok(Value::Tensor(Tensor { shape: Shape::Scalar, items }));
        };
        let shape = match found.ty.as_ref() {
            Some(ValueType::Bool) => return match found.binding {
                Binding::Known(v) => Ok(Value::Bool(v != 0.0)),
                Binding::Failed => Err(Halt::Blocked),
                _ => Err(Halt::Irreducible),
            },
            Some(ValueType::Int) => return match found.binding {
                Binding::KnownInt(n) => Ok(Value::Int(n)),
                Binding::Known(v) => Ok(Value::Int(v as i64)),
                Binding::Failed => Err(Halt::Blocked),
                _ => Err(Halt::Irreducible),
            },
            Some(ValueType::Rat) => return match found.binding {
                Binding::KnownRat(r) => Ok(Value::Rat(r)),
                Binding::KnownInt(n) => Ok(Value::Rat(Rat::from_int(i128::from(n)))),
                Binding::Failed => Err(Halt::Blocked),
                _ => Err(Halt::Irreducible),
            },
            Some(ValueType::Complex(_)) => return match found.binding {
                Binding::KnownComplex(re, im) => Ok(Value::Complex(leaf(number(re, expr.span)), leaf(number(im, expr.span)))),
                Binding::Failed => Err(Halt::Blocked),
                _ => Ok(Value::Complex(leaf(symbol(format!("{name}.re"), expr.span)), leaf(symbol(format!("{name}.im"), expr.span)))),
            },
            ty => ty.map_or(Shape::Scalar, ValueType::shape),
        };
        let names = shape.component_names(name).into_iter();
        let items = names.map(|name| leaf(symbol(name, expr.span))).collect();
        Ok(Value::Tensor(Tensor { shape, items }))
    }

    fn negate(&mut self, expr: &Expr, operand: Term) -> Outcome<Term> {
        self.term(ExprKind::Neg(Box::new(operand.expr)), expr.span, operand.size + 1)
    }
    fn binary(&mut self, expr: &Expr, op: BinaryOp, lhs: Term, rhs: Term) -> Outcome<Term> {
        let kind = ExprKind::Binary { op, lhs: Box::new(lhs.expr), rhs: Box::new(rhs.expr) };
        self.term(kind, expr.span, lhs.size + rhs.size + 1)
    }
    fn power(&mut self, expr: &Expr, base: Term, exp: Term, int_exp: Option<i8>) -> Outcome<Term> {
        let (exp_expr, exp_size) = match int_exp { Some(n) => (int_literal(n, expr.span), 1), None => (exp.expr, exp.size) };
        self.term(ExprKind::Pow { base: Box::new(base.expr), exponent: Box::new(exp_expr) }, expr.span, base.size + exp_size + 1)
    }
    fn apply(&mut self, expr: &Expr, name: &str, _: Function, arg: Term) -> Outcome<Term> { self.call_args(expr, name, vec![arg]) }
    fn apply2(&mut self, expr: &Expr, name: &str, _: Function, lhs: Term, rhs: Term) -> Outcome<Term> { self.call_args(expr, name, vec![lhs, rhs]) }

    fn differentiate(&mut self, expr: &Expr, name: &str, op: Operator, geometry: Geometry, arg: Tensor<Term>) -> Outcome<Tensor<Term>> {
        let known = match op {
            Operator::Componentwise => true,
            Operator::Grad => geometry == Geometry::Line,
            Operator::Div | Operator::Curl => arg.shape == Shape::Scalar,
        };
        if !known { return Err(Halt::Irreducible); }
        arg.map(|item| self.call_args(expr, name, vec![item]))
    }

    fn concrete(&mut self, _: &Expr, scalar: &Term) -> Outcome<Number> {
        self.0.evaluate(scalar)?.ok_or(Halt::Irreducible)
    }

    fn recover(&mut self, expr: &Expr, geometry: Geometry) -> Outcome<Value<Term>> {
        self.0.require_sound(expr)?;
        let mut ignored = Vec::new();
        let ty = Inference::new(self.0.context, self.0.scope, geometry, &mut ignored).infer(expr);
        let Typing::Tensor(shape, dimension) = ty else { return Err(Halt::Irreducible); };
        let names = shape.component_names(&self.0.opaque_name(expr));
        self.0.opaque.extend(names.iter().map(|n| (n.clone(), dimension)));
        let items = names.into_iter().map(|n| leaf(symbol(n, expr.span))).collect();
        Ok(Value::Tensor(Tensor { shape, items }))
    }

    fn fail(&self, span: Span, reason: String) -> Halt {
        let error = ArcheError::InvalidExpression { expression: span.slice(self.0.context.source).to_owned(), reason };
        Halt::Invalid(vec![Diagnostic::new(error, span)])
    }

    fn exhausted(&self, _: Span, _: String) -> Halt { Halt::Irreducible }
}

/// Whether `expr` uses only plain scalar arithmetic, known scalar symbols, and scalar built-ins.
pub(crate) fn is_plain_scalar(scope: &Scope, expr: &Expr) -> bool {
    let mut plain = true;
    let mut visit = |expr: &Expr| {
        plain &= match &expr.kind {
            ExprKind::Literal { .. } | ExprKind::Neg(_) | ExprKind::Binary { .. } | ExprKind::Pow { .. } => true,
            ExprKind::Symbol(name) => scope.symbols.get(name).map_or_else(
                || constants::lookup(name).is_none(),
                |sym| matches!(sym.ty, None | Some(ValueType::Scalar(_))),
            ),
            ExprKind::Call { function, .. } => matches!(
                lookup(&function.name),
                Some(
                    Function::Transcendental(_) | Function::Abs | Function::Sqrt
                        | Function::Floor | Function::Ceil | Function::Round
                        | Function::Atan2 | Function::Min | Function::Max | Function::Pow
                        | Function::Derivative(..)
                )
            ),
            _ => false,
        }
    };
    expr.walk(&mut visit, &mut |_| {});
    plain
}

const fn leaf(expr: Expr) -> Term { Term { expr, size: 1 } }
const fn symbol(name: String, span: Span) -> Expr { Expr { kind: ExprKind::Symbol(name), span } }
const fn number(value: f64, span: Span) -> Expr {
    Expr { kind: ExprKind::Literal { value, raw_int: None, unit: None }, span }
}
fn int_literal(n: i8, span: Span) -> Expr {
    if n < 0 {
        let pos = i64::from(n.unsigned_abs());
        let inner = Expr { kind: ExprKind::Literal { value: pos as f64, raw_int: Some(pos), unit: None }, span };
        Expr { kind: ExprKind::Neg(Box::new(inner)), span }
    } else {
        Expr { kind: ExprKind::Literal { value: f64::from(n), raw_int: Some(i64::from(n)), unit: None }, span }
    }
}
