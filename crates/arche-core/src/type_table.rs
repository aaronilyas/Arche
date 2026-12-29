//! Resolved concrete expression and binding types recorded during `Inference` for `Interpreter`.
//! Inputs: AST `&Expr`/`&Block` nodes, `Span`s, `Typing`/`ValueType`; outputs: `Option<&ValueType>` lookups.

use crate::ast::{Block, Expr, ExprKind};
use crate::span::Span;
use crate::types::{Typing, ValueType};
use crate::units::Dimension;
use std::collections::BTreeMap;

/// Span key `(start_offset, end_offset)` uniquely identifying an AST node in `Resolved::source`.
pub type SpanKey = (usize, usize);

/// Side table of concrete `ValueType`s resolved during static inference, consumed by `Interpreter`.
#[derive(Debug, Clone, Default)]
pub struct TypeTable {
    exprs: BTreeMap<SpanKey, ValueType>,
    raw: BTreeMap<SpanKey, Typing>,
}

impl TypeTable {
    pub fn record(&mut self, span: Span, ty: ValueType) {
        self.exprs.insert(key(span), ty);
    }

    pub fn record_raw(&mut self, span: Span, ty: &Typing) {
        if ty.is_polymorphic() {
            self.raw.insert(key(span), ty.clone());
        } else if !matches!(ty, Typing::Unknown | Typing::Bool | Typing::Tensor(_, Some(_))) {
            if let Some(vt) = ty.settled_concrete() {
                self.exprs.entry(key(span)).or_insert(vt);
            }
        }
    }

    pub fn get(&self, span: Span) -> Option<&ValueType> {
        self.exprs.get(&key(span))
    }

    pub fn concretize_block(&mut self, block: &Block, target: &ValueType) {
        if let Some(tail) = &block.tail {
            self.concretize(tail, target);
        }
    }

    /// Pushes a concrete `target` type down into polymorphic literals, operators, composites, and branches.
    pub fn concretize(&mut self, expr: &Expr, target: &ValueType) {
        let Some(raw) = self.raw.get(&key(expr.span)).cloned() else {
            return;
        };
        if Typing::from(target).unify(&raw).is_none() {
            return;
        }
        if !matches!(target, ValueType::Scalar(_) | ValueType::Vector(..) | ValueType::Matrix(..) | ValueType::Bool) {
            self.exprs.insert(key(expr.span), target.clone());
        }
        self.concretize_children(expr, &raw, target);
    }

    fn concretize_children(&mut self, expr: &Expr, raw: &Typing, target: &ValueType) {
        let int_lit_child = || match target {
            ValueType::Int | ValueType::Rat => ValueType::Int,
            ValueType::Scalar(d) if *raw == Typing::ZeroLit => ValueType::Scalar(*d),
            _ => ValueType::Scalar(Dimension::DIMENSIONLESS),
        };
        match &expr.kind {
            ExprKind::Literal { .. } | ExprKind::Bool(_) | ExprKind::Symbol(_) => {}
            ExprKind::Neg(inner) => {
                let child = if matches!(raw, Typing::IntLit | Typing::ZeroLit) {
                    int_lit_child()
                } else {
                    target.clone()
                };
                self.concretize(inner, &child);
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                let child = if matches!(raw, Typing::IntLit | Typing::ZeroLit) {
                    int_lit_child()
                } else {
                    target.clone()
                };
                self.concretize(lhs, &child);
                self.concretize(rhs, &child);
            }
            ExprKind::Pow { base, exponent } => {
                let child = int_lit_child();
                self.concretize(base, &child);
                self.concretize(exponent, &child);
            }
            ExprKind::Call { function, args } => match function.name.as_str() {
                "abs" => {
                    if let [a] = args.as_slice() {
                        if matches!(self.raw.get(&key(a.span)), Some(Typing::Complex(_))) {
                            if let ValueType::Scalar(d) = target {
                                self.concretize(a, &ValueType::Complex(*d));
                            }
                        } else {
                            let child = int_lit_child();
                            self.concretize(a, &child);
                        }
                    }
                }
                "re" | "im" => {
                    if let ([a], ValueType::Scalar(d)) = (args.as_slice(), target) {
                        if matches!(self.raw.get(&key(a.span)), Some(Typing::Complex(_))) {
                            self.concretize(a, &ValueType::Complex(*d));
                        }
                    }
                }
                "conj" => {
                    if let [a] = args.as_slice() {
                        self.concretize(a, target);
                    }
                }
                "min" | "max" | "pow" => {
                    if let [a, b] = args.as_slice() {
                        let child = if matches!(raw, Typing::IntLit | Typing::ZeroLit) {
                            int_lit_child()
                        } else {
                            target.clone()
                        };
                        self.concretize(a, &child);
                        self.concretize(b, &child);
                    }
                }
                _ => {}
            },
            ExprKind::Field(f) if matches!(f.field.name.as_str(), "re" | "im") => {
                if let ValueType::Scalar(d) = target {
                    self.concretize(&f.base, &ValueType::Complex(*d));
                }
            }
            ExprKind::Vector(items) => match target {
                ValueType::List(elem) => {
                    for item in items {
                        self.concretize(item, elem);
                    }
                }
                ValueType::Vector(_, d) => {
                    let elem = ValueType::Scalar(*d);
                    for item in items {
                        self.concretize(item, &elem);
                    }
                }
                ValueType::Matrix(_, cols, d) => {
                    let row = ValueType::Vector(*cols, *d);
                    for item in items {
                        self.concretize(item, &row);
                    }
                }
                _ => {}
            },
            ExprKind::Tuple(items) => {
                if let ValueType::Tuple(tys) = target {
                    for (item, ty) in items.iter().zip(tys) {
                        self.concretize(item, ty);
                    }
                }
            }
            ExprKind::Index { base, .. } => {
                if matches!(self.raw.get(&key(base.span)), Some(Typing::List(_))) {
                    self.concretize(base, &ValueType::List(Box::new(target.clone())));
                }
            }
            ExprKind::TupleIndex { base, index } => {
                if let Some(Typing::Tuple(ts)) = self.raw.get(&key(base.span)).cloned() {
                    if *index < ts.len() {
                        let mut tys = Vec::with_capacity(ts.len());
                        for (i, t) in ts.iter().enumerate() {
                            if i == *index {
                                tys.push(target.clone());
                            } else if let Some(vt) = t.settled() {
                                tys.push(vt);
                            } else {
                                return;
                            }
                        }
                        self.concretize(base, &ValueType::Tuple(tys));
                    }
                }
            }
            ExprKind::If(branches) => {
                self.concretize_block(&branches.then, target);
                if let Some(otherwise) = &branches.otherwise {
                    self.concretize_block(otherwise, target);
                }
            }
            ExprKind::Match(m) => {
                for arm in &m.arms {
                    self.concretize(&arm.body, target);
                }
            }
            ExprKind::Block(block) => self.concretize_block(block, target),
            ExprKind::Derive(db) => self.concretize(&db.conclude, target),
            ExprKind::Closure(cl) => {
                if let ValueType::Fn(sig) = target {
                    self.concretize(&cl.body, &sig.1);
                }
            }
            _ => {}
        }
    }
}

pub(crate) const fn span_key(span: Span) -> SpanKey {
    (span.start.offset, span.end.offset)
}

const fn key(span: Span) -> SpanKey {
    span_key(span)
}
