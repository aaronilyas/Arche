//! Canonical AST expression, constraint, and equation normalization for structural tamper detection.
//! Inputs: `&str` source and `&Expr`/`&Constraint`/`&Equation`; outputs: canonical normalized `String`s and `Span`/`Diagnostic` helpers.

use crate::ast::{
    BinaryOp, CmpOp, Constraint, Equation, Expr, ExprKind, Item, LogicOp, NetworkReqKind, UnitExpr,
};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::quantity::resolve_unit_scale;
use crate::span::Span;
use crate::units::Dimension;

/// Normalizes a constraint (kind + canonical comparison) structurally for tamper detection.
pub fn norm_constraint(source: &str, c: &Constraint) -> String {
    format!("{:?}:{}", c.kind, norm_cmp(source, c.op, &c.lhs, &c.rhs))
}

/// Normalizes a comparison canonically (`>` -> flipped `<`, `>=` -> flipped `<=`, symmetric `==`/`!=`).
pub fn norm_cmp(source: &str, op: CmpOp, lhs: &Expr, rhs: &Expr) -> String {
    let (l, r) = (norm_expr(source, lhs), norm_expr(source, rhs));
    match op {
        CmpOp::Lt => format!("lt({l},{r})"),
        CmpOp::Le => format!("le({l},{r})"),
        CmpOp::Gt => format!("lt({r},{l})"),
        CmpOp::Ge => format!("le({r},{l})"),
        CmpOp::Eq => if l <= r { format!("eq({l},{r})") } else { format!("eq({r},{l})") },
        CmpOp::Ne => if l <= r { format!("ne({l},{r})") } else { format!("ne({r},{l})") },
    }
}

/// Normalizes an equation `lhs = rhs` symmetrically.
pub fn norm_equation(source: &str, eq: &Equation) -> String {
    norm_cmp(source, CmpOp::Eq, &eq.lhs, &eq.rhs)
}

/// Normalizes an expression AST canonically, resolving SI-equivalent literals and commutative ops.
pub fn norm_expr(source: &str, expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Literal { value, unit, .. } => norm_literal(source, *value, unit.as_ref()),
        ExprKind::Symbol(name) => format!("sym({name})"),
        ExprKind::Bool(b) => format!("bool({b})"),
        ExprKind::Neg(inner) => match &inner.kind {
            ExprKind::Neg(double) => norm_expr(source, double),
            ExprKind::Literal { value, unit, .. }
                if unit.as_ref().is_none_or(|u| resolve_unit_scale(source, u).is_ok_and(|s| !s.is_affine())) =>
            {
                norm_literal(source, -*value, unit.as_ref())
            }
            _ => format!("neg({})", norm_expr(source, inner)),
        },
        ExprKind::Not(inner) => format!("not({})", norm_expr(source, inner)),
        ExprKind::Binary { op: BinaryOp::Add, .. } => {
            let mut terms = Vec::new();
            collect_assoc(source, expr, BinaryOp::Add, &mut terms);
            terms.sort();
            format!("add({})", terms.join(","))
        }
        ExprKind::Binary { op: BinaryOp::Mul, .. } => {
            let mut terms = Vec::new();
            collect_assoc(source, expr, BinaryOp::Mul, &mut terms);
            terms.sort();
            format!("mul({})", terms.join(","))
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let tag = match op {
                BinaryOp::Sub => "sub",
                BinaryOp::Div => "div",
                BinaryOp::Mod => "mod",
                BinaryOp::Add | BinaryOp::Mul => "bin",
            };
            format!("{tag}({},{})", norm_expr(source, lhs), norm_expr(source, rhs))
        }
        ExprKind::Pow { base, exponent } => {
            format!("pow({},{})", norm_expr(source, base), norm_expr(source, exponent))
        }
        ExprKind::Call { function, args } => {
            let parts: Vec<_> = args.iter().map(|a| norm_expr(source, a)).collect();
            format!("call({},{})", function.name, parts.join(","))
        }
        ExprKind::MethodCall(mc) => {
            let parts: Vec<_> = mc.args.iter().map(|a| norm_expr(source, a)).collect();
            format!("mcall({},{},{})", norm_expr(source, &mc.receiver), mc.method.name, parts.join(","))
        }
        ExprKind::Field(f) => format!("field({},{})", norm_expr(source, &f.base), f.field.name),
        ExprKind::Index { base, index } => {
            format!("idx({},{})", norm_expr(source, base), norm_expr(source, index))
        }
        ExprKind::TupleIndex { base, index } => format!("tidx({},{index})", norm_expr(source, base)),
        ExprKind::Vector(items) => {
            let parts: Vec<_> = items.iter().map(|a| norm_expr(source, a)).collect();
            format!("vec({})", parts.join(","))
        }
        ExprKind::Tuple(items) => {
            let parts: Vec<_> = items.iter().map(|a| norm_expr(source, a)).collect();
            format!("tup({})", parts.join(","))
        }
        ExprKind::Compare { op, lhs, rhs } => norm_cmp(source, *op, lhs, rhs),
        ExprKind::Logic { op, lhs, rhs } => {
            let tag = match op { LogicOp::And => "and", LogicOp::Or => "or" };
            let (l, r) = (norm_expr(source, lhs), norm_expr(source, rhs));
            if l <= r { format!("{tag}({l},{r})") } else { format!("{tag}({r},{l})") }
        }
        _ => expr.span.slice(source).split_whitespace().collect::<Vec<_>>().join(" "),
    }
}

fn collect_assoc(source: &str, expr: &Expr, target: BinaryOp, out: &mut Vec<String>) {
    if let ExprKind::Binary { op, lhs, rhs } = &expr.kind {
        if *op == target {
            collect_assoc(source, lhs, target, out);
            collect_assoc(source, rhs, target, out);
            return;
        }
    }
    out.push(norm_expr(source, expr));
}

fn norm_literal(source: &str, value: f64, unit: Option<&UnitExpr>) -> String {
    let (si, dim) = match unit {
        Some(u) => match resolve_unit_scale(source, u) {
            Ok(scale) => (scale.to_si(value), scale.dimension),
            Err(_) => return format!("raw({value:.12e},{})", u.span.slice(source).trim()),
        },
        None => (value, Dimension::DIMENSIONLESS),
    };
    if si == 0.0 {
        return "0".to_owned();
    }
    format!("lit({si:.12e},{dim})")
}

pub(crate) const fn net_req_name(kind: NetworkReqKind) -> &'static str {
    match kind {
        NetworkReqKind::ElementBalance => "element_balance",
        NetworkReqKind::ChargeBalance => "charge_balance",
        NetworkReqKind::DetailedBalance => "detailed_balance",
    }
}

pub(crate) fn item_span(item: &Item) -> Span {
    match item {
        Item::Import(d) => d.span,
        Item::Function(d) => d.span,
        Item::Struct(d) => d.span,
        Item::Enum(d) => d.span,
        Item::Trait(d) => d.span,
        Item::Field(d) => d.span,
        Item::System(d) => d.span,
        Item::Diagram(d) => d.span,
        Item::Molecule(d) => d.span,
        Item::Network(d) => d.span,
        Item::Spec(d) => d.span,
        Item::Implements(d) => d.span,
    }
}

pub(crate) fn spec_err(
    spec: impl Into<String>,
    target: impl Into<String>,
    reason: impl Into<String>,
    span: Span,
) -> Diagnostic {
    Diagnostic::new(
        ArcheError::SpecContractViolated { spec: spec.into(), target: target.into(), reason: reason.into() },
        span,
    )
}
