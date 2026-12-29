//! Sign, definedness, and constant-evaluation analysis for Tier-1 `equiv` symbolic expressions.
//! Inputs: `&Sym`, `&SignContext`, `&[Constraint]`; outputs: `SignContext`, `bool` definedness, `u8` sign mask, `Option<Ordering>`.

use crate::ast::{CmpOp, Constraint, Expr, ExprKind};
use crate::equiv::{lower_lit, Sym};
use crate::{constants, rational::Rat};
use std::{cmp::Ordering, collections::BTreeSet};

pub(crate) const POS: u8 = 0b111;
pub(crate) const NONNEG: u8 = 0b010;
pub(crate) const NONZERO: u8 = 0b100;

#[derive(Debug, Clone, Default)]
pub(crate) struct SignContext {
    pub positive: BTreeSet<String>,
    pub nonnegative: BTreeSet<String>,
    pub nonzero: BTreeSet<String>,
    /// Locally bound parameter and variable names that shadow any built-in CODATA constants.
    pub locals: BTreeSet<String>,
}

impl SignContext {
    /// Extracts sound sign facts (`x > 0`, `x >= 0`, `x != 0`, etc.) from a slice of constraints.
    pub(crate) fn from_constraints(source: &str, constraints: &[Constraint]) -> Self {
        let mut ctx = Self::default();
        for c in constraints { ctx.add_constraint(source, c); }
        ctx
    }

    pub(crate) fn with_locals<I: IntoIterator<Item = String>>(mut self, locals: I) -> Self {
        self.locals.extend(locals);
        self
    }

    pub(crate) fn add_constraint(&mut self, source: &str, c: &Constraint) {
        let flip = |op| match op {
            CmpOp::Lt => CmpOp::Gt, CmpOp::Gt => CmpOp::Lt,
            CmpOp::Le => CmpOp::Ge, CmpOp::Ge => CmpOp::Le,
            o => o,
        };
        let (name, op, val) = match (&c.lhs.kind, &c.rhs.kind) {
            (ExprKind::Symbol(n), _) => (n, c.op, const_lit_val(source, &c.rhs)),
            (_, ExprKind::Symbol(n)) => (n, flip(c.op), const_lit_val(source, &c.lhs)),
            _ => return,
        };
        let Some(v) = val else { return };
        if (op == CmpOp::Gt && v >= 0.0) || (matches!(op, CmpOp::Ge | CmpOp::Eq) && v > 0.0) {
            self.positive.insert(name.clone());
            self.nonnegative.insert(name.clone());
            self.nonzero.insert(name.clone());
        } else if matches!(op, CmpOp::Ge | CmpOp::Eq) && v == 0.0 {
            self.nonnegative.insert(name.clone());
        } else if (op == CmpOp::Ne && v == 0.0) || (op == CmpOp::Lt && v <= 0.0) || (matches!(op, CmpOp::Le | CmpOp::Eq) && v < 0.0) {
            self.nonzero.insert(name.clone());
        }
    }
}

pub(crate) fn sym_is_pos(signs: &SignContext, s: &Sym) -> bool { sym_sign(signs, s) & 1 != 0 }
pub(crate) fn sym_is_nonneg(signs: &SignContext, s: &Sym) -> bool { sym_sign(signs, s) & NONNEG != 0 }
pub(crate) fn sym_is_nonzero(signs: &SignContext, s: &Sym) -> bool { sym_sign(signs, s) & NONZERO != 0 }

/// Recursively verifies that `f` has no unguarded division, logarithm, even root, or partial call under `signs`.
pub(crate) fn sym_is_defined(signs: &SignContext, f: &Sym) -> bool {
    match f {
        Sym::Rat(_) | Sym::Var(_) => true,
        Sym::Float(b) => f64::from_bits(*b).is_finite(),
        Sym::Add(xs) | Sym::Mul(xs) => xs.iter().all(|x| sym_is_defined(signs, x)),
        Sym::Pow(b, e) => {
            if !sym_is_defined(signs, b) || !sym_is_defined(signs, e) { return false; }
            if let Some(k) = e.as_int() {
                k > 0 || sym_is_nonzero(signs, b)
            } else if let Some(r) = e.as_rat() {
                if r.is_positive() { sym_is_nonneg(signs, b) } else { sym_is_pos(signs, b) }
            } else {
                sym_is_pos(signs, b)
            }
        }
        Sym::Call(name, args) => {
            if !args.iter().all(|a| sym_is_defined(signs, a)) { return false; }
            match (name.as_str(), args.len()) {
                ("sin" | "cos" | "exp" | "abs" | "atan" | "sinh" | "cosh" | "tanh"
                 | "floor" | "ceil" | "round", 1)
                | ("min" | "max" | "atan2", 2) => true,
                ("sqrt", 1) => sym_is_nonneg(signs, &args[0]),
                ("ln" | "log10" | "log2", 1) => sym_is_pos(signs, &args[0]),
                _ => false,
            }
        }
    }
}

/// Computes a conservative sound sign bitmask (`POS`, `NONNEG`, `NONZERO`) for `s` under `signs`.
pub(crate) fn sym_sign(signs: &SignContext, s: &Sym) -> u8 {
    match s {
        Sym::Rat(q) => if q.is_positive() { POS } else if q.is_zero() { NONNEG } else { NONZERO },
        Sym::Float(b) => {
            let v = f64::from_bits(*b);
            if !v.is_finite() { 0 } else if v > 0.0 { POS } else if v == 0.0 { NONNEG } else { NONZERO }
        }
        Sym::Var(v) => {
            let f = (u8::from(signs.nonnegative.contains(v)) * NONNEG)
                | (u8::from(signs.nonzero.contains(v)) * NONZERO);
            let pos_const = !signs.locals.contains(v)
                && constants::lookup(v).is_some_and(|c| c.value > 0.0);
            if signs.positive.contains(v) || f == (NONNEG | NONZERO) || pos_const { POS } else { f }
        }
        Sym::Add(ts) => {
            let (mut nn, mut p) = (true, false);
            for t in ts {
                let k = sym_sign(signs, t);
                nn &= k & NONNEG != 0;
                p |= k & 1 != 0;
            }
            if nn && p { POS } else if nn { NONNEG } else { 0 }
        }
        Sym::Mul(fs) => fs.iter().fold(POS, |a, f| a & sym_sign(signs, f)),
        Sym::Pow(b, e) => {
            if !sym_is_defined(signs, b) || !sym_is_defined(signs, e) { return 0; }
            let bs = sym_sign(signs, b);
            if bs & 1 != 0 {
                POS
            } else if let Some(k) = e.as_int() {
                if k == 0 { if bs & NONZERO != 0 { POS } else { 0 } }
                else if k > 0 { if k & 1 == 0 { if bs & NONZERO != 0 { POS } else { NONNEG } } else { bs } }
                else if bs & NONZERO != 0 { if k & 1 == 0 { POS } else { NONZERO } } else { 0 }
            } else if let Some(r) = e.as_rat() {
                if bs & NONNEG != 0 && r.is_positive() { NONNEG } else { 0 }
            } else {
                0
            }
        }
        Sym::Call(f, a) if a.len() == 1 && sym_is_defined(signs, &a[0]) => match f.as_str() {
            "exp" => POS,
            "abs" => if sym_sign(signs, &a[0]) & NONZERO != 0 { POS } else { NONNEG },
            _ => 0,
        },
        _ => 0,
    }
}

/// Evaluates purely constant expressions (ignoring any shadowed local names) to determine strict sign.
pub(crate) fn eval_const_sign(s: &Sym, locals: &BTreeSet<String>) -> Option<Ordering> {
    if let Some(r) = s.as_rat() { return Some(r.cmp(&Rat::ZERO)); }
    let (v, mag) = eval_const_f64(s, locals)?;
    (v.is_finite() && v != 0.0 && v.abs() > 1e-10 * mag)
        .then_some(if v > 0.0 { Ordering::Greater } else { Ordering::Less })
}

fn eval_const_f64(s: &Sym, locals: &BTreeSet<String>) -> Option<(f64, f64)> {
    match s {
        Sym::Rat(r) => { let v = r.to_f64(); v.is_finite().then_some((v, v.abs())) }
        Sym::Float(b) => { let v = f64::from_bits(*b); v.is_finite().then_some((v, v.abs())) }
        Sym::Var(n) => (!locals.contains(n)).then(|| constants::lookup(n)).flatten().map(|c| (c.value, c.value.abs())),
        Sym::Add(ts) => { let (mut s, mut m) = (0.0, 0.0); for t in ts { let (v, tm) = eval_const_f64(t, locals)?; s += v; m += tm; } s.is_finite().then_some((s, m)) }
        Sym::Mul(fs) => { let (mut p, mut m) = (1.0, 1.0); for f in fs { let (v, fm) = eval_const_f64(f, locals)?; p *= v; m *= fm; } p.is_finite().then_some((p, m)) }
        Sym::Pow(b, e) => { let ((vb, mb), (ve, me)) = (eval_const_f64(b, locals)?, eval_const_f64(e, locals)?); if (vb == 0.0 && ve <= 0.0) || mb > vb.abs() * 1e6 || me > ve.abs() * 1e6 { return None; } let r = vb.powf(ve); r.is_finite().then_some((r, r.abs())) }
        Sym::Call(f, a) if a.len() == 1 => { let (v, m) = eval_const_f64(&a[0], locals)?; if m > v.abs() * 1e6 && v != 0.0 { return None; } let r = match f.as_str() { "sin" => v.sin(), "cos" => v.cos(), "exp" => v.exp(), "ln" => v.ln(), "abs" => v.abs(), _ => return None }; r.is_finite().then_some((r, r.abs().max(1.0))) }
        _ => None,
    }
}

fn const_lit_val(source: &str, expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Literal { value, raw_int, unit } => match lower_lit(source, expr, *value, *raw_int, unit.as_ref())? {
            Sym::Rat(r) => Some(r.to_f64()),
            Sym::Float(b) => Some(f64::from_bits(b)),
            _ => None,
        },
        ExprKind::Neg(e) => const_lit_val(source, e).map(|v| -v),
        _ => None,
    }
}
