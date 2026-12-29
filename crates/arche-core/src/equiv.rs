//! Tier-1 sound algebraic equivalence and inequality checker over bounded canonical symbolic expressions.
//! Inputs: `&Expr`, `CmpOp`, bindings `&[(String, Expr)]`, `&SignContext`; outputs: `EquivVerdict`, `SignContext`, `bool`.

use crate::ast::{BinaryOp, CmpOp, Expr, ExprKind, UnitExpr};
pub(crate) use crate::equiv_sign::SignContext;
use crate::equiv_sign::{eval_const_sign, sym_is_defined, sym_is_nonneg, sym_is_nonzero, sym_is_pos};
use crate::{quantity::{apply_unit_rat, resolve_unit_scale}, rational::Rat, unit_table::RatScale};
use std::{cmp::Ordering, collections::BTreeMap};

const MAX_DEPTH: usize = 32;
const MAX_TERMS: usize = 48;
const MAX_BUDGET: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EquivVerdict { Proved, Undecided }

/// Returns true iff `expr` is provably defined (no unguarded div-by-zero, log, even root, etc.) under `signs`.
pub(crate) fn is_expr_defined(source: &str, expr: &Expr, bindings: &[(String, Expr)], signs: &SignContext) -> bool {
    let mut ctx = Ctx::new(source, bindings, signs, false);
    ctx.lower(expr).is_some_and(|s| ctx.is_defined(&s))
}

/// Checks whether `lhs <op> rhs` holds algebraically after substituting `bindings` under `signs`.
pub(crate) fn check_equiv(source: &str, lhs: &Expr, op: CmpOp, rhs: &Expr, bindings: &[(String, Expr)], signs: &SignContext) -> EquivVerdict {
    let ok = match op {
        CmpOp::Eq => check_eq(source, lhs, rhs, bindings, signs),
        CmpOp::Gt => check_ineq(source, lhs, rhs, bindings, signs, CmpOp::Gt),
        CmpOp::Lt => check_ineq(source, rhs, lhs, bindings, signs, CmpOp::Gt),
        CmpOp::Ge => check_ineq(source, lhs, rhs, bindings, signs, CmpOp::Ge) || check_eq(source, lhs, rhs, bindings, signs),
        CmpOp::Le => check_ineq(source, rhs, lhs, bindings, signs, CmpOp::Ge) || check_eq(source, lhs, rhs, bindings, signs),
        CmpOp::Ne => check_ineq(source, lhs, rhs, bindings, signs, CmpOp::Ne) || check_ineq(source, rhs, lhs, bindings, signs, CmpOp::Gt),
    };
    if ok { EquivVerdict::Proved } else { EquivVerdict::Undecided }
}

fn check_eq(source: &str, lhs: &Expr, rhs: &Expr, bindings: &[(String, Expr)], signs: &SignContext) -> bool {
    for expand in [false, true] {
        let mut ctx = Ctx::new(source, bindings, signs, expand);
        let (Some(a), Some(b)) = (ctx.lower(lhs), ctx.lower(rhs)) else { continue };
        if !ctx.is_defined(&a) || !ctx.is_defined(&b) { continue; }
        if a == b || ctx.sub(a, b).is_some_and(|d| d.is_zero() || (expand && clear_denoms(&mut ctx, d).is_some_and(|z| z.is_zero()))) {
            return true;
        }
    }
    false
}

fn check_ineq(source: &str, lhs: &Expr, rhs: &Expr, bindings: &[(String, Expr)], signs: &SignContext, op: CmpOp) -> bool {
    for expand in [false, true] {
        let mut ctx = Ctx::new(source, bindings, signs, expand);
        let (Some(a), Some(b)) = (ctx.lower(lhs), ctx.lower(rhs)) else { continue };
        if !ctx.is_defined(&a) || !ctx.is_defined(&b) { continue; }
        let Some(d) = ctx.sub(a, b) else { continue };
        let csign = eval_const_sign(&d, &signs.locals);
        let holds = match op {
            CmpOp::Gt => ctx.is_pos(&d) || csign == Some(Ordering::Greater),
            CmpOp::Ge => ctx.is_nonneg(&d) || matches!(csign, Some(Ordering::Greater | Ordering::Equal)),
            CmpOp::Ne => ctx.is_nonzero(&d) || matches!(csign, Some(Ordering::Greater | Ordering::Less)),
            _ => false,
        };
        if holds { return true; }
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Sym { Rat(Rat), Float(u64), Var(String), Add(Vec<Sym>), Mul(Vec<Sym>), Pow(Box<Sym>, Box<Sym>), Call(String, Vec<Sym>) }
impl Sym {
    const ZERO: Self = Self::Rat(Rat::ZERO);
    const ONE: Self = Self::Rat(Rat::ONE);
    fn is_zero(&self) -> bool { match self { Self::Rat(r) => r.is_zero(), Self::Float(b) => f64::from_bits(*b) == 0.0, _ => false } }
    fn is_one(&self) -> bool { matches!(self, Self::Rat(r) if *r == Rat::ONE) }
    pub(crate) fn as_rat(&self) -> Option<Rat> { match self { Self::Rat(r) => Some(*r), _ => None } }
    pub(crate) fn as_int(&self) -> Option<i128> { self.as_rat().filter(|r| r.den() == 1).map(Rat::num) }
    fn is_even_int(&self) -> bool { self.as_int().is_some_and(|n| n != 0 && n & 1 == 0) }
}

struct Ctx<'a> { source: &'a str, bindings: &'a [(String, Expr)], signs: &'a SignContext, expand: bool, budget: usize }
impl<'a> Ctx<'a> {
    const fn new(source: &'a str, bindings: &'a [(String, Expr)], signs: &'a SignContext, expand: bool) -> Self { Self { source, bindings, signs, expand, budget: MAX_BUDGET } }
    fn tick(&mut self) -> Option<()> { self.budget = self.budget.checked_sub(1)?; Some(()) }
    fn lower(&mut self, expr: &Expr) -> Option<Sym> { self.lower_at(expr, self.bindings.len(), 0) }
    fn neg(&mut self, s: Sym) -> Option<Sym> { self.mk_mul(vec![Sym::Rat(Rat::from_int(-1)), s]) }
    fn sub(&mut self, a: Sym, b: Sym) -> Option<Sym> { let nb = self.neg(b)?; self.mk_add(vec![a, nb]) }
    fn is_pos(&self, s: &Sym) -> bool { sym_is_pos(self.signs, s) }
    fn is_nonneg(&self, s: &Sym) -> bool { sym_is_nonneg(self.signs, s) }
    fn is_nonzero(&self, s: &Sym) -> bool { sym_is_nonzero(self.signs, s) }
    fn is_defined(&self, f: &Sym) -> bool { sym_is_defined(self.signs, f) }
    fn flip(&mut self, s: Sym) -> Option<Sym> { match s { Sym::Add(ts) => { let mut v = Vec::with_capacity(ts.len()); for t in ts { v.push(self.neg(t)?); } self.mk_add(v) } o => self.neg(o) } }
    fn lower_at(&mut self, expr: &Expr, env: usize, depth: usize) -> Option<Sym> {
        if depth > MAX_DEPTH { return None; }
        self.tick()?;
        match &expr.kind {
            ExprKind::Literal { value, raw_int, unit } => lower_lit(self.source, expr, *value, *raw_int, unit.as_ref()),
            ExprKind::Symbol(n) => self.bindings[..env].iter().rposition(|(k, _)| k == n).map_or_else(|| Some(Sym::Var(n.clone())), |i| self.lower_at(&self.bindings[i].1, i, depth + 1)),
            ExprKind::Neg(e) => { let s = self.lower_at(e, env, depth + 1)?; self.neg(s) }
            ExprKind::Binary { op, lhs, rhs } => { let (a, b) = (self.lower_at(lhs, env, depth + 1)?, self.lower_at(rhs, env, depth + 1)?); match op { BinaryOp::Add => self.mk_add(vec![a, b]), BinaryOp::Sub => self.sub(a, b), BinaryOp::Mul => self.mk_mul(vec![a, b]), BinaryOp::Div => { let inv = self.mk_pow(b, Sym::Rat(Rat::from_int(-1)))?; self.mk_mul(vec![a, inv]) } BinaryOp::Mod => None } }
            ExprKind::Pow { base, exponent } => { let (a, b) = (self.lower_at(base, env, depth + 1)?, self.lower_at(exponent, env, depth + 1)?); self.mk_pow(a, b) }
            ExprKind::Call { function, args } => { let mut v = Vec::with_capacity(args.len()); for a in args { v.push(self.lower_at(a, env, depth + 1)?); } self.mk_call(&function.name, v) }
            _ => None,
        }
    }
    fn mk_call(&mut self, name: &str, mut args: Vec<Sym>) -> Option<Sym> {
        self.tick()?;
        match (name, args.len()) {
            ("sqrt", 1) => self.mk_pow(args.remove(0), Sym::Rat(Rat::new(1, 2)?)),
            ("pow", 2) => { let e = args.remove(1); self.mk_pow(args.remove(0), e) }
            ("sin", 1) => match args.remove(0) { x if x.is_zero() => Some(Sym::ZERO), x if has_neg_lead(&x) => { let p = self.flip(x)?; let s = self.mk_call("sin", vec![p])?; self.neg(s) } x => Some(Sym::Call("sin".into(), vec![x])) },
            ("cos", 1) => match args.remove(0) { x if x.is_zero() => Some(Sym::ONE), x if has_neg_lead(&x) => { let p = self.flip(x)?; self.mk_call("cos", vec![p]) } x => Some(Sym::Call("cos".into(), vec![x])) },
            ("exp", 1) => self.mk_exp(args.remove(0)),
            ("ln", 1) => match args.remove(0) {
                x if x.is_one() => Some(Sym::ZERO),
                Sym::Call(ref f, ref a) if f == "exp" && a.len() == 1 && self.is_defined(&a[0]) => Some(a[0].clone()),
                Sym::Pow(b, e) if self.is_pos(&b) => { let l = self.mk_call("ln", vec![*b])?; self.mk_mul(vec![*e, l]) }
                Sym::Mul(fs) if fs.iter().all(|f| self.is_pos(f)) => { let mut ts = Vec::with_capacity(fs.len()); for f in fs { ts.push(self.mk_call("ln", vec![f])?); } self.mk_add(ts) }
                x => Some(Sym::Call("ln".into(), vec![x])),
            },
            ("abs", 1) => match args.remove(0) { x if self.is_nonneg(&x) => Some(x), x if has_neg_lead(&x) => { let p = self.flip(x)?; self.mk_call("abs", vec![p]) } x => Some(Sym::Call("abs".into(), vec![x])) },
            _ => Some(Sym::Call(name.into(), args)),
        }
    }
    fn extract_ln(&self, t: &Sym) -> Option<(Sym, Sym)> {
        let fs = match t { Sym::Mul(v) => v.as_slice(), _ => std::slice::from_ref(t) };
        let i = fs.iter().position(|f| matches!(f, Sym::Call(n, a) if n == "ln" && a.len() == 1 && self.is_pos(&a[0])))?;
        let Sym::Call(_, a) = &fs[i] else { return None };
        let mut r: Vec<Sym> = fs.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, y)| y.clone()).collect();
        Some((a[0].clone(), match r.len() { 0 => Sym::ONE, 1 => r.remove(0), _ => Sym::Mul(r) }))
    }
    fn mk_exp(&mut self, x: Sym) -> Option<Sym> {
        if x.is_zero() { return Some(Sym::ONE); }
        if let Some((u, k)) = self.extract_ln(&x) { return self.mk_pow(u, k); }
        match x {
            Sym::Add(ts) if ts.iter().any(|t| self.extract_ln(t).is_some()) => {
                let (mut mul, mut rem) = (Vec::new(), Vec::new());
                for t in ts { if let Some((u, k)) = self.extract_ln(&t) { mul.push(self.mk_pow(u, k)?); } else { rem.push(t); } }
                if !rem.is_empty() { let r = self.mk_add(rem)?; mul.push(Sym::Call("exp".into(), vec![r])); }
                self.mk_mul(mul)
            }
            other => Some(Sym::Call("exp".into(), vec![other])),
        }
    }
    fn mk_pow(&mut self, base: Sym, exp: Sym) -> Option<Sym> {
        self.tick()?;
        if exp.is_one() { return Some(base); }
        if exp.is_zero() { return Some(if self.is_defined(&base) && self.is_nonzero(&base) { Sym::ONE } else { Sym::Pow(Box::new(base), Box::new(Sym::ZERO)) }); }
        if base.is_one() { return Some(if self.is_defined(&exp) { Sym::ONE } else { Sym::Pow(Box::new(Sym::ONE), Box::new(exp)) }); }
        if base.is_zero() { return Some(if self.is_defined(&exp) && self.is_pos(&exp) { Sym::ZERO } else { Sym::Pow(Box::new(Sym::ZERO), Box::new(exp)) }); }
        if let Some(p) = base.as_rat().zip(exp.as_rat()).and_then(|(r, e)| fold_rat_pow(r, e)) { return Some(Sym::Rat(p)); }
        match base {
            Sym::Call(ref f, ref a) if f == "exp" && a.len() == 1 => { let arg = self.mk_mul(vec![exp, a[0].clone()])?; self.mk_exp(arg) }
            Sym::Call(ref f, ref a) if f == "abs" && a.len() == 1 && exp.is_even_int() && self.is_defined(&a[0]) => self.mk_pow(a[0].clone(), exp),
            Sym::Pow(ib, ie) => {
                if ie.as_int() == Some(2) && exp.as_rat() == Rat::new(1, 2) && self.is_defined(&ib) { return if self.is_nonneg(&ib) { Some(*ib) } else { self.mk_call("abs", vec![*ib]) }; }
                let (rr, sr) = (ie.as_rat(), exp.as_rat());
                let int_ok = matches!((rr, sr), (Some(r), Some(s)) if r.den() == 1 && s.den() == 1 && ((r.num() > 0 && s.num() > 0) || r.num().signum() * s.num().signum() < 0 || self.is_nonzero(&ib)));
                if self.is_pos(&ib) || (self.is_nonneg(&ib) && rr.is_some_and(Rat::is_positive) && sr.is_some_and(Rat::is_positive)) || int_ok { let ne = self.mk_mul(vec![*ie, exp])?; self.mk_pow(*ib, ne) } else { Some(Sym::Pow(Box::new(Sym::Pow(ib, ie)), Box::new(exp))) }
            }
            Sym::Mul(fs) if exp.as_int().is_some() || fs.iter().all(|f| self.is_pos(f)) || (exp.as_rat().is_some_and(Rat::is_positive) && fs.iter().all(|f| self.is_nonneg(f))) => { let mut out = Vec::with_capacity(fs.len()); for f in fs { out.push(self.mk_pow(f, exp.clone())?); } self.mk_mul(out) }
            Sym::Add(ref ts) if self.expand && exp.as_int().is_some_and(|k| (2..=3).contains(&k) && ts.len().checked_pow(k as u32).is_some_and(|n| n <= MAX_TERMS)) => { let k = exp.as_int()?; let mut acc = base.clone(); for _ in 1..k { acc = self.mk_mul(vec![acc, base.clone()])?; } Some(acc) }
            other => Some(Sym::Pow(Box::new(other), Box::new(exp))),
        }
    }
    fn mk_mul(&mut self, factors: Vec<Sym>) -> Option<Sym> {
        self.tick()?;
        let mut flat = Vec::with_capacity(factors.len());
        for f in factors { if let Sym::Mul(v) = f { flat.extend(v); } else { flat.push(f); } }
        if flat.iter().any(Sym::is_zero) && flat.iter().all(|f| self.is_defined(f)) { return Some(Sym::ZERO); }
        let dist = if self.expand && flat.iter().any(|f| matches!(f, Sym::Add(_))) { flat.iter().try_fold(1usize, |a, f| match f { Sym::Add(ts) => a.checked_mul(ts.len()).filter(|&m| m <= MAX_TERMS), _ => Some(a) }) } else { None };
        if let Some(n) = dist {
            let mut rows: Vec<Vec<Sym>> = vec![Vec::new()];
            for f in flat { let ch = match f { Sym::Add(ts) => ts, o => vec![o] }; rows = rows.iter().flat_map(|r| ch.iter().map(|c| { let mut nr = r.clone(); nr.push(c.clone()); nr })).collect(); }
            let mut sum = Vec::with_capacity(n); for r in rows { sum.push(self.mk_mul(r)?); } return self.mk_add(sum);
        }
        let (mut coeff, mut exp_args, mut pows) = (Rat::ONE, Vec::new(), BTreeMap::<Sym, Vec<Sym>>::new());
        for f in flat { match f { Sym::Rat(r) => coeff = coeff.checked_mul(r)?, Sym::Call(ref n, ref a) if n == "exp" && a.len() == 1 => exp_args.push(a[0].clone()), Sym::Pow(b, e) => pows.entry(*b).or_default().push(*e), o => pows.entry(o).or_default().push(Sym::ONE) } }
        let mut out = Vec::new();
        for (base, exps) in pows {
            let had_np = exps.iter().any(|e| e.as_rat().is_none_or(|r| !r.is_positive()));
            if !(exps.len() == 1 || exps.iter().all(|e| e.as_int().is_some()) || self.is_pos(&base) || (self.is_nonneg(&base) && !had_np)) { for e in exps { push_factor(&mut coeff, &mut out, self.mk_pow(base.clone(), e)?)?; } continue; }
            let se = if exps.len() == 1 { exps.into_iter().next()? } else { self.mk_add(exps)? };
            if had_np && se.as_rat().is_none_or(|r| r.num() >= 0) && !self.is_nonzero(&base) && !se.is_zero() { push_factor(&mut coeff, &mut out, Sym::Pow(Box::new(base.clone()), Box::new(Sym::ZERO)))?; }
            push_factor(&mut coeff, &mut out, self.mk_pow(base, se)?)?;
        }
        if !exp_args.is_empty() { let arg = self.mk_add(exp_args)?; push_factor(&mut coeff, &mut out, self.mk_exp(arg)?)?; }
        if coeff.is_zero() && out.iter().all(|f| self.is_defined(f)) { return Some(Sym::ZERO); }
        out.sort();
        if coeff != Rat::ONE || out.is_empty() { out.insert(0, Sym::Rat(coeff)); }
        Some(if out.len() == 1 { out.remove(0) } else { Sym::Mul(out) })
    }
    fn mk_add(&mut self, terms: Vec<Sym>) -> Option<Sym> {
        self.tick()?;
        let (mut map, mut undef_zeros) = (BTreeMap::<Sym, Rat>::new(), Vec::new());
        for t in terms { match t { Sym::Add(v) => for s in v { insert_term(self, &mut map, &mut undef_zeros, s)?; }, o => insert_term(self, &mut map, &mut undef_zeros, o)? } }
        while apply_pythag(self, &mut map, &mut undef_zeros)? {}
        let mut out = Vec::with_capacity(map.len() + undef_zeros.len());
        for (base, c) in map {
            if base.is_one() { out.push(Sym::Rat(c)); } else if c == Rat::ONE { out.push(base); }
            else if let Sym::Mul(mut fs) = base { if fs.first() != Some(&Sym::ZERO) { fs.insert(0, Sym::Rat(c)); } out.push(Sym::Mul(fs)); }
            else { out.push(Sym::Mul(vec![Sym::Rat(c), base])); }
        }
        for u in undef_zeros { out.push(Sym::Mul(vec![Sym::ZERO, u])); }
        Some(match out.len() { 0 => Sym::ZERO, 1 => out.remove(0), _ => Sym::Add(out) })
    }
}

fn push_factor(coeff: &mut Rat, out: &mut Vec<Sym>, f: Sym) -> Option<()> { match f { Sym::Rat(r) => *coeff = coeff.checked_mul(r)?, Sym::Mul(fs) => for x in fs { push_factor(coeff, out, x)?; }, o => out.push(o) } Some(()) }
fn add_entry(ctx: &Ctx<'_>, map: &mut BTreeMap<Sym, Rat>, undef_zeros: &mut Vec<Sym>, base: Sym, c: Rat) -> Option<()> {
    let n = match map.get(&base).copied() { Some(o) => o.checked_add(c)?, None => c };
    if n.is_zero() { map.remove(&base); if !ctx.is_defined(&base) { undef_zeros.push(base); } } else { map.insert(base, n); }
    Some(())
}
fn insert_term(ctx: &Ctx<'_>, map: &mut BTreeMap<Sym, Rat>, undef_zeros: &mut Vec<Sym>, term: Sym) -> Option<()> {
    if term.is_zero() { return Some(()); }
    let (c, base) = match term { Sym::Rat(r) => (r, Sym::ONE), Sym::Mul(mut fs) => match fs.first() { Some(&Sym::Rat(r)) if !r.is_zero() => { fs.remove(0); (r, if fs.len() == 1 { fs.remove(0) } else { Sym::Mul(fs) }) } _ => (Rat::ONE, Sym::Mul(fs)) }, o => (Rat::ONE, o) };
    add_entry(ctx, map, undef_zeros, base, c)
}
fn apply_pythag(ctx: &mut Ctx<'_>, map: &mut BTreeMap<Sym, Rat>, undef_zeros: &mut Vec<Sym>) -> Option<bool> {
    ctx.tick()?;
    let hit = map.iter().find_map(|(base, &c)| {
        let fs = match base { Sym::Mul(v) => v.as_slice(), _ => std::slice::from_ref(base) };
        fs.iter().enumerate().find_map(|(i, f)| {
            let Sym::Pow(b, e) = f else { return None };
            let (Some(2), Sym::Call(n, a)) = (e.as_int(), b.as_ref()) else { return None };
            if n != "sin" || a.len() != 1 || !ctx.is_defined(&a[0]) { return None; }
            let mut rest: Vec<Sym> = fs.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, x)| x.clone()).collect();
            let mut cfs = rest.clone(); cfs.push(Sym::Pow(Box::new(Sym::Call("cos".into(), a.clone())), e.clone())); cfs.sort();
            let ck = if cfs.len() == 1 { cfs.remove(0) } else { Sym::Mul(cfs) };
            (map.get(&ck) == Some(&c)).then(|| (base.clone(), ck, match rest.len() { 0 => Sym::ONE, 1 => rest.remove(0), _ => Sym::Mul(rest) }, c))
        })
    });
    let Some((sk, ck, rest, c)) = hit else { return Some(false) };
    map.remove(&sk); map.remove(&ck); add_entry(ctx, map, undef_zeros, rest, c)?; Some(true)
}
fn clear_denoms(ctx: &mut Ctx<'_>, mut diff: Sym) -> Option<Sym> {
    let Sym::Add(ref ts) = diff else { return Some(diff) };
    let mut denoms = BTreeMap::<Sym, i128>::new();
    for t in ts { for f in match t { Sym::Mul(v) => v.as_slice(), _ => std::slice::from_ref(t) } {
        let Sym::Pow(b, e) = f else { continue };
        if let Some(k) = e.as_int().filter(|k| (-4..0).contains(k) && ctx.is_nonzero(b)) { let s = denoms.entry((**b).clone()).or_insert(0); *s = (*s).max(-k); }
    } }
    if denoms.is_empty() || denoms.len() > 4 { return Some(diff); }
    ctx.expand = false;
    for (base, k) in denoms {
        let mul = ctx.mk_pow(base, Sym::Rat(Rat::from_int(k)))?;
        let mut next = Vec::new(); for t in match diff { Sym::Add(v) => v, o => vec![o] } { next.push(ctx.mk_mul(vec![t, mul.clone()])?); }
        diff = ctx.mk_add(next)?; if diff.is_zero() { ctx.expand = true; return Some(diff); }
    }
    ctx.expand = true; expand_sym(ctx, diff)
}
fn expand_sym(ctx: &mut Ctx<'_>, s: Sym) -> Option<Sym> { match s { Sym::Add(ts) => { let mut v = Vec::new(); for t in ts { v.push(expand_sym(ctx, t)?); } ctx.mk_add(v) } Sym::Mul(fs) => { let mut v = Vec::new(); for f in fs { v.push(expand_sym(ctx, f)?); } ctx.mk_mul(v) } Sym::Pow(b, e) => { let (b, e) = (expand_sym(ctx, *b)?, expand_sym(ctx, *e)?); ctx.mk_pow(b, e) } o => Some(o) } }
fn has_neg_lead(s: &Sym) -> bool { match s { Sym::Rat(r) => r.num() < 0, Sym::Float(b) => f64::from_bits(*b) < 0.0, Sym::Mul(fs) => matches!(fs.first(), Some(Sym::Rat(r)) if r.num() < 0), Sym::Add(ts) => ts.first().is_some_and(has_neg_lead), _ => false } }
pub(crate) fn lower_lit(source: &str, expr: &Expr, value: f64, raw_int: Option<i64>, unit: Option<&UnitExpr>) -> Option<Sym> {
    let mk_f = |v: f64| v.is_finite().then(|| Sym::Float(if v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() }));
    let rat = raw_int.map(|n| Rat::from_int(i128::from(n))).or_else(|| { let end = unit.map_or(expr.span.end.offset, |u| u.span.start.offset.min(expr.span.end.offset)); source.get(expr.span.start.offset..end).and_then(Rat::from_decimal_str).filter(|r| (r.to_f64() - value).abs() <= 1e-12 * value.abs().max(1.0)).or_else(|| (value.is_finite() && value.fract() == 0.0 && value.abs() < 1e15).then_some(Rat::from_int(value as i128))) });
    if let Some(u) = unit { if let Some(RatScale::Exact(si)) = rat.map(|r| apply_unit_rat(r, u)) { return Some(Sym::Rat(si)); } return resolve_unit_scale(source, u).ok().and_then(|s| mk_f(s.to_si(value))); }
    rat.map(Sym::Rat).or_else(|| mk_f(value))
}
fn fold_rat_pow(r: Rat, e: Rat) -> Option<Rat> {
    if e.den() == 1 && e.num().abs() <= 20 && (!r.is_zero() || e.num() > 0) { return r.checked_pow(e.num() as i64); }
    if e.den() == 2 && r.is_positive() && e.num().abs() <= 10 { let isqrt = |n: i128| { let s = (n as f64).sqrt() as i128; (s.saturating_sub(1)..=s.saturating_add(1)).find(|&c| c >= 0 && c.checked_mul(c) == Some(n)) }; return Rat::new(isqrt(r.num())?, isqrt(r.den())?)?.checked_pow(e.num() as i64); }
    None
}
