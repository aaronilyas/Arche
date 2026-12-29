//! Exact checked rational arithmetic (`Rat`) and exact integer nullspace basis via Gauss-Jordan RREF over `i128`.
//! Inputs: `i128` pairs, decimal `&str`, `&[Vec<Rat>]` matrix; outputs: `Option<Rat>`, `Option<Vec<Vec<i64>>>`.

use std::cmp::Ordering;
use std::fmt;

/// Exact reduced rational `num / den` with invariants `den > 0`, `gcd(|num|, den) == 1`, `0 == 0/1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rat {
    num: i128,
    den: i128,
}

impl Rat {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };

    /// Constructs a reduced rational; returns `None` on zero denominator or `i128` overflow.
    pub fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        if num == 0 {
            return Some(Self::ZERO);
        }
        let (num, den) = if den < 0 { (num.checked_neg()?, den.checked_neg()?) } else { (num, den) };
        let g = i128::try_from(gcd_u128(num.unsigned_abs(), den.unsigned_abs())).ok()?;
        Some(Self { num: num / g, den: den / g })
    }

    pub const fn from_int(n: i128) -> Self { Self { num: n, den: 1 } }
    pub const fn num(self) -> i128 { self.num }
    pub const fn den(self) -> i128 { self.den }
    pub const fn is_zero(self) -> bool { self.num == 0 }
    pub const fn is_positive(self) -> bool { self.num > 0 }
    pub fn abs(self) -> Option<Self> { Some(Self { num: self.num.checked_abs()?, den: self.den }) }
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Option<Self> { Some(Self { num: self.num.checked_neg()?, den: self.den }) }

    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        let g = i128::try_from(gcd_u128(self.den.unsigned_abs(), rhs.den.unsigned_abs())).ok()?;
        let num = self.num.checked_mul(rhs.den / g)?.checked_add(rhs.num.checked_mul(self.den / g)?)?;
        let den = (self.den / g).checked_mul(rhs.den)?;
        Self::new(num, den)
    }

    pub fn checked_sub(self, rhs: Self) -> Option<Self> {
        self.checked_add(rhs.neg()?)
    }

    pub fn checked_mul(self, rhs: Self) -> Option<Self> {
        if self.is_zero() || rhs.is_zero() {
            return Some(Self::ZERO);
        }
        let g1 = i128::try_from(gcd_u128(self.num.unsigned_abs(), rhs.den.unsigned_abs())).ok()?;
        let g2 = i128::try_from(gcd_u128(rhs.num.unsigned_abs(), self.den.unsigned_abs())).ok()?;
        Self::new((self.num / g1).checked_mul(rhs.num / g2)?, (self.den / g2).checked_mul(rhs.den / g1)?)
    }

    pub fn checked_div(self, rhs: Self) -> Option<Self> {
        if rhs.is_zero() { return None; }
        self.checked_mul(Self::new(rhs.den, rhs.num)?)
    }

    pub fn checked_pow(self, exp: i64) -> Option<Self> {
        if exp == 0 {
            return Some(Self::ONE);
        }
        let (mut base, mut power) = if exp < 0 {
            if self.is_zero() { return None; }
            (Self::new(self.den, self.num)?, exp.unsigned_abs())
        } else {
            (self, exp as u64)
        };
        let mut acc = Self::ONE;
        while power > 0 {
            if power & 1 == 1 {
                acc = acc.checked_mul(base)?;
            }
            power >>= 1;
            if power > 0 {
                base = base.checked_mul(base)?;
            }
        }
        Some(acc)
    }

    /// Parses integers, decimals, and scientific notation (`0.3`, `1.5e-3`, `2e6`, `1_000.25`) exactly.
    pub fn from_decimal_str(text: &str) -> Option<Self> {
        let s = text.trim();
        let (neg, rest) = match *s.as_bytes().first()? {
            b'-' => (true, &s[1..]),
            b'+' => (false, &s[1..]),
            _ => (false, s),
        };
        let (mantissa, exp_part) = match rest.find(['e', 'E']) {
            Some(idx) => (&rest[..idx], Some(&rest[idx + 1..])),
            None => (rest, None),
        };
        let mut exp: i64 = match exp_part {
            Some(e) => e.replace('_', "").parse::<i64>().ok()?,
            None => 0,
        };
        let (mut num, mut seen_dot, mut seen_digit, mut frac_digits) = (0i128, false, false, 0i64);
        for b in mantissa.bytes() {
            match b {
                b'0'..=b'9' => {
                    seen_digit = true;
                    num = num.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
                    if seen_dot {
                        frac_digits = frac_digits.checked_add(1)?;
                    }
                }
                b'.' if !seen_dot => seen_dot = true,
                b'_' => {}
                _ => return None,
            }
        }
        if !seen_digit {
            return None;
        }
        if neg {
            num = num.checked_neg()?;
        }
        exp = exp.checked_sub(frac_digits)?;
        let base = Self::from_int(num);
        if exp == 0 || base.is_zero() {
            return Some(base);
        }
        base.checked_mul(Self::from_int(10).checked_pow(exp)?)
    }

    pub fn to_f64(self) -> f64 { (self.num as f64) / (self.den as f64) }
    pub fn floor_i64(self) -> Option<i64> { i64::try_from(self.num.div_euclid(self.den)).ok() }

    pub fn ceil_i64(self) -> Option<i64> {
        let (q, r) = (self.num.div_euclid(self.den), self.num.rem_euclid(self.den));
        i64::try_from(if r == 0 { q } else { q.checked_add(1)? }).ok()
    }

    pub fn round_i64(self) -> Option<i64> {
        let (q, rem) = (self.num / self.den, (self.num % self.den).unsigned_abs());
        let up = rem.checked_mul(2).is_some_and(|two_r| two_r >= self.den as u128);
        let adj = if !up { q } else if self.num >= 0 { q.checked_add(1)? } else { q.checked_sub(1)? };
        i64::try_from(adj).ok()
    }
}

impl Ord for Rat {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.num < 0, other.num < 0) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (neg, _) => {
                let lhs = mul_u128_wide(self.num.unsigned_abs(), other.den as u128);
                let rhs = mul_u128_wide(other.num.unsigned_abs(), self.den as u128);
                if neg { rhs.cmp(&lhs) } else { lhs.cmp(&rhs) }
            }
        }
    }
}

impl PartialOrd for Rat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}

const fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let (a_lo, a_hi, b_lo, b_hi) = (a & 0xFFFF_FFFF_FFFF_FFFF, a >> 64, b & 0xFFFF_FFFF_FFFF_FFFF, b >> 64);
    let (ll, hl, lh, hh) = (a_lo * b_lo, a_hi * b_lo, a_lo * b_hi, a_hi * b_hi);
    let mid = (ll >> 64) + (hl & 0xFFFF_FFFF_FFFF_FFFF) + (lh & 0xFFFF_FFFF_FFFF_FFFF);
    (hh + (hl >> 64) + (lh >> 64) + (mid >> 64), (ll & 0xFFFF_FFFF_FFFF_FFFF) | (mid << 64))
}

impl fmt::Display for Rat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 { write!(f, "{}", self.num) } else { write!(f, "{}/{}", self.num, self.den) }
    }
}

/// Computes an exact canonical integer basis for `ker(rows)` via Gauss-Jordan RREF over `Rat`.
/// Returns `None` on any dimension mismatch, overflow, or failed exact `A * v == 0` self-check.
pub fn nullspace_int_basis(rows: &[Vec<Rat>], ncols: usize) -> Option<Vec<Vec<i64>>> {
    if ncols == 0 {
        return Some(Vec::new());
    }
    if rows.iter().any(|r| r.len() != ncols) {
        return None;
    }
    let mut mat = rows.to_vec();
    let mut pivot_cols = Vec::new();
    let mut is_pivot = vec![false; ncols];
    let mut pivot_row = 0usize;

    for (col, slot) in is_pivot.iter_mut().enumerate() {
        let Some(found) = (pivot_row..mat.len()).find(|&r| !mat[r][col].is_zero()) else {
            continue;
        };
        mat.swap(pivot_row, found);
        let pivot = mat[pivot_row][col];
        for cell in &mut mat[pivot_row][col..ncols] {
            *cell = cell.checked_div(pivot)?;
        }
        let pivot_vals = mat[pivot_row][col..ncols].to_vec();
        for (r, row) in mat.iter_mut().enumerate() {
            if r == pivot_row || row[col].is_zero() {
                continue;
            }
            let factor = row[col];
            for (cell, &pv) in row[col..ncols].iter_mut().zip(&pivot_vals) {
                *cell = cell.checked_sub(factor.checked_mul(pv)?)?;
            }
        }
        pivot_cols.push(col);
        *slot = true;
        pivot_row += 1;
        if pivot_row == mat.len() {
            break;
        }
    }

    let mut basis = Vec::new();
    for (free_col, &piv) in is_pivot.iter().enumerate() {
        if piv {
            continue;
        }
        let mut vec_rat = vec![Rat::ZERO; ncols];
        vec_rat[free_col] = Rat::ONE;
        for (r, &pcol) in pivot_cols.iter().enumerate() {
            vec_rat[pcol] = mat[r][free_col].neg()?;
        }
        let vec_i64 = normalize_int_vector(&vec_rat)?;
        verify_nullspace_vector(rows, &vec_i64)?;
        basis.push(vec_i64);
    }
    Some(basis)
}

fn normalize_int_vector(vec_rat: &[Rat]) -> Option<Vec<i64>> {
    let mut lcm: u128 = 1;
    for r in vec_rat {
        let d = r.den.unsigned_abs();
        lcm = (lcm / gcd_u128(lcm, d)).checked_mul(d)?;
    }
    let lcm_i = i128::try_from(lcm).ok()?;
    let mut ints = Vec::with_capacity(vec_rat.len());
    let mut g: u128 = 0;
    for r in vec_rat {
        let v = (lcm_i / r.den).checked_mul(r.num)?;
        g = gcd_u128(g, v.unsigned_abs());
        ints.push(v);
    }
    let g_i = if g > 1 { i128::try_from(g).ok()? } else { 1 };
    for v in &mut ints {
        *v /= g_i;
    }
    if ints.iter().find(|&&v| v != 0).is_some_and(|&v| v < 0) {
        for v in &mut ints {
            *v = v.checked_neg()?;
        }
    }
    ints.into_iter().map(|v| i64::try_from(v).ok()).collect()
}

fn verify_nullspace_vector(rows: &[Vec<Rat>], vec_i64: &[i64]) -> Option<()> {
    for row in rows {
        let mut dot = Rat::ZERO;
        for (a, &b) in row.iter().zip(vec_i64) {
            dot = dot.checked_add(a.checked_mul(Rat::from_int(i128::from(b)))?)?;
        }
        if !dot.is_zero() {
            return None;
        }
    }
    Some(())
}

const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
