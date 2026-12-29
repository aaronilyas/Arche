//! SI unit lookup tables, prefixes, exact rational scales, and affine temperature definitions (`degC`, `degF`).
//! Inputs: unit symbol `&str` and exact `Rat`; outputs: `UnitSpec`, `AffineUnit`, and `Option<Rat>` SI scale.

use crate::rational::Rat;
use crate::units::Dimension;

/// `(scale to SI, [L, M, T, I, Θ, N, J], accepts SI prefixes)`
pub(crate) type UnitSpec = (f64, [i8; 7], bool);

/// Affine unit conversion `si = (value - zero_shift) * scale_num / scale_den + si_offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AffineUnit {
    pub symbol: &'static str,
    pub zero_shift: f64,
    pub scale_num: f64,
    pub scale_den: f64,
    pub si_offset: f64,
    pub dimension: Dimension,
}

const AFFINE_DEGC: AffineUnit = AffineUnit {
    symbol: "degC",
    zero_shift: 0.0,
    scale_num: 1.0,
    scale_den: 1.0,
    si_offset: 273.15,
    dimension: Dimension::TEMPERATURE,
};

const AFFINE_DEGF: AffineUnit = AffineUnit {
    symbol: "degF",
    zero_shift: 32.0,
    scale_num: 5.0,
    scale_den: 9.0,
    si_offset: 273.15,
    dimension: Dimension::TEMPERATURE,
};

/// O(1) lookup of an affine temperature unit (`degC`, `degF`).
pub(crate) fn affine_unit(symbol: &str) -> Option<AffineUnit> {
    match symbol {
        "degC" => Some(AFFINE_DEGC),
        "degF" => Some(AFFINE_DEGF),
        _ => None,
    }
}

/// O(1) lookup of a linear unit symbol `(scale, exponents, prefixable)`.
pub(crate) fn lookup_unit(name: &str) -> Option<UnitSpec> {
    Some(match name {
        "m" => (1.0, [1, 0, 0, 0, 0, 0, 0], true),
        "kg" => (1.0, [0, 1, 0, 0, 0, 0, 0], false),
        "g" => (1e-3, [0, 1, 0, 0, 0, 0, 0], true),
        "s" => (1.0, [0, 0, 1, 0, 0, 0, 0], true),
        "A" => (1.0, [0, 0, 0, 1, 0, 0, 0], true),
        "K" => (1.0, [0, 0, 0, 0, 1, 0, 0], true),
        "mol" => (1.0, [0, 0, 0, 0, 0, 1, 0], true),
        "cd" => (1.0, [0, 0, 0, 0, 0, 0, 1], true),
        "rad" => (1.0, [0, 0, 0, 0, 0, 0, 0], true),
        "deg" => (std::f64::consts::PI / 180.0, [0, 0, 0, 0, 0, 0, 0], false),
        "sr" => (1.0, [0, 0, 0, 0, 0, 0, 0], true),
        "Hz" => (1.0, [0, 0, -1, 0, 0, 0, 0], true),
        "Bq" => (1.0, [0, 0, -1, 0, 0, 0, 0], true),
        "rpm" => (1.0 / 60.0, [0, 0, -1, 0, 0, 0, 0], false),
        "N" => (1.0, [1, 1, -2, 0, 0, 0, 0], true),
        "Pa" => (1.0, [-1, 1, -2, 0, 0, 0, 0], true),
        "bar" => (1e5, [-1, 1, -2, 0, 0, 0, 0], true),
        "atm" => (101_325.0, [-1, 1, -2, 0, 0, 0, 0], false),
        "mmHg" => (133.322_387_415, [-1, 1, -2, 0, 0, 0, 0], false),
        "J" => (1.0, [2, 1, -2, 0, 0, 0, 0], true),
        "cal" => (4.184, [2, 1, -2, 0, 0, 0, 0], true),
        "eV" => (1.602_176_634e-19, [2, 1, -2, 0, 0, 0, 0], true),
        "W" => (1.0, [2, 1, -3, 0, 0, 0, 0], true),
        "C" => (1.0, [0, 0, 1, 1, 0, 0, 0], true),
        "V" => (1.0, [2, 1, -3, -1, 0, 0, 0], true),
        "Ohm" | "\u{03A9}" | "\u{2126}" => (1.0, [2, 1, -3, -2, 0, 0, 0], true),
        "S" => (1.0, [-2, -1, 3, 2, 0, 0, 0], true),
        "F" => (1.0, [-2, -1, 4, 2, 0, 0, 0], true),
        "H" => (1.0, [2, 1, -2, -2, 0, 0, 0], true),
        "Wb" => (1.0, [2, 1, -2, -1, 0, 0, 0], true),
        "T" => (1.0, [0, 1, -2, -1, 0, 0, 0], true),
        "lm" => (1.0, [0, 0, 0, 0, 0, 0, 1], true),
        "lx" => (1.0, [-2, 0, 0, 0, 0, 0, 1], true),
        "Gy" | "Sv" => (1.0, [2, 0, -2, 0, 0, 0, 0], true),
        "kat" => (1.0, [0, 0, -1, 0, 0, 1, 0], true),
        "L" => (1e-3, [3, 0, 0, 0, 0, 0, 0], true),
        "M" => (1_000.0, [-3, 0, 0, 0, 0, 1, 0], true),
        "min" => (60.0, [0, 0, 1, 0, 0, 0, 0], false),
        "h" => (3600.0, [0, 0, 1, 0, 0, 0, 0], false),
        "day" => (86_400.0, [0, 0, 1, 0, 0, 0, 0], false),
        "yr" => (31_557_600.0, [0, 0, 1, 0, 0, 0, 0], true),
        "bit" => (1.0, [0, 0, 0, 0, 0, 0, 0], true),
        "byte" => (8.0, [0, 0, 0, 0, 0, 0, 0], true),
        _ => return None,
    })
}

/// Strips a leading SI prefix in O(1), returning `(rest, scale, power_of_10)`.
pub(crate) fn strip_si_prefix(symbol: &str) -> Option<(&str, f64, i64)> {
    if let Some(rest) = symbol.strip_prefix("da") {
        if !rest.is_empty() {
            return Some((rest, 1e1, 1));
        }
    }
    let ch = symbol.chars().next()?;
    let rest = &symbol[ch.len_utf8()..];
    if rest.is_empty() {
        return None;
    }
    let (scale, exp) = match ch {
        'Q' => (1e30, 30),
        'R' => (1e27, 27),
        'Y' => (1e24, 24),
        'Z' => (1e21, 21),
        'E' => (1e18, 18),
        'P' => (1e15, 15),
        'T' => (1e12, 12),
        'G' => (1e9, 9),
        'M' => (1e6, 6),
        'k' => (1e3, 3),
        'h' => (1e2, 2),
        'd' => (1e-1, -1),
        'c' => (1e-2, -2),
        'm' => (1e-3, -3),
        '\u{00B5}' | '\u{03BC}' | 'u' => (1e-6, -6),
        'n' => (1e-9, -9),
        'p' => (1e-12, -12),
        'f' => (1e-15, -15),
        'a' => (1e-18, -18),
        'z' => (1e-21, -21),
        'y' => (1e-24, -24),
        'r' => (1e-27, -27),
        'q' => (1e-30, -30),
        _ => return None,
    };
    Some((rest, scale, exp))
}

/// Converts a rational value in an affine temperature unit to exact Kelvin `Rat`.
pub(crate) fn affine_to_si_rat(symbol: &str, value: Rat) -> Option<Rat> {
    let offset = Rat::new(27_315, 100)?;
    match symbol {
        "degC" => value.checked_add(offset),
        "degF" => value
            .checked_sub(Rat::from_int(32))?
            .checked_mul(Rat::new(5, 9)?)?
            .checked_add(offset),
        _ => None,
    }
}

/// Exact rational scale resolution for a unit symbol or compound unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RatScale {
    Exact(Rat),
    Irrational,
    Overflow,
}

/// Resolves a linear unit symbol's SI scale as an exact `Rat`, distinguishing irrational units (`deg`) from overflow.
pub(crate) fn resolve_symbol_rat_scale(symbol: &str) -> RatScale {
    if symbol == "deg" {
        return RatScale::Irrational;
    }
    if let Some((scale, _)) = exact_base_rat(symbol) {
        return RatScale::Exact(scale);
    }
    let Some((rest, _, exp)) = strip_si_prefix(symbol) else {
        return RatScale::Irrational;
    };
    if rest == "deg" {
        return RatScale::Irrational;
    }
    let Some((scale, prefixable)) = exact_base_rat(rest) else {
        return RatScale::Irrational;
    };
    if !prefixable {
        return RatScale::Irrational;
    }
    match Rat::from_int(10).checked_pow(exp).and_then(|p| scale.checked_mul(p)) {
        Some(r) => RatScale::Exact(r),
        None => RatScale::Overflow,
    }
}

fn exact_base_rat(name: &str) -> Option<(Rat, bool)> {
    let (_, _, prefixable) = lookup_unit(name)?;
    let scale = match name {
        "deg" => return None,
        "g" | "L" => Rat::new(1, 1000)?,
        "bar" => Rat::from_int(100_000),
        "atm" => Rat::from_int(101_325),
        "mmHg" => Rat::from_decimal_str("133.322387415")?,
        "cal" => Rat::new(4184, 1000)?,
        "M" => Rat::from_int(1000),
        "min" => Rat::from_int(60),
        "h" => Rat::from_int(3600),
        "day" => Rat::from_int(86_400),
        "yr" => Rat::from_int(31_557_600),
        "rpm" => Rat::new(1, 60)?,
        "byte" => Rat::from_int(8),
        "eV" => Rat::from_decimal_str("1.602176634e-19")?,
        _ => Rat::ONE,
    };
    Some((scale, prefixable))
}
