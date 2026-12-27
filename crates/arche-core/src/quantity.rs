//! SI quantities and unit resolution: named units with SI prefixes, combined by overflow-checked exponents.
//! Inputs: `&str` symbols, `&str` source, `&UnitExpr`; outputs: `Option<Quantity>`, `Result<Quantity, Vec<Diagnostic>>`.

use crate::ast::UnitExpr;
use crate::cursor::{Parsed, Parser};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::lexer::TokenKind;
use crate::rational::Rat;
use crate::units::Dimension;
use serde::{Deserialize, Serialize};
use std::fmt;

/// A value in SI base units with its dimension. For a unit, `value` is its scale to SI.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quantity {
    pub value: f64,
    pub dimension: Dimension,
}

/// `(symbol, scale to SI, [L, M, T, I, Θ, N, J], accepts SI prefixes)`
type UnitEntry = (&'static str, f64, [i8; 7], bool);

const UNITS: &[UnitEntry] = &[
    ("m", 1.0, [1, 0, 0, 0, 0, 0, 0], true),
    ("kg", 1.0, [0, 1, 0, 0, 0, 0, 0], false),
    ("g", 1e-3, [0, 1, 0, 0, 0, 0, 0], true),
    ("s", 1.0, [0, 0, 1, 0, 0, 0, 0], true),
    ("A", 1.0, [0, 0, 0, 1, 0, 0, 0], true),
    ("K", 1.0, [0, 0, 0, 0, 1, 0, 0], true),
    ("mol", 1.0, [0, 0, 0, 0, 0, 1, 0], true),
    ("cd", 1.0, [0, 0, 0, 0, 0, 0, 1], true),
    ("rad", 1.0, [0, 0, 0, 0, 0, 0, 0], true),
    ("sr", 1.0, [0, 0, 0, 0, 0, 0, 0], true),
    ("Hz", 1.0, [0, 0, -1, 0, 0, 0, 0], true),
    ("Bq", 1.0, [0, 0, -1, 0, 0, 0, 0], true),
    ("N", 1.0, [1, 1, -2, 0, 0, 0, 0], true),
    ("Pa", 1.0, [-1, 1, -2, 0, 0, 0, 0], true),
    ("bar", 1e5, [-1, 1, -2, 0, 0, 0, 0], true),
    ("J", 1.0, [2, 1, -2, 0, 0, 0, 0], true),
    ("eV", 1.602_176_634e-19, [2, 1, -2, 0, 0, 0, 0], true),
    ("W", 1.0, [2, 1, -3, 0, 0, 0, 0], true),
    ("C", 1.0, [0, 0, 1, 1, 0, 0, 0], true),
    ("V", 1.0, [2, 1, -3, -1, 0, 0, 0], true),
    ("Ohm", 1.0, [2, 1, -3, -2, 0, 0, 0], true),
    ("\u{03A9}", 1.0, [2, 1, -3, -2, 0, 0, 0], true),
    ("\u{2126}", 1.0, [2, 1, -3, -2, 0, 0, 0], true),
    ("S", 1.0, [-2, -1, 3, 2, 0, 0, 0], true),
    ("F", 1.0, [-2, -1, 4, 2, 0, 0, 0], true),
    ("H", 1.0, [2, 1, -2, -2, 0, 0, 0], true),
    ("Wb", 1.0, [2, 1, -2, -1, 0, 0, 0], true),
    ("T", 1.0, [0, 1, -2, -1, 0, 0, 0], true),
    ("lm", 1.0, [0, 0, 0, 0, 0, 0, 1], true),
    ("lx", 1.0, [-2, 0, 0, 0, 0, 0, 1], true),
    ("Gy", 1.0, [2, 0, -2, 0, 0, 0, 0], true),
    ("Sv", 1.0, [2, 0, -2, 0, 0, 0, 0], true),
    ("kat", 1.0, [0, 0, -1, 0, 0, 1, 0], true),
    ("L", 1e-3, [3, 0, 0, 0, 0, 0, 0], true),
    ("min", 60.0, [0, 0, 1, 0, 0, 0, 0], false),
    ("h", 3600.0, [0, 0, 1, 0, 0, 0, 0], false),
];

const PREFIXES: &[(&str, f64)] = &[
    ("Q", 1e30),
    ("R", 1e27),
    ("Y", 1e24),
    ("Z", 1e21),
    ("E", 1e18),
    ("P", 1e15),
    ("T", 1e12),
    ("G", 1e9),
    ("M", 1e6),
    ("k", 1e3),
    ("h", 1e2),
    ("da", 1e1),
    ("d", 1e-1),
    ("c", 1e-2),
    ("m", 1e-3),
    ("\u{00B5}", 1e-6),
    ("\u{03BC}", 1e-6),
    ("u", 1e-6),
    ("n", 1e-9),
    ("p", 1e-12),
    ("f", 1e-15),
    ("a", 1e-18),
    ("z", 1e-21),
    ("y", 1e-24),
    ("r", 1e-27),
    ("q", 1e-30),
];

/// Resolves a unit symbol; an exact unit takes precedence over a prefix plus a prefixable unit.
pub fn resolve_symbol(symbol: &str) -> Option<Quantity> {
    let find = |name: &str| UNITS.iter().find(|unit| unit.0 == name);
    let scaled = |unit: &UnitEntry, scale: f64| Quantity {
        value: unit.1 * scale,
        dimension: Dimension::new(unit.2),
    };
    if let Some(unit) = find(symbol) {
        return Some(scaled(unit, 1.0));
    }
    PREFIXES.iter().find_map(|(prefix, scale)| {
        find(symbol.strip_prefix(prefix)?)
            .filter(|unit| unit.3)
            .map(|unit| scaled(unit, *scale))
    })
}

/// Resolves a unit expression to its SI scale and dimension, or reports every unknown symbol in it.
pub fn resolve_unit(source: &str, unit: &UnitExpr) -> Result<Quantity, Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    let mut total = Some(Quantity {
        value: 1.0,
        dimension: Dimension::DIMENSIONLESS,
    });
    for factor in &unit.factors {
        let Some(base) = resolve_symbol(&factor.symbol.name) else {
            let error = ArcheError::UnresolvedName {
                name: factor.symbol.name.clone(),
                expected: "unit".to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, factor.symbol.span));
            continue;
        };
        total = total.and_then(|acc| {
            let power = base.dimension.checked_pow(factor.exponent)?;
            Some(Quantity {
                value: acc.value * base.value.powi(i32::from(factor.exponent)),
                dimension: acc.dimension.checked_mul(power)?,
            })
        });
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    // `is_normal` also rejects scales that underflow to zero or lose precision as subnormals.
    total.filter(|q| q.value.is_normal()).ok_or_else(|| {
        let error = ArcheError::InvalidExpression {
            expression: unit.span.slice(source).to_owned(),
            reason: "unit exponents or scale are out of range".to_owned(),
        };
        vec![Diagnostic::new(error, unit.span)]
    })
}

/// Resolves a unit expression's SI scale as an exact `Rat`, or `None` on overflow or unknown unit.
pub(crate) fn resolve_unit_rat(unit: &UnitExpr) -> Option<Rat> {
    let mut total = Rat::ONE;
    for factor in &unit.factors {
        let base = resolve_symbol_rat(&factor.symbol.name)?;
        let pow = base.checked_pow(i64::from(factor.exponent))?;
        total = total.checked_mul(pow)?;
    }
    Some(total)
}

fn resolve_symbol_rat(symbol: &str) -> Option<Rat> {
    let exact_base = |name: &str| -> Option<(Rat, bool)> {
        let unit = UNITS.iter().find(|u| u.0 == name)?;
        let scale = match name {
            "g" | "L" => Rat::new(1, 1000)?,
            "bar" => Rat::from_int(100_000),
            "min" => Rat::from_int(60),
            "h" => Rat::from_int(3600),
            "eV" => Rat::from_decimal_str("1.602176634e-19")?,
            _ => Rat::ONE,
        };
        Some((scale, unit.3))
    };
    if let Some((scale, _)) = exact_base(symbol) {
        return Some(scale);
    }
    const PREFIX_POW: &[(&str, i64)] = &[
        ("Q", 30), ("R", 27), ("Y", 24), ("Z", 21), ("E", 18), ("P", 15), ("T", 12), ("G", 9),
        ("M", 6), ("k", 3), ("h", 2), ("da", 1), ("d", -1), ("c", -2), ("m", -3),
        ("\u{00B5}", -6), ("\u{03BC}", -6), ("u", -6), ("n", -9), ("p", -12), ("f", -15),
        ("a", -18), ("z", -21), ("y", -24), ("r", -27), ("q", -30),
    ];
    PREFIX_POW.iter().find_map(|&(prefix, exp)| {
        let (scale, prefixable) = exact_base(symbol.strip_prefix(prefix)?)?;
        prefixable.then(|| scale.checked_mul(Rat::from_int(10).checked_pow(exp)?))?
    })
}

/// Resolves a unit given on its own, such as `m^2/s`, to its SI scale and dimension.
pub fn parse_unit(text: &str) -> Result<Quantity, Vec<Diagnostic>> {
    let mut parser = Parser::new(text, 0);
    let unit = parser.unit();
    if unit.is_ok() && !parser.at(TokenKind::Eof) {
        let _: Parsed<()> = parser.unexpected("the end of the unit");
    }
    match unit {
        Ok(unit) if parser.diagnostics.is_empty() => resolve_unit(text, &unit),
        _ => Err(parser.diagnostics),
    }
}

impl fmt::Display for Quantity {
    /// Writes the value to 12 significant digits with SI base units, e.g. `1e-9 m^2/s`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rounded = format!("{:.11e}", self.value).parse().unwrap_or(self.value);
        if rounded == 0.0 || (1e-3..1e6).contains(&rounded.abs()) {
            write!(f, "{rounded}")?;
        } else {
            write!(f, "{rounded:e}")?;
        }
        if self.dimension.is_dimensionless() {
            return Ok(());
        }
        let powers = ["m", "kg", "s", "A", "K", "mol", "cd"]
            .into_iter()
            .zip(self.dimension.exponents());
        let mut separator = " ";
        for (symbol, exponent) in powers.clone().filter(|(_, exponent)| *exponent > 0) {
            write!(f, "{separator}{symbol}")?;
            if exponent != 1 {
                write!(f, "^{exponent}")?;
            }
            separator = "*";
        }
        if separator == " " {
            f.write_str(" 1")?;
        }
        for (symbol, exponent) in powers.filter(|(_, exponent)| *exponent < 0) {
            write!(f, "/{symbol}")?;
            if exponent != -1 {
                write!(f, "^{}", exponent.unsigned_abs())?;
            }
        }
        Ok(())
    }
}
