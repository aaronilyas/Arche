//! SI quantities and unit resolution: named units with SI prefixes, rational exponents, and affine temperatures.
//! Inputs: `&str` symbols, `&str` source, `&UnitExpr`; outputs: `Option<Quantity>`, `UnitScale`, `Result<Quantity, Vec<Diagnostic>>`.

use crate::ast::UnitExpr;
use crate::cursor::{Parsed, Parser};
use crate::diagnostic::Diagnostic;
use crate::dim_exp::DimExp;
use crate::error::ArcheError;
use crate::lexer::TokenKind;
use crate::rational::Rat;
use crate::unit_table::{
    affine_to_si_rat, affine_unit, lookup_unit, resolve_symbol_rat_scale, strip_si_prefix,
    RatScale,
};
use crate::units::Dimension;
use serde::{Deserialize, Serialize};
use std::fmt;

/// A value in SI base units with its dimension. For a linear unit, `value` is its scale to SI.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quantity {
    pub value: f64,
    pub dimension: Dimension,
}

/// Linear or affine unit conversion to SI base units: `si = (raw - zero_shift) * scale / scale_den + si_offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitScale {
    pub scale: f64,
    pub scale_den: f64,
    pub zero_shift: f64,
    pub si_offset: f64,
    pub dimension: Dimension,
}

impl UnitScale {
    pub const DIMENSIONLESS: Self = Self {
        scale: 1.0,
        scale_den: 1.0,
        zero_shift: 0.0,
        si_offset: 0.0,
        dimension: Dimension::DIMENSIONLESS,
    };

    /// Converts a raw value in this unit to SI base units.
    pub fn to_si(self, value: f64) -> f64 {
        if self.is_affine() {
            (value - self.zero_shift) * self.scale / self.scale_den + self.si_offset
        } else {
            value * self.scale
        }
    }

    /// Returns `true` for affine temperature units (`degC`, `degF`).
    pub fn is_affine(self) -> bool {
        self.zero_shift != 0.0 || self.si_offset != 0.0
    }

    pub fn quantity(self) -> Quantity {
        Quantity {
            value: self.scale / self.scale_den,
            dimension: self.dimension,
        }
    }
}

/// Whether `unit` is a single affine temperature unit (`degC` or `degF`).
pub(crate) fn is_affine_unit_expr(unit: &UnitExpr) -> bool {
    matches!(
        unit.factors.as_slice(),
        [f] if f.exponent == 1 && f.den == 1 && affine_unit(&f.symbol.name).is_some()
    )
}

/// Resolves a linear unit symbol; exact unit names take precedence over prefix + unit.
/// Returns `None` for affine temperature units (`degC`, `degF`), which have non-zero SI offsets.
pub fn resolve_symbol(symbol: &str) -> Option<Quantity> {
    if let Some((scale, dims, _)) = lookup_unit(symbol) {
        return Some(Quantity {
            value: scale,
            dimension: Dimension::new(dims),
        });
    }
    let (rest, prefix_scale, _) = strip_si_prefix(symbol)?;
    let (scale, dims, prefixable) = lookup_unit(rest)?;
    prefixable.then(|| Quantity {
        value: scale * prefix_scale,
        dimension: Dimension::new(dims),
    })
}

/// Resolves a unit expression to its linear/affine SI conversion and dimension.
pub fn resolve_unit_scale(source: &str, unit: &UnitExpr) -> Result<UnitScale, Vec<Diagnostic>> {
    if let [factor] = unit.factors.as_slice() {
        if let Some(aff) = affine_unit(&factor.symbol.name) {
            if factor.exponent == 1 && factor.den == 1 {
                return Ok(UnitScale {
                    scale: aff.scale_num,
                    scale_den: aff.scale_den,
                    zero_shift: aff.zero_shift,
                    si_offset: aff.si_offset,
                    dimension: aff.dimension,
                });
            }
            let error = ArcheError::InvalidExpression {
                expression: unit.span.slice(source).to_owned(),
                reason: format!(
                    "affine temperature unit `{}` cannot carry an exponent; use `K` for temperature differences",
                    aff.symbol
                ),
            };
            return Err(vec![Diagnostic::new(error, unit.span)]);
        }
        if factor.exponent == 1 && factor.den == 1 {
            if let Some(base) = resolve_symbol(&factor.symbol.name) {
                return Ok(UnitScale {
                    scale: base.value,
                    scale_den: 1.0,
                    zero_shift: 0.0,
                    si_offset: 0.0,
                    dimension: base.dimension,
                });
            }
        }
    }

    let mut diagnostics = Vec::new();
    let mut total = Some(Quantity {
        value: 1.0,
        dimension: Dimension::DIMENSIONLESS,
    });
    for factor in &unit.factors {
        if let Some(aff) = affine_unit(&factor.symbol.name) {
            let error = ArcheError::InvalidExpression {
                expression: unit.span.slice(source).to_owned(),
                reason: format!(
                    "affine temperature unit `{}` cannot be combined with other units; use `K` for temperature differences",
                    aff.symbol
                ),
            };
            diagnostics.push(Diagnostic::new(error, factor.symbol.span));
            continue;
        }
        let Some(base) = resolve_symbol(&factor.symbol.name) else {
            let error = ArcheError::UnresolvedName {
                name: factor.symbol.name.clone(),
                expected: "unit".to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, factor.symbol.span));
            continue;
        };
        total = total.and_then(|acc| {
            let (power, factor_scale) = if factor.exponent == 1 && factor.den == 1 {
                (base.dimension, base.value)
            } else if factor.den == 1 {
                let exp = DimExp::from_int(factor.exponent);
                (base.dimension.checked_pow_rat(exp)?, base.value.powi(i32::from(factor.exponent)))
            } else {
                let exp = DimExp::new(i32::from(factor.exponent), i32::from(factor.den))?;
                (base.dimension.checked_pow_rat(exp)?, base.value.powf(exp.to_f64()))
            };
            Some(Quantity {
                value: acc.value * factor_scale,
                dimension: acc.dimension.checked_mul(power)?,
            })
        });
    }
    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    total
        .filter(|q| q.value.is_normal())
        .map(|q| UnitScale {
            scale: q.value,
            scale_den: 1.0,
            zero_shift: 0.0,
            si_offset: 0.0,
            dimension: q.dimension,
        })
        .ok_or_else(|| {
            let error = ArcheError::InvalidExpression {
                expression: unit.span.slice(source).to_owned(),
                reason: "unit exponents or scale are out of range".to_owned(),
            };
            vec![Diagnostic::new(error, unit.span)]
        })
}

/// Resolves a linear unit expression to its SI scale and dimension; rejects affine units (`degC`, `degF`).
pub fn resolve_unit(source: &str, unit: &UnitExpr) -> Result<Quantity, Vec<Diagnostic>> {
    let scale = resolve_unit_scale(source, unit)?;
    if scale.is_affine() {
        let error = ArcheError::InvalidExpression {
            expression: unit.span.slice(source).to_owned(),
            reason: "affine temperature unit cannot be used as a type or linear scale; \
                     use `K` for types and `degC`/`degF` on literals or inputs"
                .to_owned(),
        };
        return Err(vec![Diagnostic::new(error, unit.span)]);
    }
    Ok(scale.quantity())
}

/// Converts a rational literal value with optional unit into exact SI `Rat`, supporting affine temperatures.
pub(crate) fn apply_unit_rat(value: Rat, unit: &UnitExpr) -> RatScale {
    if let [f] = unit.factors.as_slice() {
        if f.exponent == 1 && f.den == 1 && affine_unit(&f.symbol.name).is_some() {
            return affine_to_si_rat(&f.symbol.name, value)
                .map_or(RatScale::Overflow, RatScale::Exact);
        }
    }
    match resolve_unit_rat(unit) {
        RatScale::Exact(scale) => value
            .checked_mul(scale)
            .map_or(RatScale::Overflow, RatScale::Exact),
        other => other,
    }
}

/// Resolves a linear unit expression's SI scale as an exact `Rat`, distinguishing irrational units from overflow.
pub(crate) fn resolve_unit_rat(unit: &UnitExpr) -> RatScale {
    let mut total = Rat::ONE;
    for factor in &unit.factors {
        if factor.den != 1 {
            return RatScale::Irrational;
        }
        let base = match resolve_symbol_rat_scale(&factor.symbol.name) {
            RatScale::Exact(r) => r,
            other => return other,
        };
        let Some(next) = base
            .checked_pow(i64::from(factor.exponent))
            .and_then(|pow| total.checked_mul(pow))
        else {
            return RatScale::Overflow;
        };
        total = next;
    }
    RatScale::Exact(total)
}

fn parse_unit_expr(text: &str) -> Result<UnitExpr, Vec<Diagnostic>> {
    let mut parser = Parser::new(text, 0);
    let unit = parser.unit();
    if unit.is_ok() && !parser.at(TokenKind::Eof) {
        let _: Parsed<()> = parser.unexpected("the end of the unit");
    }
    match unit {
        Ok(unit) if parser.diagnostics.is_empty() => Ok(unit),
        _ => Err(parser.diagnostics),
    }
}

/// Resolves a unit string (linear or affine), such as `m^2/s` or `degC`, to its SI conversion.
pub fn parse_unit_scale(text: &str) -> Result<UnitScale, Vec<Diagnostic>> {
    resolve_unit_scale(text, &parse_unit_expr(text)?)
}

/// Resolves a linear unit given on its own, such as `m^2/s`, to its SI scale and dimension; rejects affine units.
pub fn parse_unit(text: &str) -> Result<Quantity, Vec<Diagnostic>> {
    resolve_unit(text, &parse_unit_expr(text)?)
}

impl fmt::Display for Quantity {
    /// Writes the value to 12 significant digits with SI base units, e.g. `1e-9 m^2/s` or `8 m^(3/2)`.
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
            .zip(self.dimension.rational_exponents());
        let mut separator = " ";
        for (symbol, exp) in powers.clone().filter(|(_, e)| e.is_positive()) {
            write!(f, "{separator}{symbol}")?;
            if !exp.is_one() {
                write!(f, "^{exp}")?;
            }
            separator = "*";
        }
        if separator == " " {
            f.write_str(" 1")?;
        }
        for (symbol, exp) in powers.filter(|(_, e)| e.is_negative()) {
            write!(f, "/{symbol}")?;
            if !exp.is_neg_one() {
                f.write_str("^")?;
                exp.fmt_abs(f)?;
            }
        }
        Ok(())
    }
}
