//! Compile-time and runtime SI dimensional algebra over the seven base dimensions `[L, M, T, I, Θ, N, J]`.
//! Inputs: `[i8; 7]`, `i8` exponents, and `Dimension`; outputs: `Dimension`, `Option<Dimension>`, `Result<Dimension, ArcheError>`, `[i8; 7]`, `u16`, `bool`.

use crate::error::ArcheError;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::ops::{Add, Div, Mul, Sub};

const BASE_SYMBOLS: [&str; 7] = ["L", "M", "T", "I", "Θ", "N", "J"];

/// Physical dimension represented as SI base exponents in order `[L, M, T, I, Θ, N, J]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct Dimension([i8; 7]);

impl Dimension {
    // Base SI dimensions
    pub const DIMENSIONLESS: Self = Self([0, 0, 0, 0, 0, 0, 0]);
    pub const LENGTH: Self = Self([1, 0, 0, 0, 0, 0, 0]);
    pub const METER: Self = Self::LENGTH;
    pub const MASS: Self = Self([0, 1, 0, 0, 0, 0, 0]);
    pub const KILOGRAM: Self = Self::MASS;
    pub const TIME: Self = Self([0, 0, 1, 0, 0, 0, 0]);
    pub const SECOND: Self = Self::TIME;
    pub const CURRENT: Self = Self([0, 0, 0, 1, 0, 0, 0]);
    pub const AMPERE: Self = Self::CURRENT;
    pub const TEMPERATURE: Self = Self([0, 0, 0, 0, 1, 0, 0]);
    pub const KELVIN: Self = Self::TEMPERATURE;
    pub const AMOUNT: Self = Self([0, 0, 0, 0, 0, 1, 0]);
    pub const MOLE: Self = Self::AMOUNT;
    pub const LUMINOUS_INTENSITY: Self = Self([0, 0, 0, 0, 0, 0, 1]);
    pub const CANDELA: Self = Self::LUMINOUS_INTENSITY;

    // Derived SI dimensions
    pub const AREA: Self = Self::LENGTH.pow_const(2);
    pub const VOLUME: Self = Self::LENGTH.pow_const(3);
    pub const VELOCITY: Self = Self::LENGTH.div_const(Self::TIME);
    pub const ACCELERATION: Self = Self::VELOCITY.div_const(Self::TIME);
    pub const FORCE: Self = Self::MASS.mul_const(Self::ACCELERATION);
    pub const ENERGY: Self = Self::FORCE.mul_const(Self::LENGTH);
    pub const POWER: Self = Self::ENERGY.div_const(Self::TIME);
    pub const PRESSURE: Self = Self::FORCE.div_const(Self::AREA);
    pub const FREQUENCY: Self = Self::DIMENSIONLESS.div_const(Self::TIME);

    /// Creates a dimension from SI base exponents `[L, M, T, I, Θ, N, J]`.
    pub const fn new(exponents: [i8; 7]) -> Self {
        Self(exponents)
    }

    /// Returns the underlying SI base exponents `[L, M, T, I, Θ, N, J]`.
    pub const fn exponents(self) -> [i8; 7] {
        self.0
    }

    /// Returns `true` if all SI base exponents are zero.
    pub const fn is_dimensionless(self) -> bool {
        self.0[0] == 0
            && self.0[1] == 0
            && self.0[2] == 0
            && self.0[3] == 0
            && self.0[4] == 0
            && self.0[5] == 0
            && self.0[6] == 0
    }

    /// Multiplies two dimensions (adds exponents), returning `None` on overflow.
    pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
        let mut out = [0i8; 7];
        let mut i = 0;
        while i < 7 {
            let Some(v) = self.0[i].checked_add(rhs.0[i]) else {
                return None;
            };
            out[i] = v;
            i += 1;
        }
        Some(Self(out))
    }

    /// Divides two dimensions (subtracts exponents), returning `None` on overflow.
    pub const fn checked_div(self, rhs: Self) -> Option<Self> {
        let mut out = [0i8; 7];
        let mut i = 0;
        while i < 7 {
            let Some(v) = self.0[i].checked_sub(rhs.0[i]) else {
                return None;
            };
            out[i] = v;
            i += 1;
        }
        Some(Self(out))
    }

    /// Raises a dimension to an integer power (multiplies exponents), returning `None` on overflow.
    pub const fn checked_pow(self, exp: i8) -> Option<Self> {
        let mut out = [0i8; 7];
        let mut i = 0;
        while i < 7 {
            let Some(v) = self.0[i].checked_mul(exp) else {
                return None;
            };
            out[i] = v;
            i += 1;
        }
        Some(Self(out))
    }

    /// Compile-time multiplication of two dimensions; panics on exponent overflow.
    pub const fn mul_const(self, rhs: Self) -> Self {
        match self.checked_mul(rhs) {
            Some(dim) => dim,
            None => panic!("dimension exponent overflow in multiplication"),
        }
    }

    /// Compile-time division of two dimensions; panics on exponent overflow.
    pub const fn div_const(self, rhs: Self) -> Self {
        match self.checked_div(rhs) {
            Some(dim) => dim,
            None => panic!("dimension exponent overflow in division"),
        }
    }

    /// Compile-time exponentiation of a dimension; panics on exponent overflow.
    pub const fn pow_const(self, exp: i8) -> Self {
        match self.checked_pow(exp) {
            Some(dim) => dim,
            None => panic!("dimension exponent overflow in exponentiation"),
        }
    }

    /// Raises a dimension to an integer power; panics on exponent overflow.
    pub const fn pow(self, exp: i8) -> Self {
        self.pow_const(exp)
    }

    /// Returns the L1 (Manhattan) distance across the seven SI base exponents `[L, M, T, I, Θ, N, J]`.
    pub const fn l1_distance(self, other: Self) -> u16 {
        let mut sum = 0u16;
        let mut i = 0;
        while i < 7 {
            let diff = (self.0[i] as i16) - (other.0[i] as i16);
            sum += diff.unsigned_abs();
            i += 1;
        }
        sum
    }

    /// Verifies that two dimensions match for addition.
    pub fn add_checked(self, rhs: Self) -> Result<Self, ArcheError> {
        if self == rhs {
            Ok(self)
        } else {
            Err(ArcheError::UnitMismatch {
                operation: "+".to_owned(),
                expected: self,
                found: rhs,
                distance: self.l1_distance(rhs),
            })
        }
    }

    /// Verifies that two dimensions match for subtraction.
    pub fn sub_checked(self, rhs: Self) -> Result<Self, ArcheError> {
        if self == rhs {
            Ok(self)
        } else {
            Err(ArcheError::UnitMismatch {
                operation: "-".to_owned(),
                expected: self,
                found: rhs,
                distance: self.l1_distance(rhs),
            })
        }
    }
}

// Module-level base SI dimension constants
pub const DIMENSIONLESS: Dimension = Dimension::DIMENSIONLESS;
pub const LENGTH: Dimension = Dimension::LENGTH;
pub const METER: Dimension = Dimension::METER;
pub const MASS: Dimension = Dimension::MASS;
pub const KILOGRAM: Dimension = Dimension::KILOGRAM;
pub const TIME: Dimension = Dimension::TIME;
pub const SECOND: Dimension = Dimension::SECOND;
pub const CURRENT: Dimension = Dimension::CURRENT;
pub const AMPERE: Dimension = Dimension::AMPERE;
pub const TEMPERATURE: Dimension = Dimension::TEMPERATURE;
pub const KELVIN: Dimension = Dimension::KELVIN;
pub const AMOUNT: Dimension = Dimension::AMOUNT;
pub const MOLE: Dimension = Dimension::MOLE;
pub const LUMINOUS_INTENSITY: Dimension = Dimension::LUMINOUS_INTENSITY;
pub const CANDELA: Dimension = Dimension::CANDELA;

// Module-level derived SI dimension constants
pub const AREA: Dimension = Dimension::AREA;
pub const VOLUME: Dimension = Dimension::VOLUME;
pub const VELOCITY: Dimension = Dimension::VELOCITY;
pub const ACCELERATION: Dimension = Dimension::ACCELERATION;
pub const FORCE: Dimension = Dimension::FORCE;
pub const ENERGY: Dimension = Dimension::ENERGY;
pub const POWER: Dimension = Dimension::POWER;
pub const PRESSURE: Dimension = Dimension::PRESSURE;
pub const FREQUENCY: Dimension = Dimension::FREQUENCY;

impl Mul for Dimension {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        self.mul_const(rhs)
    }
}

impl Div for Dimension {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        self.div_const(rhs)
    }
}

impl Add for Dimension {
    type Output = Result<Self, ArcheError>;

    fn add(self, rhs: Self) -> Self::Output {
        self.add_checked(rhs)
    }
}

impl Sub for Dimension {
    type Output = Result<Self, ArcheError>;

    fn sub(self, rhs: Self) -> Self::Output {
        self.sub_checked(rhs)
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_dimensionless() {
            return f.write_str("1");
        }

        let mut first = true;
        for (symbol, exp) in BASE_SYMBOLS.into_iter().zip(self.0) {
            if exp == 0 {
                continue;
            }
            if !first {
                f.write_str(" ")?;
            }
            first = false;
            if exp == 1 {
                f.write_str(symbol)?;
            } else {
                write!(f, "{symbol}^{exp}")?;
            }
        }
        Ok(())
    }
}
