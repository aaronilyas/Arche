//! Compact reduced rational SI dimension exponents `(i8, u8)` with exact checked arithmetic and JSON compatibility.
//! Inputs: `i8`/`i32` numerators and denominators; outputs: `DimExp`, `Option<DimExp>`, `u16` L1 diff, JSON ints or `[n, d]`.

use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cmp::Ordering;
use std::fmt;

/// A reduced rational exponent `num / den` with invariants `den >= 1`, `gcd(|num|, den) == 1`, `0 == 0/1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DimExp {
    num: i8,
    den: u8,
}

impl DimExp {
    pub const ZERO: Self = Self { num: 0, den: 1 };
    pub const ONE: Self = Self { num: 1, den: 1 };
    pub const HALF: Self = Self { num: 1, den: 2 };

    /// Creates an integer exponent `n / 1`.
    #[inline(always)]
    pub const fn from_int(n: i8) -> Self {
        Self { num: n, den: 1 }
    }

    /// Creates a reduced rational exponent `num / den`; returns `None` on zero denominator or range overflow.
    pub const fn new(num: i32, den: i32) -> Option<Self> {
        if den == 0 {
            return None;
        }
        if num == 0 {
            return Some(Self::ZERO);
        }
        let (n, d) = if den < 0 {
            let Some(nn) = num.checked_neg() else {
                return None;
            };
            let Some(nd) = den.checked_neg() else {
                return None;
            };
            (nn, nd)
        } else {
            (num, den)
        };
        let g = gcd_u32(n.unsigned_abs(), d.unsigned_abs()) as i32;
        let rn = n / g;
        let rd = d / g;
        if rn < i8::MIN as i32 || rn > i8::MAX as i32 || rd < 1 || rd > u8::MAX as i32 {
            return None;
        }
        Some(Self {
            num: rn as i8,
            den: rd as u8,
        })
    }

    #[inline(always)]
    pub const fn num(self) -> i8 {
        self.num
    }

    #[inline(always)]
    pub const fn den(self) -> u8 {
        self.den
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.num == 0
    }

    #[inline(always)]
    pub const fn is_positive(self) -> bool {
        self.num > 0
    }

    #[inline(always)]
    pub const fn is_negative(self) -> bool {
        self.num < 0
    }

    #[inline(always)]
    pub const fn is_one(self) -> bool {
        self.num == 1 && self.den == 1
    }

    #[inline(always)]
    pub const fn is_neg_one(self) -> bool {
        self.num == -1 && self.den == 1
    }

    #[inline(always)]
    pub const fn is_int(self) -> bool {
        self.den == 1
    }

    #[inline(always)]
    pub const fn as_int(self) -> Option<i8> {
        if self.den == 1 {
            Some(self.num)
        } else {
            None
        }
    }

    pub const fn to_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }

    pub const fn checked_neg(self) -> Option<Self> {
        match self.num.checked_neg() {
            Some(n) => Some(Self {
                num: n,
                den: self.den,
            }),
            None => None,
        }
    }

    #[inline(always)]
    pub const fn checked_add(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return Some(self);
        }
        if self.num == 0 {
            return Some(rhs);
        }
        if self.den == 1 && rhs.den == 1 {
            return match self.num.checked_add(rhs.num) {
                Some(num) => Some(Self { num, den: 1 }),
                None => None,
            };
        }
        let n = (self.num as i32) * (rhs.den as i32) + (rhs.num as i32) * (self.den as i32);
        let d = (self.den as i32) * (rhs.den as i32);
        Self::new(n, d)
    }

    #[inline(always)]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        if rhs.num == 0 {
            return Some(self);
        }
        if self.den == 1 && rhs.den == 1 {
            return match self.num.checked_sub(rhs.num) {
                Some(num) => Some(Self { num, den: 1 }),
                None => None,
            };
        }
        let n = (self.num as i32) * (rhs.den as i32) - (rhs.num as i32) * (self.den as i32);
        let d = (self.den as i32) * (rhs.den as i32);
        Self::new(n, d)
    }

    #[inline(always)]
    pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
        if self.num == 0 || rhs.num == 0 {
            return Some(Self::ZERO);
        }
        if self.den == 1 && rhs.den == 1 {
            return match self.num.checked_mul(rhs.num) {
                Some(num) => Some(Self { num, den: 1 }),
                None => None,
            };
        }
        let n = (self.num as i32) * (rhs.num as i32);
        let d = (self.den as i32) * (rhs.den as i32);
        Self::new(n, d)
    }

    /// Exact ceiling of `|self - other|` as `u16`: exact on integers, symmetric, `>= 1` when unequal.
    pub const fn abs_diff_ceil(self, other: Self) -> u16 {
        let diff = (self.num as i32) * (other.den as i32) - (other.num as i32) * (self.den as i32);
        let num = diff.unsigned_abs();
        let den = (self.den as u32) * (other.den as u32);
        if num == 0 {
            0
        } else {
            num.div_ceil(den) as u16
        }
    }

    /// Formats the absolute value of this exponent for unit/dimension display, e.g. `2` or `(3/2)`.
    pub fn fmt_abs(self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let abs_num = self.num.unsigned_abs();
        if self.den == 1 {
            write!(f, "{abs_num}")
        } else {
            write!(f, "({abs_num}/{})", self.den)
        }
    }
}

impl Default for DimExp {
    fn default() -> Self {
        Self::ZERO
    }
}

impl Ord for DimExp {
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = i32::from(self.num) * i32::from(other.den);
        let rhs = i32::from(other.num) * i32::from(self.den);
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for DimExp {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for DimExp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.den == 1 {
            write!(f, "{}", self.num)
        } else {
            write!(f, "({}/{})", self.num, self.den)
        }
    }
}

impl Serialize for DimExp {
    /// Serializes integer exponents as JSON integers for wire compatibility, and fractions as `[num, den]`.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.den == 1 {
            serializer.serialize_i8(self.num)
        } else {
            (self.num, self.den).serialize(serializer)
        }
    }
}

impl<'de> Deserialize<'de> for DimExp {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct DimExpVisitor;
        impl<'de> Visitor<'de> for DimExpVisitor {
            type Value = DimExp;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an integer exponent or `[num, den]` rational exponent")
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                let n = i8::try_from(v).map_err(|_| E::custom("exponent out of i8 range"))?;
                Ok(DimExp::from_int(n))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                let n = i8::try_from(v).map_err(|_| E::custom("exponent out of i8 range"))?;
                Ok(DimExp::from_int(n))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let num: i32 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let den: i32 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(3, &self));
                }
                DimExp::new(num, den).ok_or_else(|| de::Error::custom("invalid rational exponent"))
            }

            fn visit_str<E: de::Error>(self, s: &str) -> Result<Self::Value, E> {
                let text = s.trim();
                if let Some((a, b)) = text.split_once('/') {
                    let num: i32 = a.trim().parse().map_err(E::custom)?;
                    let den: i32 = b.trim().parse().map_err(E::custom)?;
                    DimExp::new(num, den)
                        .ok_or_else(|| E::custom("invalid rational exponent"))
                } else {
                    let n: i8 = text.parse().map_err(E::custom)?;
                    Ok(DimExp::from_int(n))
                }
            }
        }
        deserializer.deserialize_any(DimExpVisitor)
    }
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
