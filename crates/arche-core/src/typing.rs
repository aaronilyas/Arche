//! Partial inference types (`Typing`): unification, literal settling, and dimension/type conflict diagnostics.
//! Inputs: `Typing` and `ValueType` values; outputs: unified `Option<Typing>`, `Option<ValueType>`, `ArcheError`.

use crate::error::ArcheError;
use crate::types::{Shape, ValueType};
use crate::units::Dimension;
use std::fmt;

/// What is known about the type of an expression during static inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Typing {
    /// Undeclared or erroneous, with the error already reported; compatible with everything.
    Unknown,
    /// Bare integer literal `0`: unifies with `Int`, `Rat`, `Complex(any)`, `Scalar(any)`, `IntLit`.
    ZeroLit,
    /// Non-zero bare integer literal (`1`, `42`): unifies with `Int`, `Rat`, `Complex(1)`, `Scalar(1)`.
    IntLit,
    Bool,
    Int,
    Rat,
    Complex(Option<Dimension>),
    /// The dimension is `None` if any will do, as for a bare `0.0`.
    Tensor(Shape, Option<Dimension>),
    Tuple(Vec<Typing>),
    /// `None` element type for an empty list literal `[]` prior to unification.
    List(Option<Box<Typing>>),
    Struct(String),
    Enum(String),
    Fn(Box<(Vec<Typing>, Typing)>),
    System(String),
    Network(String),
    Molecule(String),
    Species(Box<(String, String)>),
}

impl Typing {
    pub const fn scalar(dimension: Option<Dimension>) -> Self {
        Self::Tensor(Shape::Scalar, dimension)
    }

    /// The type both agree on, completed by what is known about either; `None` if they conflict.
    pub fn unify(&self, other: &Self) -> Option<Self> {
        use Typing::*;
        match (self, other) {
            (Unknown, known) | (known, Unknown) => Some(known.clone()),
            (ZeroLit, ZeroLit) => Some(ZeroLit),
            (ZeroLit, IntLit) | (IntLit, ZeroLit) => Some(IntLit),
            (ZeroLit, Int) | (Int, ZeroLit) | (IntLit, Int) | (Int, IntLit) => Some(Int),
            (ZeroLit, Rat) | (Rat, ZeroLit) | (IntLit, Rat) | (Rat, IntLit) => Some(Rat),
            (ZeroLit, Complex(d)) | (Complex(d), ZeroLit) => Some(Complex(*d)),
            (IntLit, Complex(Some(d))) | (Complex(Some(d)), IntLit) if d.is_dimensionless() => {
                Some(Complex(Some(*d)))
            }
            (IntLit, Complex(None)) | (Complex(None), IntLit) => {
                Some(Complex(Some(Dimension::DIMENSIONLESS)))
            }
            (ZeroLit, Tensor(Shape::Scalar, d)) | (Tensor(Shape::Scalar, d), ZeroLit) => {
                Some(Tensor(Shape::Scalar, *d))
            }
            (IntLit, Tensor(Shape::Scalar, None)) | (Tensor(Shape::Scalar, None), IntLit) => {
                Some(Tensor(Shape::Scalar, Some(Dimension::DIMENSIONLESS)))
            }
            (IntLit, Tensor(Shape::Scalar, Some(d))) | (Tensor(Shape::Scalar, Some(d)), IntLit)
                if d.is_dimensionless() =>
            {
                Some(Tensor(Shape::Scalar, Some(*d)))
            }
            (Complex(None), Complex(d)) | (Complex(d), Complex(None)) => Some(Complex(*d)),
            (Tensor(a, None), Tensor(b, d)) | (Tensor(a, d), Tensor(b, None)) if a == b => {
                Some(Tensor(*a, *d))
            }
            (Tuple(a), Tuple(b)) if a.len() == b.len() => {
                let items: Option<Vec<_>> = a.iter().zip(b).map(|(x, y)| x.unify(y)).collect();
                items.map(Tuple)
            }
            (List(None), List(elem)) | (List(elem), List(None)) => Some(List(elem.clone())),
            (List(Some(a)), List(Some(b))) => a.unify(b).map(|t| List(Some(Box::new(t)))),
            (Fn(a), Fn(b)) if a.0.len() == b.0.len() => {
                let params: Option<Vec<_>> = a.0.iter().zip(&b.0).map(|(x, y)| x.unify(y)).collect();
                let ret = a.1.unify(&b.1)?;
                params.map(|ps| Fn(Box::new((ps, ret))))
            }
            _ => (self == other).then(|| self.clone()),
        }
    }

    /// Whether this type still contains an unresolved literal/wildcard/empty-list leaf.
    pub fn is_polymorphic(&self) -> bool {
        match self {
            Self::ZeroLit
            | Self::IntLit
            | Self::List(None)
            | Self::Tensor(_, None)
            | Self::Complex(None) => true,
            Self::Tuple(items) => items.iter().any(Self::is_polymorphic),
            Self::List(Some(elem)) => elem.is_polymorphic(),
            Self::Fn(sig) => sig.0.iter().any(Self::is_polymorphic) || sig.1.is_polymorphic(),
            _ => false,
        }
    }

    /// Returns a concrete `ValueType` only when no polymorphic leaves remain.
    pub fn settled_concrete(&self) -> Option<ValueType> {
        (!self.is_polymorphic()).then(|| self.settled()).flatten()
    }

    /// Resolves a partially inferred type to a concrete `ValueType` for variable storage.
    pub fn settled(&self) -> Option<ValueType> {
        match self {
            Self::Unknown => None,
            Self::ZeroLit | Self::IntLit => Some(ValueType::Scalar(Dimension::DIMENSIONLESS)),
            Self::Bool => Some(ValueType::Bool),
            Self::Int => Some(ValueType::Int),
            Self::Rat => Some(ValueType::Rat),
            Self::Complex(d) => Some(ValueType::Complex(d.unwrap_or_default())),
            Self::Tensor(shape, d) => Some(ValueType::new(*shape, d.unwrap_or_default())),
            Self::Tuple(items) => {
                let settled: Option<Vec<_>> = items.iter().map(Self::settled).collect();
                settled.map(ValueType::Tuple)
            }
            Self::List(elem) => {
                let elem = elem.as_deref()?.settled()?;
                Some(ValueType::List(Box::new(elem)))
            }
            Self::Struct(name) => Some(ValueType::Struct(name.clone())),
            Self::Enum(name) => Some(ValueType::Enum(name.clone())),
            Self::Fn(sig) => {
                let ps: Option<Vec<_>> = sig.0.iter().map(Self::settled).collect();
                let r = sig.1.settled()?;
                ps.map(|ps| ValueType::Fn(Box::new((ps, r))))
            }
            Self::System(name) => Some(ValueType::System(name.clone())),
            Self::Network(name) => Some(ValueType::Network(name.clone())),
            Self::Molecule(name) => Some(ValueType::Molecule(name.clone())),
            Self::Species(ns) => Some(ValueType::Species(ns.clone())),
        }
    }

    /// Error for a value of type `found` where `self` is expected: `UnitMismatch` if only dimensions differ.
    pub fn conflict(&self, operation: &str, found: &Self) -> ArcheError {
        let dim_pair = match (self, found) {
            (Self::Tensor(a, Some(e)), Self::Tensor(b, Some(f))) if a == b => Some((*e, *f)),
            (Self::Complex(Some(e)), Self::Complex(Some(f))) => Some((*e, *f)),
            (Self::IntLit, Self::Tensor(Shape::Scalar, Some(f)))
            | (Self::IntLit, Self::Complex(Some(f))) => Some((Dimension::DIMENSIONLESS, *f)),
            (Self::Tensor(Shape::Scalar, Some(e)), Self::IntLit)
            | (Self::Complex(Some(e)), Self::IntLit) => Some((*e, Dimension::DIMENSIONLESS)),
            _ => None,
        };
        if let Some((expected, found)) = dim_pair {
            return ArcheError::UnitMismatch {
                operation: operation.to_owned(),
                expected,
                found,
                distance: expected.l1_distance(found),
            };
        }
        ArcheError::TypeMismatch {
            operation: operation.to_owned(),
            expected: self.to_string(),
            found: found.to_string(),
        }
    }
}

impl From<&ValueType> for Typing {
    fn from(ty: &ValueType) -> Self {
        match ty {
            ValueType::Bool => Self::Bool,
            ValueType::Int => Self::Int,
            ValueType::Rat => Self::Rat,
            ValueType::Complex(d) => Self::Complex(Some(*d)),
            ValueType::Scalar(d) => Self::Tensor(Shape::Scalar, Some(*d)),
            ValueType::Vector(n, d) => Self::Tensor(Shape::Vector(*n), Some(*d)),
            ValueType::Matrix(r, c, d) => Self::Tensor(Shape::Matrix(*r, *c), Some(*d)),
            ValueType::Tuple(items) => Self::Tuple(items.iter().map(Self::from).collect()),
            ValueType::List(elem) => Self::List(Some(Box::new(Self::from(elem.as_ref())))),
            ValueType::Struct(name) => Self::Struct(name.clone()),
            ValueType::Enum(name) => Self::Enum(name.clone()),
            ValueType::Fn(sig) => Self::Fn(Box::new((sig.0.iter().map(Self::from).collect(), Self::from(&sig.1)))),
            ValueType::System(name) => Self::System(name.clone()),
            ValueType::Network(name) => Self::Network(name.clone()),
            ValueType::Molecule(name) => Self::Molecule(name.clone()),
            ValueType::Species(ns) => Self::Species(ns.clone()),
        }
    }
}

impl From<ValueType> for Typing {
    fn from(ty: ValueType) -> Self {
        Self::from(&ty)
    }
}

impl From<Option<&ValueType>> for Typing {
    fn from(ty: Option<&ValueType>) -> Self {
        ty.map_or(Self::Unknown, Self::from)
    }
}

impl From<Option<ValueType>> for Typing {
    fn from(ty: Option<ValueType>) -> Self {
        ty.as_ref().map_or(Self::Unknown, Self::from)
    }
}

impl fmt::Display for Typing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown => f.write_str("unknown"),
            Self::ZeroLit | Self::IntLit => f.write_str("scalar<1>"),
            Self::Bool => f.write_str("bool"),
            Self::Int => f.write_str("int"),
            Self::Rat => f.write_str("rat"),
            Self::Complex(Some(d)) => write!(f, "complex<{d}>"),
            Self::Complex(None) => f.write_str("complex"),
            Self::Tensor(shape, Some(d)) => write!(f, "{shape}<{d}>"),
            Self::Tensor(shape, None) => write!(f, "{shape}"),
            Self::Tuple(items) => {
                f.write_str("(")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 { f.write_str(", ")?; }
                    write!(f, "{item}")?;
                }
                f.write_str(")")
            }
            Self::List(Some(elem)) => write!(f, "List<{elem}>"),
            Self::List(None) => f.write_str("List<_>"),
            Self::Struct(name) | Self::Enum(name) | Self::System(name) | Self::Network(name) | Self::Molecule(name) => {
                f.write_str(name)
            }
            Self::Species(ns) => write!(f, "{}.{}", ns.0, ns.1),
            Self::Fn(sig) => {
                f.write_str("fn(")?;
                for (i, p) in sig.0.iter().enumerate() {
                    if i > 0 { f.write_str(", ")?; }
                    write!(f, "{p}")?;
                }
                write!(f, ") -> {}", sig.1)
            }
        }
    }
}
