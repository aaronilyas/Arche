//! Value types: tensor shape and SI dimension together, or `bool`, fully known (`ValueType`) or partly (`Typing`).
//! Inputs: `&TypeExpr`, `&str` source; outputs: `Option<ValueType>`, `Typing`, component names, and mismatch `ArcheError`s.

use crate::ast::{TypeExpr, TypeKind};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::quantity::resolve_unit;
use crate::units::Dimension;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The number and arrangement of a tensor's components, which all have the same dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Scalar,
    Vector(usize),
    /// Rows and columns; components are stored row by row.
    Matrix(usize, usize),
}

/// The type of a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValueType {
    Scalar(Dimension),
    Vector(usize, Dimension),
    Matrix(usize, usize, Dimension),
    Bool,
}

/// What is known about the type of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Typing {
    /// Undeclared or erroneous, with the error already reported; compatible with everything.
    Unknown,
    Bool,
    /// The dimension is `None` if any will do, as for a bare zero.
    Tensor(Shape, Option<Dimension>),
}

impl Shape {
    /// The number of components.
    pub const fn size(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector(length) => length,
            Self::Matrix(rows, cols) => rows * cols,
        }
    }

    /// The shape of a product: with a scalar, of a matrix and a vector, or of two matrices.
    pub fn product(self, rhs: Self) -> Option<Self> {
        match (self, rhs) {
            (Self::Scalar, shape) | (shape, Self::Scalar) => Some(shape),
            (Self::Matrix(rows, inner), Self::Vector(length)) if inner == length => {
                Some(Self::Vector(rows))
            }
            (Self::Matrix(rows, inner), Self::Matrix(outer, cols)) if inner == outer => {
                Some(Self::Matrix(rows, cols))
            }
            _ => None,
        }
    }

    /// The shape and number of the items that an index selects from.
    pub const fn item(self) -> Option<(Self, usize)> {
        match self {
            Self::Scalar => None,
            Self::Vector(length) => Some((Self::Scalar, length)),
            Self::Matrix(rows, cols) => Some((Self::Vector(cols), rows)),
        }
    }

    /// The names of the components of a quantity called `name`: itself if scalar, `v.x` in up to three
    /// dimensions, `v[3]` beyond, and `m[0][1]` for matrices.
    pub fn component_names(self, name: &str) -> Vec<String> {
        match self {
            Self::Scalar => vec![name.to_owned()],
            Self::Vector(length) if length <= 3 => {
                let axes = ["x", "y", "z"].iter().take(length);
                axes.map(|axis| format!("{name}.{axis}")).collect()
            }
            Self::Vector(length) => (0..length).map(|i| format!("{name}[{i}]")).collect(),
            Self::Matrix(rows, cols) => (0..rows * cols)
                .map(|i| format!("{name}[{}][{}]", i / cols, i % cols))
                .collect(),
        }
    }
}

impl ValueType {
    pub const fn new(shape: Shape, dimension: Dimension) -> Self {
        match shape {
            Shape::Scalar => Self::Scalar(dimension),
            Shape::Vector(length) => Self::Vector(length, dimension),
            Shape::Matrix(rows, cols) => Self::Matrix(rows, cols, dimension),
        }
    }

    /// The SI dimension of every component; `None` for `bool`.
    pub const fn dimension(self) -> Option<Dimension> {
        match self {
            Self::Scalar(dimension)
            | Self::Vector(_, dimension)
            | Self::Matrix(_, _, dimension) => Some(dimension),
            Self::Bool => None,
        }
    }

    /// The arrangement of the components; a `bool` is stored as the single number 0 or 1.
    pub const fn shape(self) -> Shape {
        match self {
            Self::Scalar(_) | Self::Bool => Shape::Scalar,
            Self::Vector(length, _) => Shape::Vector(length),
            Self::Matrix(rows, cols, _) => Shape::Matrix(rows, cols),
        }
    }

    /// Resolves a type annotation, or reports the errors in its unit.
    pub fn resolve(
        source: &str,
        annotation: &TypeExpr,
        diagnostics: &mut Vec<Diagnostic>,
    ) -> Option<Self> {
        let (shape, unit) = match &annotation.kind {
            TypeKind::Bool => return Some(Self::Bool),
            TypeKind::Scalar(unit) => (Shape::Scalar, unit),
            TypeKind::Vector { length, unit } => (Shape::Vector(*length), unit),
            TypeKind::Matrix { rows, cols, unit } => (Shape::Matrix(*rows, *cols), unit),
        };
        match resolve_unit(source, unit) {
            Ok(quantity) => Some(Self::new(shape, quantity.dimension)),
            Err(errors) => {
                diagnostics.extend(errors);
                None
            }
        }
    }
}

impl Typing {
    pub const fn scalar(dimension: Option<Dimension>) -> Self {
        Self::Tensor(Shape::Scalar, dimension)
    }

    /// The type both agree on, completed by what is known about either; `None` if they conflict.
    pub fn unify(self, other: Self) -> Option<Self> {
        match (self, other) {
            (Self::Unknown, known) | (known, Self::Unknown) => Some(known),
            (Self::Bool, Self::Bool) => Some(Self::Bool),
            (Self::Tensor(a, None), Self::Tensor(b, dimension))
            | (Self::Tensor(a, dimension), Self::Tensor(b, None))
                if a == b =>
            {
                Some(Self::Tensor(a, dimension))
            }
            _ => (self == other).then_some(self),
        }
    }

    /// The type of a variable holding such a value: without a dimension, zero is a plain number.
    pub fn settled(self) -> Option<ValueType> {
        match self {
            Self::Unknown => None,
            Self::Bool => Some(ValueType::Bool),
            Self::Tensor(shape, dimension) => {
                Some(ValueType::new(shape, dimension.unwrap_or_default()))
            }
        }
    }

    /// The error for a value of type `found` where `self` is expected: `UnitMismatch` if only the
    /// dimensions differ, and else `TypeMismatch`.
    pub fn conflict(self, operation: &str, found: Self) -> ArcheError {
        if let (Self::Tensor(a, Some(expected)), Self::Tensor(b, Some(found))) = (self, found) {
            if a == b {
                return ArcheError::UnitMismatch {
                    operation: operation.to_owned(),
                    expected,
                    found,
                    distance: expected.l1_distance(found),
                };
            }
        }
        ArcheError::TypeMismatch {
            operation: operation.to_owned(),
            expected: self.to_string(),
            found: found.to_string(),
        }
    }
}

impl From<ValueType> for Typing {
    fn from(ty: ValueType) -> Self {
        match ty {
            ValueType::Bool => Self::Bool,
            _ => Self::Tensor(ty.shape(), ty.dimension()),
        }
    }
}

/// An undetermined type is one whose error has already been reported.
impl From<Option<ValueType>> for Typing {
    fn from(ty: Option<ValueType>) -> Self {
        ty.map_or(Self::Unknown, Self::from)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar => f.write_str("scalar"),
            Self::Vector(length) => write!(f, "vec{length}"),
            Self::Matrix(rows, cols) if rows == cols => write!(f, "mat{rows}"),
            Self::Matrix(rows, cols) => write!(f, "mat{rows}x{cols}"),
        }
    }
}

impl fmt::Display for Typing {
    /// Writes the shape with the dimension, e.g. `vec3<L T^-1>`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown => f.write_str("unknown"),
            Self::Bool => f.write_str("bool"),
            Self::Tensor(shape, Some(dimension)) => write!(f, "{shape}<{dimension}>"),
            Self::Tensor(shape, None) => write!(f, "{shape}"),
        }
    }
}

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Typing::from(*self).fmt(f)
    }
}
