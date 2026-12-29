//! Value types (`ValueType`, `Shape`) covering tensors, `bool`, `int`, `rat`, `complex<U>`, tuples, lists, structs, enums.
//! Inputs: `&TypeExpr`, `&TypeDefs`, `&str` source; outputs: `Option<ValueType>`, `Shape`, component names.

use crate::ast::{TypeExpr, TypeKind, UnitExpr};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::quantity::{resolve_unit, resolve_unit_scale};
use crate::type_defs::TypeDefs;
pub use crate::typing::Typing;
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

/// The resolved static type of a value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValueType {
    Scalar(Dimension),
    Vector(usize, Dimension),
    Matrix(usize, usize, Dimension),
    Bool,
    Int,
    Rat,
    Complex(Dimension),
    Tuple(Vec<ValueType>),
    List(Box<ValueType>),
    Struct(String),
    Enum(String),
    Fn(Box<(Vec<ValueType>, ValueType)>),
    System(String),
    Network(String),
    Molecule(String),
    /// A specific named species inside a reaction network `(network_name, species_name)`.
    Species(Box<(String, String)>),
}

impl Shape {
    pub const fn size(self) -> usize {
        match self {
            Self::Scalar => 1,
            Self::Vector(length) => length,
            Self::Matrix(rows, cols) => rows * cols,
        }
    }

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

    pub const fn item(self) -> Option<(Self, usize)> {
        match self {
            Self::Scalar => None,
            Self::Vector(length) => Some((Self::Scalar, length)),
            Self::Matrix(rows, cols) => Some((Self::Vector(cols), rows)),
        }
    }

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

    pub const fn dimension(&self) -> Option<Dimension> {
        match self {
            Self::Scalar(d) | Self::Vector(_, d) | Self::Matrix(_, _, d) | Self::Complex(d) => {
                Some(*d)
            }
            _ => None,
        }
    }

    pub const fn shape(&self) -> Shape {
        match self {
            Self::Vector(length, _) => Shape::Vector(*length),
            Self::Matrix(rows, cols, _) => Shape::Matrix(*rows, *cols),
            _ => Shape::Scalar,
        }
    }

    /// Resolves a type annotation against declared `struct`/`enum` definitions and SI units.
    pub fn resolve(
        source: &str,
        annotation: &TypeExpr,
        types: &TypeDefs,
        diagnostics: &mut Vec<Diagnostic>,
    ) -> Option<Self> {
        match &annotation.kind {
            TypeKind::Bool => Some(Self::Bool),
            TypeKind::Int => Some(Self::Int),
            TypeKind::Rat => Some(Self::Rat),
            TypeKind::Complex(unit) => {
                resolve_linear_dim(source, unit, "complex", diagnostics).map(Self::Complex)
            }
            TypeKind::Tuple(items) => {
                let mut resolved = Vec::with_capacity(items.len());
                let mut ok = true;
                for item in items {
                    match Self::resolve(source, item, types, diagnostics) {
                        Some(ty) => resolved.push(ty),
                        None => ok = false,
                    }
                }
                ok.then_some(Self::Tuple(resolved))
            }
            TypeKind::List(elem) => {
                let elem = Self::resolve(source, elem, types, diagnostics)?;
                Some(Self::List(Box::new(elem)))
            }
            TypeKind::Fn { params, returns } => {
                let mut resolved = Vec::with_capacity(params.len());
                let mut ok = true;
                for p in params {
                    match Self::resolve(source, p, types, diagnostics) {
                        Some(ty) => resolved.push(ty),
                        None => ok = false,
                    }
                }
                let ret = Self::resolve(source, returns, types, diagnostics);
                match (ok, ret) {
                    (true, Some(r)) => Some(Self::Fn(Box::new((resolved, r)))),
                    _ => None,
                }
            }
            TypeKind::Scalar(unit) => {
                if let [f] = unit.factors.as_slice() {
                    if f.exponent == 1 && f.den == 1 {
                        if types.structs.contains_key(&f.symbol.name) {
                            return Some(Self::Struct(f.symbol.name.clone()));
                        }
                        if types.enums.contains_key(&f.symbol.name) {
                            return Some(Self::Enum(f.symbol.name.clone()));
                        }
                        if types.systems.contains(&f.symbol.name) {
                            return Some(Self::System(f.symbol.name.clone()));
                        }
                        if types.networks.contains(&f.symbol.name) {
                            return Some(Self::Network(f.symbol.name.clone()));
                        }
                        if types.molecules.contains(&f.symbol.name) {
                            return Some(Self::Molecule(f.symbol.name.clone()));
                        }
                    }
                }
                match resolve_unit(source, unit) {
                    Ok(q) => Some(Self::Scalar(q.dimension)),
                    Err(errors) => {
                        diagnostics.extend(errors);
                        None
                    }
                }
            }
            TypeKind::Vector { length, unit } => {
                resolve_linear_dim(source, unit, "vec", diagnostics)
                    .map(|dim| Self::Vector(*length, dim))
            }
            TypeKind::Matrix { rows, cols, unit } => {
                resolve_linear_dim(source, unit, "mat", diagnostics)
                    .map(|dim| Self::Matrix(*rows, *cols, dim))
            }
        }
    }
}

fn resolve_linear_dim(
    source: &str,
    unit: &UnitExpr,
    container: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<Dimension> {
    match resolve_unit_scale(source, unit) {
        Ok(scale) if scale.is_affine() => {
            let error = ArcheError::InvalidExpression {
                expression: unit.span.slice(source).to_owned(),
                reason: format!(
                    "affine temperature unit cannot be used in `{container}<...>`; use `K`"
                ),
            };
            diagnostics.push(Diagnostic::new(error, unit.span));
            None
        }
        Ok(scale) => Some(scale.dimension),
        Err(errors) => {
            diagnostics.extend(errors);
            None
        }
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

impl fmt::Display for ValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Typing::from(self).fmt(f)
    }
}
