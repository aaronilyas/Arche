//! Values with SI dimensions crossing the runtime/Python boundary, and their JSON serialization.
//! Inputs: `RuntimeValue` instances and JSON via `runtime_json`; outputs: `ValueType` and `{kind, value, dimension, ...}`.

use crate::error::ArcheError;
use crate::quantity::Quantity;
use crate::rational::Rat;
pub use crate::runtime_json::parse_inputs;
use crate::types::ValueType;
use crate::units::Dimension;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::Value;
use std::collections::BTreeMap;

/// A value in SI base units crossing the runtime boundary.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeValue {
    Scalar(Quantity),
    Vector {
        values: Vec<f64>,
        dimension: Dimension,
    },
    Matrix {
        rows: usize,
        cols: usize,
        values: Vec<f64>,
        dimension: Dimension,
    },
    Bool(bool),
    Int(i64),
    Rat(Rat),
    Complex {
        re: f64,
        im: f64,
        dimension: Dimension,
    },
    Tuple(Vec<RuntimeValue>),
    List(Vec<RuntimeValue>),
    Struct {
        name: String,
        fields: BTreeMap<String, RuntimeValue>,
    },
    Enum {
        name: String,
        variant: String,
        fields: Vec<RuntimeValue>,
    },
}

impl RuntimeValue {
    pub const fn scalar(value: f64, dimension: Dimension) -> Self {
        Self::Scalar(Quantity { value, dimension })
    }

    pub const fn vector(values: Vec<f64>, dimension: Dimension) -> Self {
        Self::Vector { values, dimension }
    }

    pub const fn complex(re: f64, im: f64, dimension: Dimension) -> Self {
        Self::Complex { re, im, dimension }
    }

    /// Best-effort static type of this value (`None` for empty `List` whose element type is unconstrained).
    pub fn ty_opt(&self) -> Option<ValueType> {
        Some(match self {
            Self::Scalar(q) => ValueType::Scalar(q.dimension),
            Self::Vector { values, dimension } => ValueType::Vector(values.len(), *dimension),
            Self::Matrix { rows, cols, dimension, .. } => ValueType::Matrix(*rows, *cols, *dimension),
            Self::Bool(_) => ValueType::Bool,
            Self::Int(_) => ValueType::Int,
            Self::Rat(_) => ValueType::Rat,
            Self::Complex { dimension, .. } => ValueType::Complex(*dimension),
            Self::Tuple(items) => {
                let tys = items.iter().map(Self::ty_opt).collect::<Option<Vec<_>>>()?;
                ValueType::Tuple(tys)
            }
            Self::List(items) => {
                let first = items.first()?.ty_opt()?;
                ValueType::List(Box::new(first))
            }
            Self::Struct { name, .. } => ValueType::Struct(name.clone()),
            Self::Enum { name, .. } => ValueType::Enum(name.clone()),
        })
    }

    pub fn ty(&self) -> ValueType {
        self.ty_opt().unwrap_or(ValueType::Scalar(Dimension::DIMENSIONLESS))
    }

    pub fn from_json(json: &Value) -> Result<Self, ArcheError> {
        crate::runtime_json::from_json(json)
    }
}

impl Serialize for RuntimeValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        match self {
            Self::Scalar(q) => {
                map.serialize_entry("kind", "Scalar")?;
                map.serialize_entry("value", &q.value)?;
                map.serialize_entry("dimension", &Some(q.dimension))?;
            }
            Self::Vector { values, dimension } => {
                map.serialize_entry("kind", "Vector")?;
                map.serialize_entry("value", values)?;
                map.serialize_entry("dimension", &Some(*dimension))?;
            }
            Self::Matrix { cols, values, dimension, .. } => {
                map.serialize_entry("kind", "Matrix")?;
                let rows: Vec<_> = values.chunks((*cols).max(1)).collect();
                map.serialize_entry("value", &rows)?;
                map.serialize_entry("dimension", &Some(*dimension))?;
            }
            Self::Bool(v) => {
                map.serialize_entry("kind", "Bool")?;
                map.serialize_entry("value", v)?;
                map.serialize_entry("dimension", &None::<Dimension>)?;
            }
            Self::Int(v) => {
                map.serialize_entry("kind", "Int")?;
                map.serialize_entry("value", v)?;
                map.serialize_entry("dimension", &None::<Dimension>)?;
            }
            Self::Rat(r) => {
                map.serialize_entry("kind", "Rat")?;
                match (i64::try_from(r.num()), i64::try_from(r.den())) {
                    (Ok(n), Ok(d)) => map.serialize_entry("value", &(n, d))?,
                    _ => map.serialize_entry("value", &(r.num().to_string(), r.den().to_string()))?,
                }
                map.serialize_entry("dimension", &None::<Dimension>)?;
            }
            Self::Complex { re, im, dimension } => {
                map.serialize_entry("kind", "Complex")?;
                map.serialize_entry("value", &serde_json::json!({ "re": re, "im": im }))?;
                map.serialize_entry("dimension", &Some(*dimension))?;
            }
            Self::Tuple(items) => {
                map.serialize_entry("kind", "Tuple")?;
                map.serialize_entry("value", items)?;
                map.serialize_entry("dimension", &None::<Dimension>)?;
            }
            Self::List(items) => {
                map.serialize_entry("kind", "List")?;
                map.serialize_entry("value", items)?;
                map.serialize_entry("dimension", &None::<Dimension>)?;
            }
            Self::Struct { name, fields } => {
                map.serialize_entry("kind", "Struct")?;
                map.serialize_entry("type", name)?;
                map.serialize_entry("value", fields)?;
                map.serialize_entry("dimension", &None::<Dimension>)?;
            }
            Self::Enum { name, variant, fields } => {
                map.serialize_entry("kind", "Enum")?;
                map.serialize_entry("type", name)?;
                map.serialize_entry("variant", variant)?;
                map.serialize_entry("value", fields)?;
                map.serialize_entry("dimension", &None::<Dimension>)?;
            }
        }
        map.end()
    }
}
