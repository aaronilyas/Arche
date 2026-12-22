//! Values with SI dimensions that go into and come out of running functions, and their JSON forms.
//! Inputs: JSON `&str` of plain or unit-tagged values; outputs: `RuntimeValue` and its serialized `{kind, value, dimension}`.

use crate::error::ArcheError;
use crate::quantity::{parse_unit, Quantity};
use crate::types::ValueType;
use crate::units::Dimension;
use serde::ser::SerializeStruct;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// A value in SI base units.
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
        /// Row by row.
        values: Vec<f64>,
        dimension: Dimension,
    },
    Bool(bool),
}

impl RuntimeValue {
    pub const fn scalar(value: f64, dimension: Dimension) -> Self {
        Self::Scalar(Quantity { value, dimension })
    }

    pub const fn vector(values: Vec<f64>, dimension: Dimension) -> Self {
        Self::Vector { values, dimension }
    }

    pub fn ty(&self) -> ValueType {
        match self {
            Self::Scalar(quantity) => ValueType::Scalar(quantity.dimension),
            Self::Vector { values, dimension } => ValueType::Vector(values.len(), *dimension),
            Self::Matrix {
                rows,
                cols,
                dimension,
                ..
            } => ValueType::Matrix(*rows, *cols, *dimension),
            Self::Bool(_) => ValueType::Bool,
        }
    }

    /// Reads a number, a list of numbers, a list of rows, or a bool, each of which is dimensionless unless
    /// given as `{"value": ..., "unit": "m/s"}` or with SI exponents as `{"value": ..., "dimension": [...]}`.
    pub fn from_json(json: &Value) -> Result<Self, ArcheError> {
        let plain = Quantity {
            value: 1.0,
            dimension: Dimension::DIMENSIONLESS,
        };
        let Value::Object(object) = json else {
            return tagged(json, plain);
        };
        let Some(value) = object.get("value") else {
            return Err(invalid(json, "an input object needs a `value`".to_owned()));
        };
        match unit(json, object)? {
            Some(_) if value.is_boolean() => {
                Err(invalid(json, "a bool cannot have a unit".to_owned()))
            }
            unit => tagged(value, unit.unwrap_or(plain)),
        }
    }
}

/// Parses a JSON object of inputs by name; see `RuntimeValue::from_json`.
pub fn parse_inputs(json: &str) -> Result<BTreeMap<String, RuntimeValue>, Vec<ArcheError>> {
    let object: Map<String, Value> = serde_json::from_str(json)
        .map_err(|error| vec![failure("inputs", format!("not a JSON object: {error}"))])?;
    let mut inputs = BTreeMap::new();
    let mut errors = Vec::new();
    for (name, value) in &object {
        match RuntimeValue::from_json(value) {
            Ok(value) => {
                inputs.insert(name.clone(), value);
            }
            Err(ArcheError::RuntimeFailed { expression, reason }) => {
                errors.push(failure(&format!("input {name} = {expression}"), reason));
            }
            Err(error) => errors.push(error),
        }
    }
    if errors.is_empty() {
        Ok(inputs)
    } else {
        Err(errors)
    }
}

/// The unit of `object` as a scale and dimension; `kind`, which outputs have, is redundant.
fn unit(json: &Value, object: &Map<String, Value>) -> Result<Option<Quantity>, ArcheError> {
    let known = ["value", "unit", "dimension", "kind"];
    if let Some(key) = object.keys().find(|key| !known.contains(&key.as_str())) {
        return Err(invalid(json, format!("unknown key `{key}`")));
    }
    let unit = object.get("unit").filter(|unit| !unit.is_null());
    let dimension = object.get("dimension").filter(|d| !d.is_null());
    match (unit, dimension) {
        (None, None) => Ok(None),
        (Some(Value::String(unit)), None) => {
            let messages = |errors: Vec<crate::Diagnostic>| {
                let messages: Vec<_> = errors.iter().map(|d| d.error.to_string()).collect();
                invalid(json, messages.join("; "))
            };
            parse_unit(unit).map(Some).map_err(messages)
        }
        (None, Some(dimension)) => {
            let dimension = serde_json::from_value(dimension.clone())
                .map_err(|_| invalid(json, "`dimension` must be 7 SI exponents".to_owned()))?;
            Ok(Some(Quantity {
                value: 1.0,
                dimension,
            }))
        }
        (Some(_), None) => Err(invalid(json, "`unit` must be a string".to_owned())),
        (Some(_), Some(_)) => {
            let reason = "give either `unit` or `dimension`, not both";
            Err(invalid(json, reason.to_owned()))
        }
    }
}

fn tagged(json: &Value, unit: Quantity) -> Result<RuntimeValue, ArcheError> {
    let dimension = unit.dimension;
    let number = |item: &Value| {
        let value = item.as_f64().map(|value| value * unit.value);
        value
            .filter(|value| value.is_finite())
            .ok_or_else(|| invalid(item, "expected a finite number".to_owned()))
    };
    let items = match json {
        Value::Bool(value) => return Ok(RuntimeValue::Bool(*value)),
        Value::Array(items) => items,
        _ => return Ok(RuntimeValue::scalar(number(json)?, dimension)),
    };
    if !items.first().is_some_and(Value::is_array) {
        let values = items.iter().map(number).collect::<Result<Vec<_>, _>>()?;
        return Ok(RuntimeValue::vector(values, dimension));
    }
    let mut values = Vec::new();
    let mut cols = None;
    for row in items {
        let row = row.as_array().map_or(&[][..], Vec::as_slice);
        if row.is_empty() || *cols.get_or_insert(row.len()) != row.len() {
            let reason = "the rows of a matrix must be lists of the same length";
            return Err(invalid(json, reason.to_owned()));
        }
        for item in row {
            values.push(number(item)?);
        }
    }
    Ok(RuntimeValue::Matrix {
        rows: items.len(),
        cols: cols.unwrap_or(0),
        values,
        dimension,
    })
}

fn invalid(json: &Value, reason: String) -> ArcheError {
    failure(&json.to_string(), reason)
}

fn failure(expression: &str, reason: String) -> ArcheError {
    ArcheError::RuntimeFailed {
        expression: expression.to_owned(),
        reason,
    }
}

impl Serialize for RuntimeValue {
    /// Writes `{"kind": "Vector", "value": [1.0, 2.0], "dimension": [1, 0, -1, 0, 0, 0, 0]}`; a matrix is a list
    /// of rows, and the dimension of a bool is null.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut object = serializer.serialize_struct("RuntimeValue", 3)?;
        match self {
            Self::Scalar(quantity) => {
                object.serialize_field("kind", "Scalar")?;
                object.serialize_field("value", &quantity.value)?;
            }
            Self::Vector { values, .. } => {
                object.serialize_field("kind", "Vector")?;
                object.serialize_field("value", values)?;
            }
            Self::Matrix { cols, values, .. } => {
                object.serialize_field("kind", "Matrix")?;
                let rows: Vec<_> = values.chunks((*cols).max(1)).collect();
                object.serialize_field("value", &rows)?;
            }
            Self::Bool(value) => {
                object.serialize_field("kind", "Bool")?;
                object.serialize_field("value", value)?;
            }
        }
        object.serialize_field("dimension", &self.ty().dimension())?;
        object.end()
    }
}
