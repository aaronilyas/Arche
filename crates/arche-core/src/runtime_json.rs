//! JSON input deserialization for `RuntimeValue`, including unit/dimension tagging and affine temperature conversion.
//! Inputs: JSON `&str` or `&serde_json::Value`; outputs: `Result<RuntimeValue, ArcheError>` and `BTreeMap<String, RuntimeValue>`.

use crate::error::ArcheError;
use crate::quantity::{parse_unit_scale, UnitScale};
use crate::rational::Rat;
use crate::runtime_value::RuntimeValue;
use crate::units::Dimension;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Parses a JSON object of inputs by name; see `from_json`.
pub fn parse_inputs(json: &str) -> Result<BTreeMap<String, RuntimeValue>, Vec<ArcheError>> {
    let object: Map<String, Value> = serde_json::from_str(json)
        .map_err(|error| vec![failure("inputs", format!("not a JSON object: {error}"))])?;
    let mut inputs = BTreeMap::new();
    let mut errors = Vec::new();
    for (name, value) in &object {
        match from_json(value) {
            Ok(value) => {
                inputs.insert(name.clone(), value);
            }
            Err(ArcheError::RuntimeFailed { expression, reason }) => {
                errors.push(failure(&format!("input {name} = {expression}"), reason));
            }
            Err(error) => errors.push(error),
        }
    }
    if errors.is_empty() { Ok(inputs) } else { Err(errors) }
}

pub(crate) fn from_json(json: &Value) -> Result<RuntimeValue, ArcheError> {
    let Value::Object(object) = json else {
        return tagged_plain(json, UnitScale::DIMENSIONLESS, false);
    };
    let mut explicit_matrix = false;
    if let Some(Value::String(kind)) = object.get("kind") {
        match kind.as_str() {
            "Int" => return parse_int_obj(json, object),
            "Rat" => return parse_rat_obj(json, object),
            "Complex" => return parse_complex_obj(json, object),
            "Tuple" => return parse_seq_obj(json, object, true),
            "List" => return parse_seq_obj(json, object, false),
            "Struct" => return parse_struct_obj(json, object),
            "Enum" => return parse_enum_obj(json, object),
            "Matrix" => explicit_matrix = true,
            "Scalar" | "Vector" | "Bool" => {}
            other => return Err(invalid(json, format!("unknown value kind `{other}`"))),
        }
    }
    let Some(value) = object.get("value") else {
        return Err(invalid(json, "an input object needs a `value`".to_owned()));
    };
    if value.is_object() && value.get("re").is_some() && value.get("im").is_some() {
        return parse_complex_obj(json, object);
    }
    match unit_of(json, object, &["value", "unit", "dimension", "kind"])? {
        Some(_) if value.is_boolean() => Err(invalid(json, "a bool cannot have a unit".to_owned())),
        unit => tagged_plain(value, unit.unwrap_or(UnitScale::DIMENSIONLESS), explicit_matrix),
    }
}

fn parse_int_obj(json: &Value, obj: &Map<String, Value>) -> Result<RuntimeValue, ArcheError> {
    check_keys(json, obj, &["kind", "value", "dimension"])?;
    let val = obj
        .get("value")
        .and_then(Value::as_i64)
        .ok_or_else(|| invalid(json, "`Int` value must be a 64-bit integer".to_owned()))?;
    Ok(RuntimeValue::Int(val))
}

fn parse_rat_obj(json: &Value, obj: &Map<String, Value>) -> Result<RuntimeValue, ArcheError> {
    check_keys(json, obj, &["kind", "value", "dimension"])?;
    let value = obj.get("value").ok_or_else(|| invalid(json, "`Rat` needs `value`".to_owned()))?;
    let parse_i128 = |v: &Value| {
        v.as_i64()
            .map(i128::from)
            .or_else(|| v.as_u64().map(i128::from))
            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
    };
    let rat = match value {
        Value::Array(pair) if pair.len() == 2 => {
            parse_i128(&pair[0]).zip(parse_i128(&pair[1])).and_then(|(n, d)| Rat::new(n, d))
        }
        Value::String(s) => match s.split_once('/') {
            Some((a, b)) => a.trim().parse().ok().zip(b.trim().parse().ok()).and_then(|(n, d)| Rat::new(n, d)),
            None => Rat::from_decimal_str(s),
        },
        Value::Number(n) => n.as_i64().map(|v| Rat::from_int(i128::from(v))),
        _ => None,
    };
    rat.map(RuntimeValue::Rat)
        .ok_or_else(|| invalid(json, "`Rat` value must be `[num, den]` with nonzero denominator".to_owned()))
}

fn parse_complex_obj(json: &Value, obj: &Map<String, Value>) -> Result<RuntimeValue, ArcheError> {
    let scale = unit_of(json, obj, &["kind", "value", "unit", "dimension"])?
        .unwrap_or(UnitScale::DIMENSIONLESS);
    if scale.is_affine() {
        return Err(invalid(json, "complex values cannot use affine temperature units".to_owned()));
    }
    let val = obj.get("value").and_then(Value::as_object).ok_or_else(|| {
        invalid(json, "`Complex` value must be `{\"re\": ..., \"im\": ...}`".to_owned())
    })?;
    let re = val.get("re").and_then(Value::as_f64).map(|v| v * scale.scale);
    let im = val.get("im").and_then(Value::as_f64).map(|v| v * scale.scale);
    match (re, im) {
        (Some(re), Some(im)) if re.is_finite() && im.is_finite() => {
            Ok(RuntimeValue::Complex { re, im, dimension: scale.dimension })
        }
        _ => Err(invalid(json, "`Complex` `re` and `im` must be finite numbers".to_owned())),
    }
}

fn parse_seq_obj(json: &Value, obj: &Map<String, Value>, is_tuple: bool) -> Result<RuntimeValue, ArcheError> {
    check_keys(json, obj, &["kind", "value", "dimension"])?;
    let items = obj.get("value").and_then(Value::as_array).ok_or_else(|| {
        invalid(json, "sequence value must be a JSON array".to_owned())
    })?;
    let parsed = items.iter().map(from_json).collect::<Result<Vec<_>, _>>()?;
    Ok(if is_tuple { RuntimeValue::Tuple(parsed) } else { RuntimeValue::List(parsed) })
}

fn parse_struct_obj(json: &Value, obj: &Map<String, Value>) -> Result<RuntimeValue, ArcheError> {
    check_keys(json, obj, &["kind", "type", "value", "dimension"])?;
    let name = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        invalid(json, "`Struct` requires a string `type`".to_owned())
    })?;
    let map = obj.get("value").and_then(Value::as_object).ok_or_else(|| {
        invalid(json, "`Struct` requires an object `value`".to_owned())
    })?;
    let mut fields = BTreeMap::new();
    for (k, v) in map {
        fields.insert(k.clone(), from_json(v)?);
    }
    Ok(RuntimeValue::Struct { name: name.to_owned(), fields })
}

fn parse_enum_obj(json: &Value, obj: &Map<String, Value>) -> Result<RuntimeValue, ArcheError> {
    check_keys(json, obj, &["kind", "type", "variant", "value", "dimension"])?;
    let name = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        invalid(json, "`Enum` requires a string `type`".to_owned())
    })?;
    let variant = obj.get("variant").and_then(Value::as_str).ok_or_else(|| {
        invalid(json, "`Enum` requires a string `variant`".to_owned())
    })?;
    let fields = match obj.get("value") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.iter().map(from_json).collect::<Result<Vec<_>, _>>()?,
        _ => return Err(invalid(json, "`Enum` `value` must be an array of payload values".to_owned())),
    };
    Ok(RuntimeValue::Enum { name: name.to_owned(), variant: variant.to_owned(), fields })
}

fn check_keys(json: &Value, obj: &Map<String, Value>, allowed: &[&str]) -> Result<(), ArcheError> {
    if let Some(key) = obj.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(invalid(json, format!("unknown key `{key}`")));
    }
    Ok(())
}

fn unit_of(json: &Value, object: &Map<String, Value>, allowed: &[&str]) -> Result<Option<UnitScale>, ArcheError> {
    check_keys(json, object, allowed)?;
    let unit = object.get("unit").filter(|u| !u.is_null());
    let dimension = object.get("dimension").filter(|d| !d.is_null());
    match (unit, dimension) {
        (None, None) => Ok(None),
        (Some(Value::String(u)), None) => parse_unit_scale(u).map(Some).map_err(|errors| {
            let msgs: Vec<_> = errors.iter().map(|d| d.error.to_string()).collect();
            invalid(json, msgs.join("; "))
        }),
        (None, Some(dim)) => {
            let dimension: Dimension = serde_json::from_value(dim.clone())
                .map_err(|_| invalid(json, "`dimension` must be 7 SI exponents".to_owned()))?;
            Ok(Some(UnitScale { scale: 1.0, scale_den: 1.0, zero_shift: 0.0, si_offset: 0.0, dimension }))
        }
        (Some(_), None) => Err(invalid(json, "`unit` must be a string".to_owned())),
        (Some(_), Some(_)) => Err(invalid(json, "give either `unit` or `dimension`, not both".to_owned())),
    }
}

fn is_large_i64(item: &Value) -> bool {
    item.as_i64().is_some_and(|i| i.abs() > 9_007_199_254_740_992)
}

fn tagged_plain(json: &Value, unit: UnitScale, explicit_matrix: bool) -> Result<RuntimeValue, ArcheError> {
    let dimension = unit.dimension;
    let plain_dimless = !unit.is_affine()
        && dimension.is_dimensionless()
        && unit.scale == 1.0
        && unit.scale_den == 1.0;
    let number = |item: &Value| {
        item.as_f64()
            .map(|v| unit.to_si(v))
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid(item, "expected a finite number".to_owned()))
    };
    let items = match json {
        Value::Bool(value) => return Ok(RuntimeValue::Bool(*value)),
        Value::Array(items) => items,
        _ => {
            if plain_dimless {
                if let Some(i) = json.as_i64() {
                    if i.abs() > 9_007_199_254_740_992 {
                        return Ok(RuntimeValue::Int(i));
                    }
                }
            }
            return Ok(RuntimeValue::scalar(number(json)?, dimension));
        }
    };
    if items.is_empty() {
        return Ok(RuntimeValue::List(Vec::new()));
    }
    if items.iter().all(Value::is_number) {
        if plain_dimless && items.iter().any(is_large_i64) {
            return items
                .iter()
                .map(|i| tagged_plain(i, unit, false))
                .collect::<Result<Vec<_>, _>>()
                .map(RuntimeValue::List);
        }
        return items
            .iter()
            .map(number)
            .collect::<Result<Vec<_>, _>>()
            .map(|v| RuntimeValue::vector(v, dimension));
    }
    if items.iter().all(Value::is_array) {
        let first_len = items[0].as_array().map_or(0, Vec::len);
        let rect_nums = first_len > 0
            && items.iter().all(|row| {
                row.as_array().is_some_and(|r| {
                    r.len() == first_len
                        && r.iter().all(|x| x.is_number() && !(plain_dimless && is_large_i64(x)))
                })
            });
        if rect_nums {
            let mut values = Vec::with_capacity(items.len() * first_len);
            for row in items {
                if let Some(r) = row.as_array() {
                    for item in r {
                        values.push(number(item)?);
                    }
                }
            }
            return Ok(RuntimeValue::Matrix { rows: items.len(), cols: first_len, values, dimension });
        }
        if explicit_matrix {
            return Err(invalid(json, "the rows of a matrix must be lists of the same length".to_owned()));
        }
    }
    let parse_elem = |item: &Value| {
        if plain_dimless { from_json(item) } else { tagged_plain(item, unit, false) }
    };
    items.iter().map(parse_elem).collect::<Result<Vec<_>, _>>().map(RuntimeValue::List)
}

fn invalid(json: &Value, reason: String) -> ArcheError {
    failure(&json.to_string(), reason)
}

fn failure(expression: &str, reason: String) -> ArcheError {
    ArcheError::RuntimeFailed { expression: expression.to_owned(), reason }
}
