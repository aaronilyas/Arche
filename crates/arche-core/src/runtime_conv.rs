//! Runtime boundary conversion between `RuntimeValue` and interpreter `Value<f64>` against `ValueType` and `TypeDefs`.
//! Inputs: `&RuntimeValue`, `Value<f64>`, `&ValueType`, `&TypeDefs`; outputs: `Result<Value<f64>, ArcheError>` and `Option<RuntimeValue>`.

use crate::algebra::{Tensor, Value};
use crate::error::ArcheError;
use crate::rational::Rat;
use crate::runtime_value::RuntimeValue;
use crate::type_defs::TypeDefs;
use crate::types::{Shape, Typing, ValueType};
use std::collections::BTreeMap;

pub(crate) fn convert_input(
    value: &RuntimeValue,
    expected: &ValueType,
    types: &TypeDefs,
    op: &str,
) -> Result<Value<f64>, ArcheError> {
    match (expected, value) {
        (ValueType::Bool, RuntimeValue::Bool(b)) => Ok(Value::Bool(*b)),
        (ValueType::Int, RuntimeValue::Int(n)) => Ok(Value::Int(*n)),
        (ValueType::Int, RuntimeValue::Scalar(q))
            if q.dimension.is_dimensionless()
                && q.value.is_finite()
                && q.value.fract() == 0.0
                && q.value.abs() <= 9_007_199_254_740_992.0 =>
        {
            Ok(Value::Int(q.value as i64))
        }
        (ValueType::Rat, RuntimeValue::Rat(r)) => Ok(Value::Rat(*r)),
        (ValueType::Rat, RuntimeValue::Int(n)) => Ok(Value::Rat(Rat::from_int(i128::from(*n)))),
        (ValueType::Rat, RuntimeValue::Scalar(q))
            if q.dimension.is_dimensionless()
                && q.value.is_finite()
                && q.value.fract() == 0.0
                && q.value.abs() <= 9_007_199_254_740_992.0 =>
        {
            Ok(Value::Rat(Rat::from_int(i128::from(q.value as i64))))
        }
        (ValueType::Scalar(ed), RuntimeValue::Scalar(q)) if *ed == q.dimension => {
            if !q.value.is_finite() {
                return Err(non_finite(op));
            }
            Ok(Value::Tensor(Tensor::scalar(q.value)))
        }
        (ValueType::Scalar(ed), RuntimeValue::Int(n)) if ed.is_dimensionless() => {
            Ok(Value::Tensor(Tensor::scalar(*n as f64)))
        }
        (ValueType::Vector(len, ed), RuntimeValue::Vector { values, dimension })
            if *len == values.len() && *ed == *dimension =>
        {
            if !values.iter().all(|v| v.is_finite()) {
                return Err(non_finite(op));
            }
            Ok(Value::Tensor(Tensor { shape: Shape::Vector(*len), items: values.clone() }))
        }
        (ValueType::Matrix(r, c, ed), RuntimeValue::Matrix { rows, cols, values, dimension })
            if *r == *rows && *c == *cols && *ed == *dimension =>
        {
            if values.len() != r * c || !values.iter().all(|v| v.is_finite()) {
                return Err(non_finite(op));
            }
            Ok(Value::Tensor(Tensor { shape: Shape::Matrix(*r, *c), items: values.clone() }))
        }
        (ValueType::Complex(ed), RuntimeValue::Complex { re, im, dimension })
            if *ed == *dimension =>
        {
            if !re.is_finite() || !im.is_finite() {
                return Err(non_finite(op));
            }
            Ok(Value::Complex(*re, *im))
        }
        (ValueType::Tuple(tys), RuntimeValue::Tuple(items)) if tys.len() == items.len() => items
            .iter()
            .zip(tys)
            .map(|(v, t)| convert_input(v, t, types, op))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Tuple),
        (ValueType::List(elem), RuntimeValue::List(items)) => items
            .iter()
            .map(|v| convert_input(v, elem, types, op))
            .collect::<Result<Vec<_>, _>>()
            .map(|items| Value::List { elem_ty: Some((**elem).clone()), items }),
        (ValueType::List(elem), RuntimeValue::Vector { values, dimension }) => values
            .iter()
            .map(|&v| convert_input(&RuntimeValue::scalar(v, *dimension), elem, types, op))
            .collect::<Result<Vec<_>, _>>()
            .map(|items| Value::List { elem_ty: Some((**elem).clone()), items }),
        (ValueType::List(elem), RuntimeValue::Matrix { cols, values, dimension, .. }) => values
            .chunks((*cols).max(1))
            .map(|row| convert_input(&RuntimeValue::vector(row.to_vec(), *dimension), elem, types, op))
            .collect::<Result<Vec<_>, _>>()
            .map(|items| Value::List { elem_ty: Some((**elem).clone()), items }),
        (ValueType::Struct(ename), RuntimeValue::Struct { name, fields }) if ename == name => {
            let def = types.structs.get(ename).ok_or_else(|| mismatch(op, expected, value))?;
            if let Some(extra) = fields.keys().find(|k| def.field(k).is_none()) {
                return Err(ArcheError::RuntimeFailed {
                    expression: op.to_owned(),
                    reason: format!("unknown field `{extra}` in struct `{ename}`"),
                });
            }
            let mut out = BTreeMap::new();
            for (fname, fty) in &def.fields {
                let (Some(fval), Some(fty)) = (fields.get(fname), fty) else {
                    return Err(ArcheError::RuntimeFailed {
                        expression: op.to_owned(),
                        reason: format!("missing field `{fname}` in struct `{ename}`"),
                    });
                };
                out.insert(fname.clone(), convert_input(fval, fty, types, op)?);
            }
            Ok(Value::Struct { name: ename.clone(), fields: out })
        }
        (ValueType::Enum(ename), RuntimeValue::Enum { name, variant, fields }) if ename == name => {
            let def = types.enums.get(ename).ok_or_else(|| mismatch(op, expected, value))?;
            let vtys = def.variant(variant).ok_or_else(|| ArcheError::RuntimeFailed {
                expression: op.to_owned(),
                reason: format!("unknown variant `{variant}` for enum `{ename}`"),
            })?;
            if vtys.len() != fields.len() {
                return Err(mismatch(op, expected, value));
            }
            let mut out = Vec::with_capacity(fields.len());
            for (fval, fty) in fields.iter().zip(vtys) {
                let Some(fty) = fty else { return Err(mismatch(op, expected, value)) };
                out.push(convert_input(fval, fty, types, op)?);
            }
            Ok(Value::Enum { name: ename.clone(), variant: variant.clone(), fields: out })
        }
        _ => Err(mismatch(op, expected, value)),
    }
}

pub(crate) fn tag(value: Value<f64>, ty: &ValueType, types: &TypeDefs) -> Option<RuntimeValue> {
    Some(match (value, ty) {
        (Value::Bool(b), ValueType::Bool) => RuntimeValue::Bool(b),
        (Value::Int(n), ValueType::Int) => RuntimeValue::Int(n),
        (Value::Rat(r), ValueType::Rat) => RuntimeValue::Rat(r),
        (Value::Complex(re, im), ValueType::Complex(d)) => RuntimeValue::complex(re, im, *d),
        (Value::Tensor(t), ValueType::Scalar(d)) => RuntimeValue::scalar(*t.items.first()?, *d),
        (Value::Tensor(t), ValueType::Vector(_, d)) => RuntimeValue::vector(t.items, *d),
        (Value::Tensor(t), ValueType::Matrix(rows, cols, d)) => RuntimeValue::Matrix {
            rows: *rows,
            cols: *cols,
            values: t.items,
            dimension: *d,
        },
        (Value::Tuple(vs), ValueType::Tuple(ts)) if vs.len() == ts.len() => vs
            .into_iter()
            .zip(ts)
            .map(|(v, t)| tag(v, t, types))
            .collect::<Option<Vec<_>>>()
            .map(RuntimeValue::Tuple)?,
        (Value::List { items: vs, .. }, ValueType::List(elem)) => vs
            .into_iter()
            .map(|v| tag(v, elem, types))
            .collect::<Option<Vec<_>>>()
            .map(RuntimeValue::List)?,
        (Value::Struct { name, fields }, ValueType::Struct(tname)) if name == *tname => {
            let def = types.structs.get(&name)?;
            let mut out = BTreeMap::new();
            for (fname, fty) in &def.fields {
                let val = fields.get(fname)?.clone();
                out.insert(fname.clone(), tag(val, fty.as_ref()?, types)?);
            }
            RuntimeValue::Struct { name, fields: out }
        }
        (Value::Enum { name, variant, fields }, ValueType::Enum(tname)) if name == *tname => {
            let vtys = types.enums.get(&name)?.variant(&variant)?;
            let items = fields
                .into_iter()
                .zip(vtys)
                .map(|(v, t)| tag(v, t.as_ref()?, types))
                .collect::<Option<Vec<_>>>()?;
            RuntimeValue::Enum { name, variant, fields: items }
        }
        _ => return None,
    })
}

fn mismatch(op: &str, expected: &ValueType, found: &RuntimeValue) -> ArcheError {
    let found_typing = found.ty_opt().map_or(Typing::List(None), Typing::from);
    Typing::from(expected).conflict(op, &found_typing)
}

fn non_finite(op: &str) -> ArcheError {
    ArcheError::RuntimeFailed {
        expression: op.to_owned(),
        reason: "the value is not finite or has the wrong number of components".to_owned(),
    }
}
