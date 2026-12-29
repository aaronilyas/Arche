//! Version-tagged structured diagnostics (`ArcheError`) with JSON wire serialization and schema validation.
//! Inputs: `ArcheError` variants or versioned JSON `&str`; outputs: `&'static str` codes and kinds, `Result<String, serde_json::Error>`, and `ArcheError`.

use crate::units::Dimension;
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Schema version for serialized [`ArcheError`] JSON payloads.
pub const ERROR_SCHEMA_VERSION: &str = "1.5.0";

#[derive(Serialize)]
struct ArcheErrorWireRef<'a> {
    schema_version: &'static str,
    code: &'static str,
    kind: &'static str,
    message: String,
    details: ArcheErrorDetailsRef<'a>,
}

#[derive(Deserialize)]
struct ArcheErrorWire {
    schema_version: String,
    kind: String,
    details: serde_json::Value,
}

macro_rules! define_arche_errors {
    ($(
        #[code($code:literal)]
        #[error($msg:literal)]
        $variant:ident { $($field:ident : $ty:ty),* $(,)? }
    ),* $(,)?) => {
        /// Structured error type for the Arche language and compiler toolchain.
        #[derive(Debug, Clone, PartialEq, Error)]
        pub enum ArcheError {
            $(
                #[error($msg)]
                $variant { $($field: $ty),* },
            )*
        }

        impl ArcheError {
            /// Returns the stable variant name for this error.
            pub fn kind(&self) -> &'static str {
                match self {
                    $(Self::$variant { .. } => stringify!($variant),)*
                }
            }

            /// Returns the stable machine-readable code for this error, e.g. `"E0004"`.
            pub fn code(&self) -> &'static str {
                match self {
                    $(Self::$variant { .. } => $code,)*
                }
            }

            /// Serializes this error into a versioned JSON string.
            pub fn to_json(&self) -> Result<String, serde_json::Error> {
                serde_json::to_string(self)
            }
        }

        #[derive(Serialize)]
        #[serde(untagged)]
        enum ArcheErrorDetailsRef<'a> {
            $($variant { $($field: &'a $ty),* },)*
        }

        #[derive(Deserialize)]
        #[serde(tag = "kind", content = "details")]
        enum ArcheErrorPayload {
            $($variant { $($field: $ty),* },)*
        }

        impl Serialize for ArcheError {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let details = match self {
                    $(Self::$variant { $($field),* } => ArcheErrorDetailsRef::$variant { $($field),* },)*
                };
                ArcheErrorWireRef {
                    schema_version: ERROR_SCHEMA_VERSION,
                    code: self.code(),
                    kind: self.kind(),
                    message: self.to_string(),
                    details,
                }
                .serialize(serializer)
            }
        }

        impl From<ArcheErrorPayload> for ArcheError {
            fn from(payload: ArcheErrorPayload) -> Self {
                match payload {
                    $(ArcheErrorPayload::$variant { $($field),* } => Self::$variant { $($field),* },)*
                }
            }
        }
    };
}

define_arche_errors! {
    #[code("E0001")]
    #[error("syntax error: {message}")]
    SyntaxError {
        message: String,
        span: Option<(usize, usize)>,
    },
    #[code("E0002")]
    #[error("unit mismatch in `{operation}`: expected `{expected}`, found `{found}`")]
    UnitMismatch {
        operation: String,
        expected: Dimension,
        found: Dimension,
        distance: u16,
    },
    #[code("E0003")]
    #[error("missing trait `{missing_trait}` on `{target}`")]
    TraitMissing {
        target: String,
        missing_trait: String,
    },
    #[code("E0004")]
    #[error("regime `{regime}` violated: {reason}")]
    RegimeViolated {
        regime: String,
        reason: String,
        lhs_si: f64,
        rhs_si: f64,
        margin: f64,
    },
    #[code("E0005")]
    #[error("diagram port mismatch between `{source_port}` and `{target_port}`: {reason}")]
    DiagramPortMismatch {
        source_port: String,
        target_port: String,
        reason: String,
        distance: Option<u16>,
    },
    #[code("E0006")]
    #[error("oracle `{oracle}` failed: {message}")]
    OracleFailed {
        oracle: String,
        message: String,
    },
    #[code("E0007")]
    #[error("unknown {expected} `{name}`")]
    UnresolvedName {
        name: String,
        expected: String,
    },
    #[code("E0008")]
    #[error("duplicate {category} `{name}`")]
    DuplicateDefinition {
        name: String,
        category: String,
    },
    #[code("E0009")]
    #[error("invalid expression `{expression}`: {reason}")]
    InvalidExpression {
        expression: String,
        reason: String,
    },
    #[code("E0010")]
    #[error("required {direction} port `{port}` is not connected")]
    DiagramPortDangling {
        port: String,
        direction: String,
    },
    #[code("E0011")]
    #[error("idealization `{assumption}` violated: {reason}")]
    IdealizationViolated {
        assumption: String,
        reason: String,
        lhs_si: f64,
        rhs_si: f64,
        margin: f64,
    },
    #[code("E0012")]
    #[error("cannot import `{module}`: {reason}")]
    ImportFailed {
        module: String,
        reason: String,
    },
    #[code("E0013")]
    #[error("type mismatch in `{operation}`: expected `{expected}`, found `{found}`")]
    TypeMismatch {
        operation: String,
        expected: String,
        found: String,
    },
    #[code("E0014")]
    #[error("runtime error in `{expression}`: {reason}")]
    RuntimeFailed {
        expression: String,
        reason: String,
    },
    #[code("E0015")]
    #[error("stoichiometry violation in `{subject}` ({violation}): {reason}")]
    StoichiometryViolated {
        subject: String,
        violation: String,
        reason: String,
        imbalance: f64,
    },
    #[code("E0016")]
    #[error("detailed balance violated in `{network}`: {reason}")]
    DetailedBalanceViolated {
        network: String,
        cycle: Vec<i64>,
        reason: String,
        margin: f64,
    },
    #[code("E0017")]
    #[error("spec contract `{spec}` violated on `{target}`: {reason}")]
    SpecContractViolated {
        spec: String,
        target: String,
        reason: String,
    },
    #[code("E0018")]
    #[error("derivation `{derive}` step {step} failed ({justification}): {reason}")]
    DeriveStepFailed {
        derive: String,
        step: usize,
        justification: String,
        reason: String,
    },
}

impl<'de> Deserialize<'de> for ArcheError {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = ArcheErrorWire::deserialize(deserializer)?;
        if wire.schema_version != ERROR_SCHEMA_VERSION {
            return Err(de::Error::custom(format!(
                "unsupported error schema_version `{}`: expected `{ERROR_SCHEMA_VERSION}`",
                wire.schema_version
            )));
        }
        let payload: ArcheErrorPayload = serde_json::from_value(serde_json::json!({
            "kind": wire.kind,
            "details": wire.details,
        }))
        .map_err(de::Error::custom)?;
        Ok(payload.into())
    }
}
