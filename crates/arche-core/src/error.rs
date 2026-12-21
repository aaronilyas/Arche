//! Version-tagged structured diagnostics (`ArcheError`) with JSON wire serialization and schema validation.
//! Inputs: `ArcheError` variants or versioned JSON `&str`; outputs: `&'static str` kinds, `Result<String, serde_json::Error>`, and `ArcheError`.

use crate::units::Dimension;
use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Schema version for serialized [`ArcheError`] JSON payloads.
pub const ERROR_SCHEMA_VERSION: &str = "1.0.0";

#[derive(Serialize)]
struct ArcheErrorWireRef<'a> {
    schema_version: &'static str,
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
        #[error($msg:literal)]
        $variant:ident { $($field:ident : $ty:ty),* $(,)? }
    ),* $(,)?) => {
        /// Structured error type for the Arche language and compiler toolchain.
        #[derive(Debug, Clone, PartialEq, Eq, Error)]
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
    #[error("syntax error: {message}")]
    SyntaxError {
        message: String,
        span: Option<(usize, usize)>,
    },
    #[error("unit mismatch in `{operation}`: expected `{expected}`, found `{found}`")]
    UnitMismatch {
        operation: String,
        expected: Dimension,
        found: Dimension,
    },
    #[error("missing trait `{missing_trait}` on `{target}`")]
    TraitMissing {
        target: String,
        missing_trait: String,
    },
    #[error("regime `{regime}` violated: {reason}")]
    RegimeViolated {
        regime: String,
        reason: String,
    },
    #[error("diagram port mismatch between `{source_port}` and `{target_port}`: {reason}")]
    DiagramPortMismatch {
        source_port: String,
        target_port: String,
        reason: String,
    },
    #[error("oracle `{oracle}` failed: {message}")]
    OracleFailed {
        oracle: String,
        message: String,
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
