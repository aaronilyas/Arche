use crate::units::Dimension;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use thiserror::Error;

/// Schema version for serialized [`ArcheError`] JSON payloads.
pub const ERROR_SCHEMA_VERSION: &str = "1.0.0";

/// Structured error type for the Arche language and compiler toolchain.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ArcheError {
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

impl ArcheError {
    /// Returns the stable variant name for this error.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::SyntaxError { .. } => "SyntaxError",
            Self::UnitMismatch { .. } => "UnitMismatch",
            Self::TraitMissing { .. } => "TraitMissing",
            Self::RegimeViolated { .. } => "RegimeViolated",
            Self::DiagramPortMismatch { .. } => "DiagramPortMismatch",
            Self::OracleFailed { .. } => "OracleFailed",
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
    SyntaxError {
        message: &'a str,
        span: Option<(usize, usize)>,
    },
    UnitMismatch {
        operation: &'a str,
        expected: Dimension,
        found: Dimension,
    },
    TraitMissing {
        target: &'a str,
        missing_trait: &'a str,
    },
    RegimeViolated {
        regime: &'a str,
        reason: &'a str,
    },
    DiagramPortMismatch {
        source_port: &'a str,
        target_port: &'a str,
        reason: &'a str,
    },
    OracleFailed {
        oracle: &'a str,
        message: &'a str,
    },
}

#[derive(Serialize)]
struct ArcheErrorWireRef<'a> {
    schema_version: &'static str,
    kind: &'static str,
    message: String,
    details: ArcheErrorDetailsRef<'a>,
}

impl Serialize for ArcheError {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let details = match self {
            Self::SyntaxError { message, span } => ArcheErrorDetailsRef::SyntaxError {
                message,
                span: *span,
            },
            Self::UnitMismatch {
                operation,
                expected,
                found,
            } => ArcheErrorDetailsRef::UnitMismatch {
                operation,
                expected: *expected,
                found: *found,
            },
            Self::TraitMissing {
                target,
                missing_trait,
            } => ArcheErrorDetailsRef::TraitMissing {
                target,
                missing_trait,
            },
            Self::RegimeViolated { regime, reason } => {
                ArcheErrorDetailsRef::RegimeViolated { regime, reason }
            }
            Self::DiagramPortMismatch {
                source_port,
                target_port,
                reason,
            } => ArcheErrorDetailsRef::DiagramPortMismatch {
                source_port,
                target_port,
                reason,
            },
            Self::OracleFailed { oracle, message } => {
                ArcheErrorDetailsRef::OracleFailed { oracle, message }
            }
        };

        let wire = ArcheErrorWireRef {
            schema_version: ERROR_SCHEMA_VERSION,
            kind: self.kind(),
            message: self.to_string(),
            details,
        };
        wire.serialize(serializer)
    }
}

#[derive(Deserialize)]
#[serde(tag = "kind", content = "details")]
enum ArcheErrorPayload {
    SyntaxError {
        message: String,
        span: Option<(usize, usize)>,
    },
    UnitMismatch {
        operation: String,
        expected: Dimension,
        found: Dimension,
    },
    TraitMissing {
        target: String,
        missing_trait: String,
    },
    RegimeViolated {
        regime: String,
        reason: String,
    },
    DiagramPortMismatch {
        source_port: String,
        target_port: String,
        reason: String,
    },
    OracleFailed {
        oracle: String,
        message: String,
    },
}

impl From<ArcheErrorPayload> for ArcheError {
    fn from(payload: ArcheErrorPayload) -> Self {
        match payload {
            ArcheErrorPayload::SyntaxError { message, span } => Self::SyntaxError { message, span },
            ArcheErrorPayload::UnitMismatch {
                operation,
                expected,
                found,
            } => Self::UnitMismatch {
                operation,
                expected,
                found,
            },
            ArcheErrorPayload::TraitMissing {
                target,
                missing_trait,
            } => Self::TraitMissing {
                target,
                missing_trait,
            },
            ArcheErrorPayload::RegimeViolated { regime, reason } => {
                Self::RegimeViolated { regime, reason }
            }
            ArcheErrorPayload::DiagramPortMismatch {
                source_port,
                target_port,
                reason,
            } => Self::DiagramPortMismatch {
                source_port,
                target_port,
                reason,
            },
            ArcheErrorPayload::OracleFailed { oracle, message } => {
                Self::OracleFailed { oracle, message }
            }
        }
    }
}

#[derive(Deserialize)]
struct ArcheErrorWire {
    schema_version: String,
    kind: String,
    details: serde_json::Value,
}

impl<'de> Deserialize<'de> for ArcheError {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ArcheErrorWire::deserialize(deserializer)?;

        if wire.schema_version != ERROR_SCHEMA_VERSION {
            return Err(de::Error::custom(format!(
                "unsupported error schema_version `{}`: expected `{ERROR_SCHEMA_VERSION}`",
                wire.schema_version
            )));
        }

        let mut payload_map = serde_json::Map::with_capacity(2);
        payload_map.insert("kind".to_owned(), serde_json::Value::String(wire.kind));
        payload_map.insert("details".to_owned(), wire.details);

        let payload: ArcheErrorPayload =
            serde_json::from_value(serde_json::Value::Object(payload_map))
                .map_err(de::Error::custom)?;
        Ok(payload.into())
    }
}
