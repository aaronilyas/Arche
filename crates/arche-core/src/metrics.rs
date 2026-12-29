//! Quantitative severity scoring and per-category metric aggregation for compiler diagnostics.
//! Inputs: `&ArcheError` and `&[Diagnostic]`; outputs: `f64` severity and `ErrorMetrics` summary.

use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use serde::{Deserialize, Serialize};

/// Aggregate diagnostic count and summed severity for one error category.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct CategoryMetric {
    pub count: usize,
    pub severity: f64,
}

/// Quantitative summary of all diagnostics attached to a [`crate::VerificationReport`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ErrorMetrics {
    pub total_severity: f64,
    pub syntax: CategoryMetric,
    pub dimension: CategoryMetric,
    pub regime: CategoryMetric,
    pub idealization: CategoryMetric,
    pub diagram: CategoryMetric,
    pub name: CategoryMetric,
    pub expression: CategoryMetric,
    #[serde(default)]
    pub stoichiometry: CategoryMetric,
    #[serde(default)]
    pub spec_contract: CategoryMetric,
    #[serde(default)]
    pub derive: CategoryMetric,
}

impl CategoryMetric {
    fn add(&mut self, severity: f64) {
        self.count += 1;
        self.severity += severity;
    }
}

impl ErrorMetrics {
    /// Aggregates per-category counts and severities across `diagnostics`.
    pub fn from_diagnostics(diagnostics: &[Diagnostic]) -> Self {
        let mut metrics = Self::default();
        for diagnostic in diagnostics {
            let severity = sanitize_severity(diagnostic.severity);
            metrics.total_severity += severity;
            match &diagnostic.error {
                ArcheError::SyntaxError { .. } => metrics.syntax.add(severity),
                ArcheError::UnitMismatch { .. } | ArcheError::TypeMismatch { .. } => {
                    metrics.dimension.add(severity);
                }
                ArcheError::RegimeViolated { .. }
                | ArcheError::OracleFailed { .. }
                | ArcheError::DetailedBalanceViolated { .. } => {
                    metrics.regime.add(severity);
                }
                ArcheError::IdealizationViolated { .. } => metrics.idealization.add(severity),
                ArcheError::DiagramPortMismatch { .. } | ArcheError::DiagramPortDangling { .. } => {
                    metrics.diagram.add(severity);
                }
                ArcheError::TraitMissing { .. }
                | ArcheError::ImportFailed { .. }
                | ArcheError::UnresolvedName { .. }
                | ArcheError::DuplicateDefinition { .. } => metrics.name.add(severity),
                ArcheError::InvalidExpression { .. } | ArcheError::RuntimeFailed { .. } => {
                    metrics.expression.add(severity);
                }
                ArcheError::StoichiometryViolated { .. } => metrics.stoichiometry.add(severity),
                ArcheError::SpecContractViolated { .. } => metrics.spec_contract.add(severity),
                ArcheError::DeriveStepFailed { .. } => metrics.derive.add(severity),
            }
        }
        metrics
    }
}

/// Computes a finite, strictly positive, monotonic severity magnitude for a single error.
///
/// Dimensional errors scale smoothly with `distance`; regime and idealization violations scale
/// smoothly with `margin`, with modeling idealizations weighted softer than hard physical regimes.
pub fn error_severity(error: &ArcheError) -> f64 {
    match error {
        ArcheError::SyntaxError { .. } => 1.0,
        ArcheError::UnitMismatch { distance, .. } => distance_severity(*distance),
        ArcheError::RegimeViolated { margin, .. }
        | ArcheError::DetailedBalanceViolated { margin, .. } => margin_severity(*margin, 1.0),
        ArcheError::StoichiometryViolated { imbalance, .. } => margin_severity(*imbalance, 1.0),
        ArcheError::IdealizationViolated { margin, .. } => margin_severity(*margin, 0.5),
        ArcheError::DiagramPortMismatch {
            distance: Some(distance),
            ..
        } => distance_severity(*distance),
        ArcheError::DiagramPortMismatch { distance: None, .. } => 1.0,
        ArcheError::DiagramPortDangling { .. } | ArcheError::DuplicateDefinition { .. } => 0.75,
        ArcheError::TraitMissing { .. }
        | ArcheError::UnresolvedName { .. }
        | ArcheError::InvalidExpression { .. }
        | ArcheError::OracleFailed { .. }
        | ArcheError::ImportFailed { .. }
        | ArcheError::RuntimeFailed { .. } => 1.0,
        // As severe as the smallest dimensional error: no smaller change can repair it.
        ArcheError::TypeMismatch { .. } => distance_severity(1),
        ArcheError::SpecContractViolated { .. } => 1.5,
        ArcheError::DeriveStepFailed { .. } => 1.25,
    }
}

fn distance_severity(distance: u16) -> f64 {
    1.0 + f64::from(distance).ln_1p()
}

fn margin_severity(margin: f64, scale: f64) -> f64 {
    let clean = if margin.is_finite() {
        margin.max(0.0)
    } else {
        f64::MAX
    };
    scale * (1.0 + clean.ln_1p())
}

fn sanitize_severity(severity: f64) -> f64 {
    if severity.is_finite() && severity > 0.0 {
        severity
    } else {
        0.0
    }
}
