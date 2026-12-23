//! High-signal tests for quantitative error magnitudes, `assume:` idealizations, and `ErrorMetrics`.
//! Inputs: `.arc` programs and `Dimension`s; outputs: assertions on distances, margins, severities, and JSON.

use arche_core::units::{Dimension, ENERGY, FORCE, LENGTH, MASS, TIME, VELOCITY};
use arche_core::{verify_source, ArcheError, ConstraintKind, Status, VerificationReport};

#[test]
fn dimension_l1_distance_invariants() {
    assert_eq!(LENGTH.l1_distance(LENGTH), 0);
    assert_eq!(LENGTH.l1_distance(TIME), 2);
    assert_eq!(TIME.l1_distance(LENGTH), 2);
    assert_eq!(FORCE.l1_distance(ENERGY), 1);
    assert_eq!(VELOCITY.l1_distance(MASS), 3);

    // Extreme exponents must not overflow u16.
    let lo = Dimension::new([i8::MIN; 7]);
    let hi = Dimension::new([i8::MAX; 7]);
    assert_eq!(lo.l1_distance(hi), 7 * 255);
}

#[test]
fn regime_violation_reports_numeric_margin_and_monotonic_severity() {
    let make = |val: &str| {
        format!(
            "field Channel {{ L: m; regime: L > 10 nm; }}
             system Pipe : Channel {{ params: L = {val}; }}"
        )
    };
    let boundary = verify_source(&make("10 nm"));
    let mild = verify_source(&make("8 nm"));
    let severe = verify_source(&make("1 nm"));

    let margin_of = |r: &VerificationReport| match &r.diagnostics[0].error {
        ArcheError::RegimeViolated {
            lhs_si,
            rhs_si,
            margin,
            ..
        } => (*lhs_si, *rhs_si, *margin),
        other => panic!("expected RegimeViolated, got {other:?}"),
    };

    let (_, _, m_bound) = margin_of(&boundary);
    let (lhs_mild, rhs_mild, m_mild) = margin_of(&mild);
    let (_, _, m_severe) = margin_of(&severe);

    assert_eq!(m_bound, 0.0);
    assert!((lhs_mild - 8e-9).abs() < 1e-18);
    assert!((rhs_mild - 1e-8).abs() < 1e-18);
    assert!((m_mild - 0.2).abs() < 1e-9);
    assert!((m_severe - 0.9).abs() < 1e-9);

    assert!(boundary.diagnostics[0].severity > 0.0);
    assert!(boundary.diagnostics[0].severity < mild.diagnostics[0].severity);
    assert!(mild.diagnostics[0].severity < severe.diagnostics[0].severity);
    assert_eq!(
        severe.metrics.total_severity,
        severe.metrics.regime.severity
    );
    assert_eq!(severe.metrics.regime.count, 1);
}

#[test]
fn idealization_clauses_distinguished_from_hard_regimes() {
    let source = "
        field DiluteSolution {
            T: K;
            c: mol/m^3;
            regime: T > 0 K;
            assume: c < 10 mol/m^3;
        }
        system Concentrated : DiluteSolution {
            params: T = 300 K, c = 25 mol/m^3;
        }
    ";
    let report = verify_source(source);
    assert_eq!(report.status, Status::Rejected);
    assert_eq!(report.diagnostics.len(), 1);
    let diag = &report.diagnostics[0];
    assert_eq!(diag.error.code(), "E0011");
    let ArcheError::IdealizationViolated {
        assumption,
        lhs_si,
        rhs_si,
        margin,
        ..
    } = &diag.error
    else {
        panic!("expected IdealizationViolated, got {:?}", diag.error);
    };
    assert_eq!(assumption, "c < 10 mol/m^3");
    assert_eq!((*lhs_si, *rhs_si), (25.0, 10.0));
    assert!((*margin - 0.6).abs() < 1e-9);
    assert_eq!(report.metrics.idealization.count, 1);
    assert_eq!(report.metrics.regime.count, 0);

    // Same numerical margin as a hard regime must carry strictly higher severity than an idealization.
    let hard = verify_source(&source.replace("assume:", "regime:"));
    assert_eq!(hard.diagnostics[0].error.code(), "E0004");
    assert!(hard.diagnostics[0].severity > diag.severity);

    // Symbolic `assume:` emits an obligation tagged as Assumption.
    let symbolic = verify_source(&source.replace("c = 25 mol/m^3", "c: mol/m^3"));
    assert_eq!(symbolic.status, Status::Conditional);
    assert_eq!(symbolic.obligations.len(), 1);
    assert_eq!(symbolic.obligations[0].kind, ConstraintKind::Assumption);
}

#[test]
fn error_metrics_aggregate_and_roundtrip_json() {
    let source = "
        field Mix {
            x: m;
            t: s;
            regime: x > 10 m;
            assume: t < 1 s;
        }
        system Bad : Mix {
            params: x = 1 m, t = 5 s;
            eq: x = t;
        }
    ";
    let report = verify_source(source);
    assert_eq!(report.status, Status::Rejected);
    assert_eq!(report.metrics.dimension.count, 1);
    assert_eq!(report.metrics.regime.count, 1);
    assert_eq!(report.metrics.idealization.count, 1);
    let sum = report.metrics.dimension.severity
        + report.metrics.regime.severity
        + report.metrics.idealization.severity;
    assert!((report.metrics.total_severity - sum).abs() < 1e-12);

    let json = serde_json::to_string(&report).expect("report serializes");
    let decoded: VerificationReport = serde_json::from_str(&json).expect("report deserializes");
    assert_eq!(decoded.status, report.status);
    assert_eq!(decoded.diagnostics.len(), report.diagnostics.len());
    for (a, b) in decoded.diagnostics.iter().zip(&report.diagnostics) {
        assert_eq!(a.error, b.error);
        assert_eq!(a.span, b.span);
        assert!((a.severity - b.severity).abs() < 1e-12);
    }
    assert_eq!(decoded.metrics.dimension.count, report.metrics.dimension.count);
    assert_eq!(decoded.metrics.regime.count, report.metrics.regime.count);
    assert_eq!(
        decoded.metrics.idealization.count,
        report.metrics.idealization.count
    );
    assert!((decoded.metrics.total_severity - report.metrics.total_severity).abs() < 1e-12);
}

#[test]
fn violation_margin_is_symmetric_and_scale_aware() {
    let left = verify_source(
        "field F { L: m; regime: L > 0 m; } system S : F { params: L = -5 m; }",
    );
    let right = verify_source(
        "field F { L: m; regime: 0 m < L; } system S : F { params: L = -5 m; }",
    );
    let margin = |r: &VerificationReport| match r.diagnostics[0].error {
        ArcheError::RegimeViolated { margin, .. } => margin,
        ref other => panic!("expected RegimeViolated, got {other:?}"),
    };
    assert_eq!(margin(&left), margin(&right));
    assert!((margin(&left) - 1.0).abs() < 1e-12);

    // Micro/eV-scale violations must retain their true relative magnitude.
    let ev = verify_source(
        "field Q { E: J; regime: E < 1 eV; } system S : Q { params: E = 2 eV; }",
    );
    assert!((margin(&ev) - 0.5).abs() < 1e-9);
}
