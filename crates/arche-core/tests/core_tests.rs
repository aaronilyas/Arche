use arche_core::units::{
    ACCELERATION, DIMENSIONLESS, ENERGY, FORCE, LENGTH, MASS, METER, SECOND, TIME, VELOCITY,
};
use arche_core::{ArcheError, Dimension, ERROR_SCHEMA_VERSION};
use serde_json::Value;

#[test]
fn valid_unit_math() {
    const CONST_FORCE: Dimension = MASS.mul_const(LENGTH).div_const(TIME.pow_const(2));
    assert_eq!(CONST_FORCE, FORCE);
    assert_eq!(FORCE.exponents(), [1, 1, -2, 0, 0, 0, 0]);

    assert_eq!(METER / SECOND, VELOCITY);
    assert_eq!(VELOCITY * SECOND, METER);
    assert_eq!(MASS * ACCELERATION, FORCE);
    assert_eq!(FORCE * LENGTH, ENERGY);
    assert_eq!(METER / METER, DIMENSIONLESS);
    assert_eq!(METER.pow(0), DIMENSIONLESS);
    assert_eq!(METER.pow(3), Dimension::VOLUME);
    assert_eq!(METER + METER, Ok(METER));
    assert_eq!(SECOND - SECOND, Ok(SECOND));
}

#[test]
fn dimension_mismatch_rejection() {
    let add_err = (METER + SECOND).expect_err("adding meters and seconds must fail");
    assert_eq!(
        add_err,
        ArcheError::UnitMismatch {
            operation: "+".to_owned(),
            expected: METER,
            found: SECOND,
            distance: 2,
        }
    );

    let sub_err = (METER - SECOND).expect_err("subtracting seconds from meters must fail");
    assert_eq!(
        sub_err,
        ArcheError::UnitMismatch {
            operation: "-".to_owned(),
            expected: METER,
            found: SECOND,
            distance: 2,
        }
    );
}

#[test]
fn unit_mismatch_json_serialization() {
    let err = (METER + SECOND).expect_err("adding meters and seconds must fail");
    let json = err.to_json().expect("error must serialize to JSON");
    let parsed: Value = serde_json::from_str(&json).expect("output must be valid JSON");

    assert_eq!(parsed["schema_version"], ERROR_SCHEMA_VERSION);
    assert_eq!(parsed["kind"], "UnitMismatch");
    assert_eq!(parsed["details"]["operation"], "+");
    assert_eq!(
        parsed["details"]["expected"],
        serde_json::json!([1, 0, 0, 0, 0, 0, 0])
    );
    assert_eq!(
        parsed["details"]["found"],
        serde_json::json!([0, 0, 1, 0, 0, 0, 0])
    );
    assert_eq!(parsed["details"]["distance"], 2);

    let roundtrip: ArcheError =
        serde_json::from_str(&json).expect("error JSON must deserialize back");
    assert_eq!(roundtrip, err);
}

#[test]
fn all_error_variants_json_schema() {
    let variants = [
        ArcheError::SyntaxError {
            message: "unexpected token".to_owned(),
            span: Some((4, 9)),
        },
        ArcheError::UnitMismatch {
            operation: "+".to_owned(),
            expected: METER,
            found: SECOND,
            distance: 2,
        },
        ArcheError::TraitMissing {
            target: "Scalar".to_owned(),
            missing_trait: "Differentiable".to_owned(),
        },
        ArcheError::RegimeViolated {
            regime: "non_relativistic".to_owned(),
            reason: "v >= c".to_owned(),
            lhs_si: 3.5e8,
            rhs_si: 3.0e8,
            margin: 5.0e7 / 3.0e8,
        },
        ArcheError::DiagramPortMismatch {
            source_port: "out_force".to_owned(),
            target_port: "in_temp".to_owned(),
            reason: "incompatible dimensions".to_owned(),
            distance: Some(5),
        },
        ArcheError::OracleFailed {
            oracle: "sympy".to_owned(),
            message: "timeout".to_owned(),
        },
        ArcheError::UnresolvedName {
            name: "furlong".to_owned(),
            expected: "unit".to_owned(),
        },
        ArcheError::DuplicateDefinition {
            name: "HasDiffusion".to_owned(),
            category: "trait".to_owned(),
        },
        ArcheError::InvalidExpression {
            expression: "1 / 0".to_owned(),
            reason: "division by zero".to_owned(),
        },
        ArcheError::DiagramPortDangling {
            port: "R1.in".to_owned(),
            direction: "input".to_owned(),
        },
        ArcheError::IdealizationViolated {
            assumption: "c < 10 mol/m^3".to_owned(),
            reason: "dilute assumption exceeded".to_owned(),
            lhs_si: 25.0,
            rhs_si: 10.0,
            margin: 1.5,
        },
        ArcheError::ImportFailed {
            module: "physics::missing".to_owned(),
            reason: "file not found".to_owned(),
        },
        ArcheError::TypeMismatch {
            operation: "+".to_owned(),
            expected: "scalar".to_owned(),
            found: "vec3<L>".to_owned(),
        },
        ArcheError::RuntimeFailed {
            expression: "d / t".to_owned(),
            reason: "division by zero".to_owned(),
        },
    ];

    for err in variants {
        let json = err.to_json().expect("variant must serialize");
        let parsed: Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(parsed["schema_version"], ERROR_SCHEMA_VERSION);
        assert_eq!(parsed["code"], err.code());
        assert_eq!(parsed["kind"], err.kind());
        assert!(parsed["message"].as_str().is_some_and(|m| !m.is_empty()));
        let roundtrip: ArcheError = serde_json::from_str(&json).expect("variant must deserialize");
        assert_eq!(roundtrip, err);
    }
}

#[test]
fn dimension_display_and_checked_overflow() {
    assert_eq!(DIMENSIONLESS.to_string(), "1");
    assert_eq!(METER.to_string(), "L");
    assert_eq!(FORCE.to_string(), "L M T^-2");

    let max_len = Dimension::new([i8::MAX, 0, 0, 0, 0, 0, 0]);
    assert_eq!(max_len.checked_mul(METER), None);
    assert_eq!(max_len.checked_pow(2), None);
    let min_len = Dimension::new([i8::MIN, 0, 0, 0, 0, 0, 0]);
    assert_eq!(min_len.checked_div(METER), None);
}
