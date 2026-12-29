//! High-signal tests for built-in SI constants, STEM math built-ins, new/affine units, and `RuntimeValue` JSON round-trips.
//! Inputs: `.arc` programs and JSON payloads; outputs: assertions on SI values, dimensions, shadowing, and errors.

use arche_core::units::Dimension;
use arche_core::{parse_inputs, run_function, verify_source, DimExp, Rat, RunOutcome, RuntimeValue, Status};
use std::collections::BTreeMap;

fn run(source: &str, entry: &str, inputs: &[(&str, RuntimeValue)]) -> RunOutcome {
    let map: BTreeMap<_, _> = inputs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    run_function(source, entry, &map, &[])
}

#[test]
fn builtin_constants_si_identities_and_shadowing() {
    let src = "
fn speed_of_light_from_em() -> m/s {
    1 / sqrt(eps_0 * mu_0)
}
fn gas_const_diff() -> J/(mol*K) {
    R - k_B * N_A
}
fn hbar_diff() -> J*s {
    hbar - h / (2 * pi)
}
fn grav_accel_surface(m_earth: kg, r_earth: m) -> m/s^2 {
    G * m_earth / r_earth^2 - g_0
}
fn euler_log() -> 1 { ln(e) }
// Local variables and parameters must cleanly shadow constants like `c`, `R`, `h`, `e`, `G`.
fn shadow_constants(c: mol/m^3, R: Ohm, h: m) -> (mol/m^3, Ohm, m) {
    let e = 42;
    let G = e + 1;
    (c * (G - 42), R, h)
}
";
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let Some(RuntimeValue::Scalar(c_em)) = run(src, "speed_of_light_from_em", &[]).value else {
        panic!("expected scalar");
    };
    assert_eq!(c_em.dimension, Dimension::VELOCITY);
    assert!((c_em.value - 299_792_458.0).abs() < 1e-6);

    let Some(RuntimeValue::Scalar(r_diff)) = run(src, "gas_const_diff", &[]).value else {
        panic!("expected scalar");
    };
    assert!(r_diff.value.abs() < 1e-12);

    let Some(RuntimeValue::Scalar(h_diff)) = run(src, "hbar_diff", &[]).value else {
        panic!("expected scalar");
    };
    assert!(h_diff.value.abs() < 1e-48);

    let Some(RuntimeValue::Scalar(ln_e)) = run(src, "euler_log", &[]).value else {
        panic!("expected scalar");
    };
    assert!((ln_e.value - 1.0).abs() < 1e-15);

    let shadow = run(
        src,
        "shadow_constants",
        &[
            ("c", RuntimeValue::scalar(5.0, Dimension::AMOUNT / Dimension::VOLUME)),
            ("R", RuntimeValue::scalar(100.0, Dimension::new([2, 1, -3, -2, 0, 0, 0]))),
            ("h", RuntimeValue::scalar(2.0, Dimension::LENGTH)),
        ],
    );
    assert_eq!(shadow.diagnostics, []);
    assert!(shadow.value.is_some());
}

#[test]
fn stem_trig_log_rounding_minmax_and_aggregations() {
    let src = "
fn trig_suite(y: m, x: m) -> (1, 1, 1, 1, 1, 1) {
    (
        atan2(y, x),
        asin(0.5) + acos(0.5),
        atan(1),
        cosh(0) - sinh(0),
        log10(1000) + log2(8),
        floor(2.9) + ceil(2.1) + round(2.6),
    )
}
fn minmax_units(a: m, b: m) -> (m, m) {
    (min(a, b), max(a, b))
}
fn vec_agg(v: vec3<m>) -> (m, m^3) {
    (sum(v), prod(v))
}
";
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let out = run(
        src,
        "trig_suite",
        &[
            ("y", RuntimeValue::scalar(1.0, Dimension::LENGTH)),
            ("x", RuntimeValue::scalar(1.0, Dimension::LENGTH)),
        ],
    );
    let Some(RuntimeValue::Tuple(vals)) = out.value else { panic!("expected tuple") };
    let num = |rv: &RuntimeValue| match rv { RuntimeValue::Scalar(q) => q.value, _ => panic!() };
    assert!((num(&vals[0]) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    assert!((num(&vals[1]) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
    assert!((num(&vals[2]) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    assert!((num(&vals[3]) - 1.0).abs() < 1e-12);
    assert!((num(&vals[4]) - 6.0).abs() < 1e-12);
    assert!((num(&vals[5]) - 8.0).abs() < 1e-12);

    let mm = run(
        src,
        "minmax_units",
        &[
            ("a", RuntimeValue::scalar(3.0, Dimension::LENGTH)),
            ("b", RuntimeValue::scalar(1.5, Dimension::LENGTH)),
        ],
    );
    assert_eq!(
        mm.value,
        Some(RuntimeValue::Tuple(vec![
            RuntimeValue::scalar(1.5, Dimension::LENGTH),
            RuntimeValue::scalar(3.0, Dimension::LENGTH),
        ]))
    );

    let agg = run(src, "vec_agg", &[("v", RuntimeValue::vector(vec![2.0, 3.0, 4.0], Dimension::LENGTH))]);
    assert_eq!(
        agg.value,
        Some(RuntimeValue::Tuple(vec![
            RuntimeValue::scalar(9.0, Dimension::LENGTH),
            RuntimeValue::scalar(24.0, Dimension::VOLUME),
        ]))
    );

    // Boundary failure: `atan2(1 m, 1 s)` -> UnitMismatch E0002.
    assert_eq!(
        verify_source("fn bad(a: m, b: s) -> 1 { atan2(a, b) }").diagnostics[0].error.code(),
        "E0002"
    );
}

#[test]
fn new_units_and_affine_temperature_conversions() {
    let src = "
fn temp_checks() -> (K, K, K, K, bool, bool) {
    (
        0 degC,
        100 degC,
        32 degF,
        -40 degF,
        -40 degC == -40 degF,
        212 degF == 373.15 K,
    )
}
fn units_suite() -> (1, Pa, Pa, J, mol/m^3, s, s, Hz, 1) {
    (
        sin(90 deg),
        1 atm,
        760 mmHg,
        1 kcal,
        5 mM,
        1 day,
        1 yr,
        60 rpm,
        1 kbyte / (1 kbit),
    )
}
";
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let Some(RuntimeValue::Tuple(ts)) = run(src, "temp_checks", &[]).value else { panic!() };
    assert_eq!(ts[0], RuntimeValue::scalar(273.15, Dimension::TEMPERATURE));
    assert_eq!(ts[1], RuntimeValue::scalar(373.15, Dimension::TEMPERATURE));
    assert_eq!(ts[2], RuntimeValue::scalar(273.15, Dimension::TEMPERATURE));
    let val = |rv: &RuntimeValue| match rv { RuntimeValue::Scalar(q) => q.value, _ => panic!() };
    assert!((val(&ts[3]) - 233.15).abs() < 1e-12);
    assert_eq!(ts[4], RuntimeValue::Bool(true));
    assert_eq!(ts[5], RuntimeValue::Bool(true));

    let Some(RuntimeValue::Tuple(us)) = run(src, "units_suite", &[]).value else { panic!() };
    assert!((val(&us[0]) - 1.0).abs() < 1e-12);
    assert_eq!(val(&us[1]), 101_325.0);
    assert!((val(&us[2]) - 101_325.0).abs() < 0.02);
    assert_eq!(val(&us[3]), 4184.0);
    assert_eq!(val(&us[4]), 5.0);
    assert_eq!(val(&us[5]), 86_400.0);
    assert_eq!(val(&us[6]), 31_557_600.0);
    assert!((val(&us[7]) - 1.0).abs() < 1e-12);
    assert_eq!(val(&us[8]), 8.0);

    // Boundary failures: affine units cannot be combined with other units or powers.
    for bad in ["fn f() -> J/K { 1 J/degC }", "fn f() -> K^2 { 1 degC^2 }"] {
        assert_eq!(verify_source(bad).diagnostics[0].error.code(), "E0009", "{bad}");
    }
}

#[test]
fn runtime_value_json_roundtrip_all_variants() {
    let frac_dim = Dimension::from_rational([
        DimExp::new(3, 2).expect("valid"),
        DimExp::ZERO,
        DimExp::new(-1, 2).expect("valid"),
        DimExp::ZERO,
        DimExp::ZERO,
        DimExp::ZERO,
        DimExp::ZERO,
    ]);
    let mut fields = BTreeMap::new();
    fields.insert("x".to_owned(), RuntimeValue::Int(7));
    fields.insert("r".to_owned(), RuntimeValue::Rat(Rat::new(5, 3).expect("valid")));
    let samples = vec![
        ("i", RuntimeValue::Int(-42)),
        ("r", RuntimeValue::Rat(Rat::new(-7, 12).expect("valid"))),
        ("big_r", RuntimeValue::Rat(Rat::new(10_i128.pow(24) + 1, 3).expect("valid"))),
        ("c", RuntimeValue::complex(3.0, -4.0, Dimension::VELOCITY)),
        ("f", RuntimeValue::scalar(2.5, frac_dim)),
        ("t", RuntimeValue::Tuple(vec![RuntimeValue::Int(1), RuntimeValue::Bool(true)])),
        ("l", RuntimeValue::List(vec![RuntimeValue::Int(10), RuntimeValue::Int(20)])),
        ("s", RuntimeValue::Struct { name: "Pair".to_owned(), fields }),
        (
            "e",
            RuntimeValue::Enum {
                name: "Opt".to_owned(),
                variant: "Some".to_owned(),
                fields: vec![RuntimeValue::scalar(5.0, Dimension::LENGTH)],
            },
        ),
    ];
    let mut obj = serde_json::Map::new();
    for (k, v) in &samples {
        obj.insert((*k).to_owned(), serde_json::to_value(v).expect("serialize"));
    }
    let json = serde_json::to_string(&obj).expect("json");
    let decoded = parse_inputs(&json).expect("roundtrip parse");
    for (k, expected) in samples {
        assert_eq!(decoded.get(k), Some(&expected), "mismatch on `{k}`");
    }

    // Extra struct fields are rejected at the runtime boundary.
    let mut bad_fields = BTreeMap::new();
    bad_fields.insert("x".to_owned(), RuntimeValue::Int(1));
    bad_fields.insert("extra".to_owned(), RuntimeValue::Int(2));
    let bad_struct = run(
        "struct S { x: int } fn f(s: S) -> int { s.x }",
        "f",
        &[("s", RuntimeValue::Struct { name: "S".to_owned(), fields: bad_fields })],
    );
    assert_eq!(bad_struct.value, None);
    assert_eq!(bad_struct.diagnostics[0].error.code(), "E0014");

    // Affine JSON input conversion (`degC` and `degF` -> SI Kelvin).
    let temps = parse_inputs(r#"{"c": {"value": 25, "unit": "degC"}, "f": {"value": 32, "unit": "degF"}}"#)
        .expect("affine parse");
    assert_eq!(temps["c"], RuntimeValue::scalar(298.15, Dimension::TEMPERATURE));
    assert_eq!(temps["f"], RuntimeValue::scalar(273.15, Dimension::TEMPERATURE));
}
