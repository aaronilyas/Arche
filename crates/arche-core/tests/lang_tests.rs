//! Tests of the executable language: tensor types with SI dimensions, function checking, and the runtime.
//! Inputs: `.arc` source `&str`s and `RuntimeValue`s; outputs: assertions on reports and `RunOutcome`s.

use arche_core::units::{Dimension, DIMENSIONLESS, ENERGY, LENGTH, MASS, TIME, VELOCITY};
use arche_core::{run_function, verify_source, ArcheError, RunOutcome, RuntimeValue, Status};
use std::collections::BTreeMap;

const MECHANICS: &str = "
fn kinetic_energy(m: kg, v: vec3<m/s>) -> J {
    let speed = norm(v);
    0.5 * m * speed^2
}
fn fall(h: m, g: m/s^2, dt: s, steps: 1) -> m {
    let mut y = h;
    let mut v = 0 m/s;
    for i in 0..steps {
        v = v - g * dt;
        y = y + v * dt;
        if y < 0 m { return 0 m; }
    }
    y
}
fn phase(t: K) -> 1 {
    if t < 273.15 K { 0 } else if t < 373.15 K { 1 } else { 2 }
}
fn in_plane(v: vec3<m/s>) -> bool { v.z == 0 m/s && !(v.x == 0 m/s || false) }
fn torque(r: vec3<m>, f: vec3<N>) -> vec3<N*m> { cross(r, f) }
fn mean_speed(d: m, t: s) -> m/s { d / t }
";

/// The error codes of a program that defines `expr` over quantities of several shapes.
fn codes(expr: &str) -> Vec<&'static str> {
    let source = format!(
        "field F {{ s: m; c: mol/m^3; v: vec3<m>; w: vec3<m>; p: vec2<m>; M: mat3<1>; b: bool; }}
system S : F {{ params: result = {expr}; }}"
    );
    let report = verify_source(&source);
    report.diagnostics.iter().map(|d| d.error.code()).collect()
}

fn run(source: &str, entry: &str, inputs: &[(&str, RuntimeValue)]) -> RunOutcome {
    let inputs: BTreeMap<_, _> = inputs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), value.clone()))
        .collect();
    run_function(source, entry, &inputs, &[])
}

fn scalar(value: f64, dimension: Dimension) -> RuntimeValue {
    RuntimeValue::scalar(value, dimension)
}

#[test]
fn shapes_and_dimensions_are_checked_together() {
    let valid = [
        "2 * v + w / 3 - [1 m, 20 cm, 0]",
        "dot(v, w) + s^2",
        "norm(cross(v, w)) - s * s",
        "M * v + v",
        "v.x + M[1][2] * p[1]",
        "b && s > 1 m || v.x != 0 m",
        "div(v) + dot(grad(s), grad(s))",
        "laplacian(v) + curl(curl(v))",
        "grad(c)",
        "if b { s } else { norm(v) }",
    ];
    for expr in valid {
        assert_eq!(codes(expr), [""; 0], "{expr}");
    }
    let invalid = [
        ("v + s", "E0013"),
        ("v + p", "E0013"),
        ("grad(s) + v / s + 1", "E0013"),
        ("dot(p, v)", "E0013"),
        ("cross(p, v)", "E0013"),
        ("norm(s)", "E0013"),
        ("[1 m, 2 s, 3 m]", "E0002"),
        ("dot(v, w) + s", "E0002"),
        ("cross(v, w) + v", "E0002"),
        ("v * w", "E0009"),
        ("p.z", "E0009"),
        ("div(s) + norm(v) / s", "E0013"),
        ("if s { 1 } else { 2 }", "E0013"),
        ("if b { v } else { s }", "E0013"),
        ("b + 1", "E0013"),
    ];
    for (expr, code) in invalid {
        assert_eq!(codes(expr), [code], "{expr}");
    }
}

#[test]
fn functions_are_checked_like_equations() {
    assert_eq!(verify_source(MECHANICS).status, Status::Verified);
    let cases = [
        ("0.5 * m * speed^2", "m * speed", "E0002"),
        ("{ d / t }", "{ let x: m = t; d / t }", "E0002"),
        ("let speed = norm(v)", "let speed = v", "E0013"),
        ("let mut y = h", "let y = h", "E0009"),
        ("y = y + v * dt", "y = y + v", "E0002"),
        ("return 0 m", "return false", "E0013"),
        ("{ 1 } else { 2 }", "{ 1 } else { true }", "E0013"),
        ("{ d / t }", "{ let d = mean_speed(d, t); d }", "E0009"),
        ("{ d / t }", "{ fall(d, 1 m/s, t, 10) / t }", "E0002"),
        ("{ d / t }", "{ if d > 0 m { return d / t; } }", "E0009"),
        ("0..steps", "0..1e12", "E0009"),
        ("{ cross(r, f) }", "{ cross(r) }", "E0009"),
    ];
    for (original, faulty, code) in cases {
        let source = MECHANICS.replacen(original, faulty, 1);
        assert_ne!(source, MECHANICS, "{original}");
        let report = verify_source(&source);
        let found: Vec<_> = report.diagnostics.iter().map(|d| d.error.code()).collect();
        assert_eq!(found, [code], "{faulty}: {:#?}", report.diagnostics);
    }
}

#[test]
fn functions_run_to_exact_values_and_dimensions() {
    let v = RuntimeValue::vector(vec![3.0, 4.0, 0.0], VELOCITY);
    let outcome = run(
        MECHANICS,
        "kinetic_energy",
        &[("m", scalar(2.0, MASS)), ("v", v.clone())],
    );
    assert_eq!(outcome.diagnostics, []);
    assert_eq!(outcome.value, Some(scalar(25.0, ENERGY)));
    let outcome = run(MECHANICS, "in_plane", &[("v", v)]);
    assert_eq!(outcome.value, Some(RuntimeValue::Bool(true)));

    let force = Dimension::FORCE;
    let r = RuntimeValue::vector(vec![1.0, 0.0, 0.0], LENGTH);
    let f = RuntimeValue::vector(vec![0.0, 5.0, 0.0], force);
    let outcome = run(MECHANICS, "torque", &[("r", r), ("f", f)]);
    let expected = RuntimeValue::vector(vec![0.0, 0.0, 5.0], ENERGY);
    assert_eq!(outcome.value, Some(expected));

    // Semi-implicit Euler steps, computed the same way here.
    let fall = |steps: u32| {
        let g = scalar(10.0, Dimension::ACCELERATION);
        let inputs = [
            ("h", scalar(5.0, LENGTH)),
            ("g", g),
            ("dt", scalar(0.125, TIME)),
            ("steps", scalar(f64::from(steps), DIMENSIONLESS)),
        ];
        run(MECHANICS, "fall", &inputs).value
    };
    assert_eq!(
        fall(4),
        Some(scalar(5.0 - 10.0 * 0.125 * 0.125 * 10.0, LENGTH))
    );
    assert_eq!(fall(1000), Some(scalar(0.0, LENGTH)));

    for (kelvin, phase) in [(200.0, 0.0), (300.0, 1.0), (400.0, 2.0)] {
        let t = scalar(kelvin, Dimension::TEMPERATURE);
        let outcome = run(MECHANICS, "phase", &[("t", t)]);
        assert_eq!(outcome.value, Some(scalar(phase, DIMENSIONLESS)));
    }
}

#[test]
fn faulty_runs_give_diagnostics_instead_of_values() {
    let speed = |d: RuntimeValue, t: RuntimeValue| {
        let outcome = run(MECHANICS, "mean_speed", &[("d", d), ("t", t)]);
        assert_eq!(outcome.value, None);
        let [diagnostic] = outcome.diagnostics.as_slice() else {
            panic!("expected one error, got {:#?}", outcome.diagnostics);
        };
        (diagnostic.error.clone(), diagnostic.span.slice(MECHANICS))
    };
    let (error, at) = speed(scalar(1.0, LENGTH), scalar(0.0, TIME));
    assert_eq!((error.code(), at), ("E0014", "d / t"));
    assert!(error.to_string().contains("division by zero"));
    let (error, at) = speed(scalar(1.0, MASS), scalar(1.0, TIME));
    assert_eq!((error.code(), at), ("E0002", "d"));
    let (error, _) = speed(RuntimeValue::vector(vec![1.0], LENGTH), scalar(1.0, TIME));
    assert!(matches!(error, ArcheError::TypeMismatch { .. }));

    // The bounds are only known at run time, but neither loops nor chains of calls run away.
    let endless =
        "fn f(n: 1) -> 1 { let mut x = 0; for i in 0..n { for j in 0..n { x = x + 1; } } x }";
    let outcome = run(endless, "f", &[("n", scalar(4000.0, DIMENSIONLESS))]);
    assert!(outcome.diagnostics[0].to_string().contains("steps"));
    let mut deep = "fn f0(x: 1) -> 1 { x }".to_owned();
    for i in 1..2000 {
        deep += &format!("\nfn f{i}(x: 1) -> 1 {{ -(1 + f{}(x)) }}", i - 1);
    }
    let outcome = run(&deep, "f1999", &[("x", scalar(1.0, DIMENSIONLESS))]);
    assert!(outcome.diagnostics[0].to_string().contains("nested"));
}

#[test]
fn systems_reduce_functions_and_vectors_to_scalar_relations() {
    let source = "
fn drag(k: kg/s, v: vec3<m/s>) -> vec3<N> { -k * v }
fn mobility(t: K) -> 1 { if t > 300 K { 2 } else { 1 } }
fn is_slow(v: vec3<m/s>) -> bool { norm(v) < 1 km/s }
field Body { k: kg/s; T: K; v: vec3<m/s>; F: vec3<N>;
    regime: is_slow(v); regime: k > 0 || T > 0; regime: mobility(T) > 0; }
system Known : Body { params: k = 1 kg/s, T = 400 K, v = [3 m/s, 0, 4 m/s]; eq: F = drag(k, v); }
system Fast : Body { params: k = 1 kg/s, T = 400 K, v = [3 km/s, 0, 4 m/s]; }
system Open : Body { params: k = 1 kg/s, v = [3 m/s, 0, 4 m/s]; }";
    let report = verify_source(source);
    let [violation] = report.diagnostics.as_slice() else {
        panic!("expected one error, got {:#?}", report.diagnostics);
    };
    assert_eq!(violation.error.code(), "E0004");
    assert!(violation
        .error
        .to_string()
        .ends_with("`is_slow(v)` is false"));

    let known = &report.system_equations[0];
    assert_eq!(known.bindings["v.z"].value, 4.0);
    assert_eq!(known.relations.len(), 3);
    let relation = serde_json::to_value(&known.relations[2]).expect("relations serialize");
    let expected = serde_json::json!({
        "lhs": [{"Quantity": "F.z"}],
        "op": "Eq",
        "rhs": [{"Quantity": "k"}, "Neg", {"Quantity": "v.z"}, "Mul"],
    });
    assert_eq!(relation, expected);

    // A branch on an unknown stays open, as a quantity about which nothing is assumed.
    let [obligation] = report.obligations.as_slice() else {
        panic!("expected one obligation, got {:#?}", report.obligations);
    };
    assert_eq!(obligation.system, "Open");
    assert_eq!(obligation.unknowns, ["mobility(T)"]);
    let open = &report.system_equations[2];
    assert_eq!(open.symbolic["mobility(T)"], Some(DIMENSIONLESS));
}

#[test]
fn static_semantics_and_parser_regressions() {
    // Geometry::of_function sees vector-taking callees so `grad(s)` is 3D.
    let spatial = "fn take_vec(v: vec3<1>) -> 1 { norm(v) }\nfn caller(s: m) -> 1 { take_vec(grad(s)) }";
    assert_eq!(verify_source(spatial).status, Status::Verified);

    // Non-recursive bridge between two cycles must NOT be flagged as recursive.
    let bridge = "fn a(x: 1) -> 1 { a(x) + bridge(x) }\nfn bridge(x: 1) -> 1 { b(x) }\nfn b(x: 1) -> 1 { b(x) }";
    let report = verify_source(bridge);
    let flagged: Vec<_> = report.diagnostics.iter().map(|d| d.span.slice(bridge)).collect();
    assert_eq!(flagged, ["a", "b"]);

    // `==` binds looser than `<`: `a < b == true` and `a < b == c < d`.
    let prec = "fn cmp(a: m, b: m, c: m, d: m) -> bool { (a < b == true) && (a < b == c < d) }
                field F { a: m; b: m; regime: a < b == true; }
                system S : F { params: a = 1 m, b = 2 m; }";
    assert_eq!(verify_source(prec).status, Status::Verified);
    let inputs = [("a", scalar(1.0, LENGTH)), ("b", scalar(2.0, LENGTH)), ("c", scalar(3.0, LENGTH)), ("d", scalar(4.0, LENGTH))];
    assert_eq!(run(prec, "cmp", &inputs).value, Some(RuntimeValue::Bool(true)));

    // Runtime comparisons are exact IEEE-754 (no 1e-12 fuzzy equality).
    let exact = "fn leq(a: m/s, b: m/s) -> bool { a <= b }";
    let out = run(exact, "leq", &[("a", scalar(299_792_458.000_2, VELOCITY)), ("b", scalar(299_792_458.0, VELOCITY))]);
    assert_eq!(out.value, Some(RuntimeValue::Bool(false)));

    // Negative literal bounds in indexing and `for` ranges are caught statically.
    assert_eq!(codes("v[-1]"), ["E0009"]);
    for bad_loop in ["fn f() -> 1 { for i in -1.5..2 {} 0 }", "fn f() -> 1 { for i in -1e12..0 {} 0 }"] {
        let rep = verify_source(bad_loop);
        assert_eq!((rep.status, rep.diagnostics[0].error.code()), (Status::Rejected, "E0009"));
    }
}
