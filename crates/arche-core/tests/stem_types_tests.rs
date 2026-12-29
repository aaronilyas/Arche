//! High-signal tests for `int`, exact `rat`, `complex<U>`, tuples, `struct`, `enum`, `match`, `List<T>`, rational dims, and `while` fuel limits.
//! Inputs: `.arc` programs and `RuntimeValue`s; outputs: assertions on verification diagnostics and execution outcomes.

use arche_core::units::{Dimension, LENGTH};
use arche_core::{
    run_function, run_function_with_fuel, verify_source, DimExp, Rat, RunOutcome, RuntimeValue,
    Status,
};
use std::collections::BTreeMap;

fn run(source: &str, entry: &str, inputs: &[(&str, RuntimeValue)]) -> RunOutcome {
    let map: BTreeMap<_, _> = inputs.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
    run_function(source, entry, &map, &[])
}

#[test]
fn int_and_exact_rational_arithmetic_and_overflow() {
    let src = "
fn harmonic(n: int) -> rat {
    let mut acc: rat = rat(0, 1);
    let mut i: int = 1;
    while i <= n { acc += rat(1, i); i += 1; }
    acc
}
fn rat_ops(a: rat, b: rat) -> (int, int, int, int, int) {
    let s = a + b;
    (numer(s), denom(s), floor(s), ceil(s), round(s))
}
fn int_extremes() -> (int, int, bool, int) {
    let mut n: int = 9223372036854775807;
    let lo: int = -9223372036854775808;
    let eq = 9223372036854775807 == n && n != 9223372036854775806;
    n *= 0;
    (lo, 9223372036854775806 + 1, eq, n)
}
fn overflow_add(a: int, b: int) -> int { a + b }
fn div_zero_rat(n: int) -> rat { rat(1, n) }
";
    assert_eq!(verify_source(src).status, Status::Verified);
    let out = run(src, "harmonic", &[("n", RuntimeValue::Int(4))]);
    assert_eq!(out.value, Some(RuntimeValue::Rat(Rat::new(25, 12).expect("valid"))));

    let a = RuntimeValue::Rat(Rat::new(1, 3).expect("valid"));
    let b = RuntimeValue::Rat(Rat::new(1, 6).expect("valid"));
    assert_eq!(
        run(src, "rat_ops", &[("a", a), ("b", b)]).value,
        Some(RuntimeValue::Tuple(vec![1, 2, 0, 1, 1].into_iter().map(RuntimeValue::Int).collect()))
    );
    assert_eq!(
        run(src, "int_extremes", &[]).value,
        Some(RuntimeValue::Tuple(vec![
            RuntimeValue::Int(i64::MIN),
            RuntimeValue::Int(i64::MAX),
            RuntimeValue::Bool(true),
            RuntimeValue::Int(0),
        ]))
    );

    let ov = run(src, "overflow_add", &[("a", RuntimeValue::Int(i64::MAX)), ("b", RuntimeValue::Int(1))]);
    assert!(ov.value.is_none() && ov.diagnostics[0].error.to_string().contains("overflow"));
    let dz = run(src, "div_zero_rat", &[("n", RuntimeValue::Int(0))]);
    assert!(dz.value.is_none() && dz.diagnostics[0].error.to_string().contains("zero"));
}

#[test]
fn complex_numbers_with_si_units_and_projections() {
    let src = "
fn impedance(r: Ohm, omega: 1/s, l: H) -> complex<Ohm> { complex(r, omega * l) }
fn current_mag(v: complex<V>, z: complex<Ohm>) -> A { let i: complex<A> = v / z; abs(i) }
fn power_parts(v: complex<V>, i: complex<A>) -> (W, W) {
    let s: complex<W> = v * conj(i);
    (re(s), im(s))
}
fn euler_and_funcs() -> (complex<1>, bool, complex<1>, complex<1>) {
    let z = complex(1, 0);
    (exp(complex(0, pi)) + 1, z == 1, log10(complex(100, 0)), asin(complex(0.5, 0)) + acos(complex(0.5, 0)))
}
";
    assert_eq!(verify_source(src).status, Status::Verified);
    let ohm = Dimension::new([2, 1, -3, -2, 0, 0, 0]);
    let volt = Dimension::new([2, 1, -3, -1, 0, 0, 0]);
    let henry = Dimension::new([2, 1, -2, -2, 0, 0, 0]);

    let z_out = run(
        src,
        "impedance",
        &[
            ("r", RuntimeValue::scalar(3.0, ohm)),
            ("omega", RuntimeValue::scalar(2.0, Dimension::FREQUENCY)),
            ("l", RuntimeValue::scalar(2.0, henry)),
        ],
    );
    assert_eq!(z_out.value, Some(RuntimeValue::complex(3.0, 4.0, ohm)));

    let v = RuntimeValue::complex(10.0, 0.0, volt);
    let Some(RuntimeValue::Scalar(q)) =
        run(src, "current_mag", &[("v", v.clone()), ("z", RuntimeValue::complex(3.0, 4.0, ohm))]).value
    else { panic!("expected scalar") };
    assert_eq!(q.dimension, Dimension::CURRENT);
    assert!((q.value - 2.0).abs() < 1e-12);

    let Some(RuntimeValue::Tuple(parts)) = run(
        src,
        "power_parts",
        &[("v", v), ("i", RuntimeValue::complex(1.2, -1.6, Dimension::CURRENT))],
    ).value else { panic!("expected tuple") };
    assert_eq!(parts[0], RuntimeValue::scalar(12.0, Dimension::POWER));
    assert_eq!(parts[1], RuntimeValue::scalar(16.0, Dimension::POWER));

    let Some(RuntimeValue::Tuple(ef)) = run(src, "euler_and_funcs", &[]).value else { panic!() };
    let RuntimeValue::Complex { re, im, dimension } = ef[0] else { panic!() };
    assert_eq!(dimension, Dimension::DIMENSIONLESS);
    assert!(re.abs() < 1e-12 && im.abs() < 1e-12);
    assert_eq!(ef[1], RuntimeValue::Bool(true));
    let RuntimeValue::Complex { re: lre, im: lim, .. } = ef[2] else { panic!() };
    assert!((lre - 2.0).abs() < 1e-12 && lim.abs() < 1e-12);
    let RuntimeValue::Complex { re: are, im: aim, .. } = ef[3] else { panic!() };
    assert!((are - std::f64::consts::FRAC_PI_2).abs() < 1e-12 && aim.abs() < 1e-12);

    // Boundary failures: unit mismatch on `+` and `^`, affine unit in `complex<degC>`.
    assert_eq!(verify_source("fn b(v: complex<V>, i: complex<A>) -> complex<V> { v + i }").diagnostics[0].error.code(), "E0002");
    assert_eq!(verify_source("fn b(a: complex<1>, e: complex<m>) -> complex<1> { a ^ e }").diagnostics[0].error.code(), "E0002");
    assert_eq!(verify_source("fn b(z: complex<degC>) -> complex<K> { z }").diagnostics[0].error.code(), "E0009");
}

#[test]
fn tuples_structs_enums_match_and_dynamic_lists() {
    let src = "
struct Body { mass: kg, speed: m/s }
enum Regime { AtRest, Moving(m/s) }
fn classify(b: Body) -> Regime {
    if b.speed == 0 m/s { Regime::AtRest } else { Regime::Moving(b.speed) }
}
fn describe_ke(b: Body) -> J {
    match classify(b) {
        Regime::AtRest => 0 J,
        Regime::Moving(v) => 0.5 * b.mass * v^2,
    }
}
fn list_pipeline(n: int) -> (int, int, int, int) {
    let mut xs: List<int> = [];
    xs = [1, 2];
    xs = [];
    for k in 1..(n + 1) { xs.push(k); }
    xs[0] = 10;
    let mut count: int = 0;
    for x in xs { count += 1; }
    (len(xs), sum(xs), prod(xs), count)
}
fn empty_rat_list_ops() -> (int, int, int) {
    let mut rs: List<rat> = [];
    let s0 = sum(rs);
    rs.push(1);
    rs.push(rat(1, 2));
    let s1 = sum(rs);
    (numer(s0), numer(s1), denom(s1))
}
fn match_int(k: int) -> int {
    match k { 0 => 100, -1 => 200, other => other * 3 }
}
";
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let mut fields = BTreeMap::new();
    fields.insert("mass".to_owned(), RuntimeValue::scalar(2.0, Dimension::MASS));
    fields.insert("speed".to_owned(), RuntimeValue::scalar(3.0, Dimension::VELOCITY));
    let body = RuntimeValue::Struct { name: "Body".to_owned(), fields };
    assert_eq!(run(src, "describe_ke", &[("b", body)]).value, Some(RuntimeValue::scalar(9.0, Dimension::ENERGY)));
    assert_eq!(
        run(src, "list_pipeline", &[("n", RuntimeValue::Int(4))]).value,
        Some(RuntimeValue::Tuple(vec![4, 19, 240, 4].into_iter().map(RuntimeValue::Int).collect()))
    );
    assert_eq!(
        run(src, "empty_rat_list_ops", &[]).value,
        Some(RuntimeValue::Tuple(vec![0, 3, 2].into_iter().map(RuntimeValue::Int).collect()))
    );
    assert_eq!(run(src, "match_int", &[("k", RuntimeValue::Int(-1))]).value, Some(RuntimeValue::Int(200)));
    assert_eq!(run(src, "match_int", &[("k", RuntimeValue::Int(7))]).value, Some(RuntimeValue::Int(21)));

    // Boundary failures: non-exhaustive match, immutable push, untyped tuple `[]`, pure enum cycle.
    for bad in [
        "enum E { A, B } fn f(e: E) -> int { match e { E::A => 1 } }",
        "fn f() -> int { let xs: List<int> = []; xs.push(1); len(xs) }",
        "fn f() -> int { let (a, b) = ([], 1); len(a) }",
        "enum Loop { Wrap(Loop) } fn f() -> int { 1 }",
    ] {
        assert_eq!(verify_source(bad).diagnostics[0].error.code(), "E0009", "{bad}");
    }
}

#[test]
fn rational_dimensions_sqrt_and_general_pow() {
    let src = "
fn kepler_period_scale(a: m) -> m^(3/2) { a^(3/2) }
fn sqrt_odd_dim(x: m) -> m^(1/2) { sqrt(x) }
fn recover_length(x: m) -> m { let half = sqrt(x); half * half }
fn dyn_pow(base: 1, exp: 1) -> 1 { pow(base, exp) }
fn unit_pow_call(a: m) -> m^(3/2) { pow(a, 3/2) }
fn rat_exp_pow(x: 1, r: rat) -> 1 { pow(x, r) }
";
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let l_3_2 = Dimension::from_rational([
        DimExp::new(3, 2).expect("valid"),
        DimExp::ZERO, DimExp::ZERO, DimExp::ZERO, DimExp::ZERO, DimExp::ZERO, DimExp::ZERO,
    ]);
    assert_eq!(l_3_2.to_string(), "L^(3/2)");
    assert_eq!(run(src, "kepler_period_scale", &[("a", RuntimeValue::scalar(4.0, LENGTH))]).value, Some(RuntimeValue::scalar(8.0, l_3_2)));
    assert_eq!(run(src, "unit_pow_call", &[("a", RuntimeValue::scalar(4.0, LENGTH))]).value, Some(RuntimeValue::scalar(8.0, l_3_2)));
    assert_eq!(run(src, "recover_length", &[("x", RuntimeValue::scalar(9.0, LENGTH))]).value, Some(RuntimeValue::scalar(9.0, LENGTH)));
    let Some(RuntimeValue::Scalar(q)) = run(
        src,
        "dyn_pow",
        &[("base", RuntimeValue::scalar(2.0, Dimension::DIMENSIONLESS)), ("exp", RuntimeValue::scalar(3.5, Dimension::DIMENSIONLESS))],
    ).value else { panic!("expected scalar") };
    assert!((q.value - 2.0_f64.powf(3.5)).abs() < 1e-12);
    let Some(RuntimeValue::Scalar(rq)) = run(
        src,
        "rat_exp_pow",
        &[("x", RuntimeValue::scalar(4.0, Dimension::DIMENSIONLESS)), ("r", RuntimeValue::Rat(Rat::new(3, 2).expect("valid")))],
    ).value else { panic!("expected scalar") };
    assert!((rq.value - 8.0).abs() < 1e-12);

    // Boundary failure: runtime variable exponent on a dimensioned base is rejected statically.
    assert_eq!(verify_source("fn bad(x: m, p: 1) -> m { pow(x, p) }").diagnostics[0].error.code(), "E0009");
}

#[test]
fn while_loops_fuel_cap_compound_assign_and_modulo() {
    let src = "
fn gcd(a: int, b: int) -> int {
    let mut x = a;
    let mut y = b;
    while y != 0 { let r = x % y; x = y; y = r; }
    x
}
fn compound_ops(x0: m) -> m {
    let mut x = x0;
    x += 2 m; x *= 3; x -= 1 m; x /= 2;
    x
}
fn infinite() -> int {
    let mut n: int = 0;
    while true { n += 1; }
    n
}
";
    assert_eq!(verify_source(src).status, Status::Verified);
    assert_eq!(run(src, "gcd", &[("a", RuntimeValue::Int(48)), ("b", RuntimeValue::Int(18))]).value, Some(RuntimeValue::Int(6)));
    assert_eq!(run(src, "compound_ops", &[("x0", RuntimeValue::scalar(4.0, LENGTH))]).value, Some(RuntimeValue::scalar(8.5, LENGTH)));

    let halted = run_function_with_fuel(src, "infinite", &BTreeMap::new(), &[], Some(500));
    assert_eq!(halted.value, None);
    assert_eq!(halted.diagnostics[0].error.code(), "E0014");
    assert!(halted.diagnostics[0].error.to_string().contains("steps"));
    assert_eq!(verify_source("fn bad(x0: m) -> m { let mut x = x0; x *= 2 m; x }").diagnostics[0].error.code(), "E0002");
}
