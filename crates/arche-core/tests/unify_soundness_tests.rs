//! Targeted regression tests for closure soundness, system instantiation/ODE simulation, network isolation, and fn contracts.
//! Inputs: `.arc` programs via `verify_source`, `verify_source_with_paths`, `verify_file`, `run_function`; outputs: assertions.

use arche_core::units::{Dimension, LENGTH};
use arche_core::{
    run_function, run_function_with_fuel, verify_file, verify_source, verify_source_with_paths,
    RuntimeValue, Status,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn stdlib_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../stdlib")
}

#[test]
fn closure_return_soundness_captures_immutability_and_ode_step_inference() {
    // Fix #1: mismatched or non-scalar `return` inside integrate / solve_root closures must be rejected.
    let bad_closures = [
        "fn f() -> m^2 { integrate(|x: m| { if x > 0 m { return 5 s; } 2 m }, 0 m, 1 m, 4) }",
        "fn f() -> m^2 { integrate(|x: m| { return true; }, 0 m, 1 m, 4) }",
        "fn f() -> m { solve_root(|x: m| { return true; }, 0 m, 5 m) }",
        // Fix #3: mutating outer `let mut` inside closures is disallowed statically.
        "fn f() -> m { let mut c = 0 m; let g = |x: m| { c = x; x }; g(1 m) }",
        "fn f() -> int { let mut c: int = 0; let g = |x: int| { c += x; x }; g(1) }",
        "fn f() -> int { let mut xs: List<int> = []; let g = |x: int| { xs.push(x); x }; g(1) }",
    ];
    for src in bad_closures {
        let rep = verify_source(src);
        assert_eq!(rep.status, Status::Rejected, "should reject: {src}");
        assert!(!rep.diagnostics.is_empty(), "expected diagnostic for: {src}");
    }

    // Fix #1 (valid return in closure), Fix #2 (capture local callable `g(x)`), Fix #3 (closure-local `let mut`),
    // Fix #12 (concretize closure body `> 2^53` int literal + `ode_step` autonomous closure inside `if`).
    let ok_src = r#"
fn test_all(flag: bool) -> (m, m^2, m^2, int, m) {
    let g = |x: m| 2.0 * x;
    let h = |x: m| g(x);
    let r1 = h(3 m);

    let k = 3.0;
    let f = |x: m| x;
    let r2 = integrate(|x| k * f(x), 0 m, 2 m, 4);

    let r3 = integrate(|x: m| {
        let mut s = x;
        if x > 1 m { return 2.0 * s; }
        s += 0 m;
        s
    }, 0 m, 2 m, 8);

    let big: fn(int) -> int = |x| 9007199254740993;
    let r4 = big(0);

    let rate = 1.0 s^-1;
    let r5 = ode_step(if flag { |y| -rate * y } else { |y| -2.0 * rate * y }, 1 m, 0 s, 0.05 s, 20);
    (r1, r2, r3, r4, r5)
}
"#;
    let rep = verify_source(ok_src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);
    let out = run_function(ok_src, "test_all", &BTreeMap::from([("flag".into(), RuntimeValue::Bool(true))]), &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    let Some(RuntimeValue::Tuple(items)) = out.value else { panic!("expected tuple") };
    assert!(matches!(&items[0], RuntimeValue::Scalar(q) if (q.value - 6.0).abs() < 1e-12 && q.dimension == LENGTH));
    assert!(matches!(&items[1], RuntimeValue::Scalar(q) if (q.value - 6.0).abs() < 1e-12));
    assert_eq!(items[3], RuntimeValue::Int(9_007_199_254_740_993));
    assert!(matches!(&items[4], RuntimeValue::Scalar(q) if (q.value - (-1.0_f64).exp()).abs() < 1e-6));
}

#[test]
fn system_field_types_residuals_expr_types_and_error_propagation() {
    // Fix #4 (preserve field types on bare literals), Fix #5 (out-of-order algebraic eqs & error propagation),
    // Fix #10 (vector residual preserves vec3<N>, residuals() handles vector eqs, >2^53 int in field regime).
    let src = r#"
field Mechanics {
    x: m;
    n: int;
    m_obj: kg;
    a: vec3<m/s^2>;
    F: vec3<N>;
    p: m;
    q: m;
    regime: n == 9007199254740993;
}

system Block : Mechanics {
    params:
        x = 0,
        n = 9007199254740993,
        m_obj = 2 kg,
        a = [1 m/s^2, 2 m/s^2, 3 m/s^2],
        F = [2 N, 4 N, 7 N];
    eq: F = m_obj * a;
    eq: q = p + 1 m;
    eq: p = 2 * x + 3 m;
}

fn check_block() -> (m, int, m, vec3<N>, List<1>) {
    let s = Block {};
    (s.x, s.n, s.q, s.residual(0), s.residuals())
}

field DivField { x: 1; y: 1; regime: y > 0; }
system DivSys : DivField { params: x = 1, y = 1 / x; }
fn div_zero() -> 1 { let s = DivSys { x: 0 }; s.y }

fn spin(n: int) -> int { let mut k: int = 0; while k < n { k += 1; } k }
field FuelField { n: int; out: int; }
system FuelSys : FuelField { params: n = 5000, out = spin(n); }
fn fuel_sys() -> int { let s = FuelSys {}; s.out }
"#;
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let out = run_function(src, "check_block", &BTreeMap::new(), &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    let Some(RuntimeValue::Tuple(items)) = out.value else { panic!("expected tuple") };
    assert!(matches!(&items[0], RuntimeValue::Scalar(q) if q.value == 0.0 && q.dimension == LENGTH));
    assert_eq!(items[1], RuntimeValue::Int(9_007_199_254_740_993));
    assert!(matches!(&items[2], RuntimeValue::Scalar(q) if (q.value - 4.0).abs() < 1e-12));
    let force_dim = Dimension::new([1, 1, -2, 0, 0, 0, 0]);
    assert!(matches!(&items[3], RuntimeValue::Vector { values, dimension }
        if *dimension == force_dim && values == &[0.0, 0.0, 1.0]));
    let RuntimeValue::List(res_list) = &items[4] else { panic!("expected residuals list") };
    assert_eq!(res_list.len(), 5); // 3 vec3 components + 2 scalar eqs

    // Fix #5: division by zero and fuel exhaustion in system instantiation propagate cleanly.
    let dz = run_function(src, "div_zero", &BTreeMap::new(), &[]);
    assert!(dz.value.is_none() && !dz.diagnostics.is_empty());
    let fuel = run_function_with_fuel(src, "fuel_sys", &BTreeMap::new(), &[], Some(100));
    assert!(fuel.value.is_none() && fuel.diagnostics[0].error.code() == "E0014");
}

#[test]
fn simulate_recomputes_algebraic_eqs_transitive_params_time_and_rejects_dups() {
    // Fix #6: harmonic oscillator with explicit algebraic force `F = -k * x` and transitive derived params `y -> z`.
    let src = r#"
field OscField {
    m_obj: kg;
    k: N/m;
    x: m;
    v: m/s;
    F: N;
    y: m;
    z: m;
}
system Harmonic : OscField {
    params: m_obj = 1 kg, k = 1 N/m, x = 1 m, v = 0 m/s, y = 2 * x, z = 3 * y;
    eq: F = -k * x;
    eq: ddt(x) = v;
    eq: ddt(v) = F / m_obj;
}

field DrivenField { t: s; x: m; a: m/s^2; }
system Driven : DrivenField {
    params: t = 0 s, x = 0 m, a = 2 m/s^2;
    eq: ddt(x) = a * t;
}

field DupField { x: m; }
system DupOde : DupField {
    params: x = 1 m;
    eq: ddt(x) = 1 m/s;
    eq: ddt(x) = 2 m/s;
}

fn run_osc() -> (m, m, N, m, s) {
    let h = simulate(Harmonic {}, 0.05 s, 20);
    let d = simulate(Driven {}, 0.1 s, 20);
    (h.x, h.z, h.F, d.x, d.t)
}

fn run_dup() -> m { simulate(DupOde {}, 0.1 s, 1).x }
"#;
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);
    let out = run_function(src, "run_osc", &BTreeMap::new(), &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    let Some(RuntimeValue::Tuple(items)) = out.value else { panic!("expected tuple") };
    let cos1 = 1.0_f64.cos();
    assert!(matches!(&items[0], RuntimeValue::Scalar(q) if (q.value - cos1).abs() < 1e-6));
    assert!(matches!(&items[1], RuntimeValue::Scalar(q) if (q.value - 6.0 * cos1).abs() < 1e-6));
    assert!(matches!(&items[2], RuntimeValue::Scalar(q) if (q.value + cos1).abs() < 1e-6));
    // Integral of 2*t from 0 to 2 s is t^2 = 4 m, and t advances to 2 s.
    assert!(matches!(&items[3], RuntimeValue::Scalar(q) if (q.value - 4.0).abs() < 1e-9));
    assert!(matches!(&items[4], RuntimeValue::Scalar(q) if (q.value - 2.0).abs() < 1e-9));

    let dup = run_function(src, "run_dup", &BTreeMap::new(), &[]);
    assert!(dup.value.is_none() && dup.diagnostics[0].error.code() == "E0014");
}

#[test]
fn network_param_lexical_isolation_imported_fn_compat_and_single_field_diag() {
    // Fix #7: caller local `k1` must not leak into `N.k2`.
    let net_src = r#"
network N {
    species A, B;
    params: k1 = 1 s^-1, k2 = 2 * k1;
    rxn r: A -> B [kf = k1];
}
fn query() -> 1/s {
    let k1 = 100 s^-1;
    N.k2
}
"#;
    let out = run_function(net_src, "query", &BTreeMap::new(), &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    assert!(matches!(out.value, Some(RuntimeValue::Scalar(q)) if (q.value - 2.0).abs() < 1e-12));

    // Fix #11: `fn ... in Field` param mismatch must emit only 1 diagnostic (no bogus IllFormed on regime).
    let mismatch = "field F { x: m; regime: x > 0 m; } fn f(x: s) -> s in F { x }";
    let rep_mm = verify_source(mismatch);
    assert_eq!(rep_mm.diagnostics.len(), 1, "{:#?}", rep_mm.diagnostics);
    assert_eq!(rep_mm.diagnostics[0].error.code(), "E0002");

    // Fix #9: importing `physics::fluids` emits 0 obligations for clean caller code,
    // while directly verifying `stdlib/physics/fluids.arc` still emits `pipe_wall_drag` obligations.
    let caller = "import physics::fluids;\nfn f(v: m/s) -> m/s { v }\n";
    let rep_import = verify_source_with_paths(caller, &[stdlib_path()]);
    assert_eq!(rep_import.status, Status::Verified, "{:#?}", rep_import.diagnostics);
    assert!(rep_import.obligations.is_empty(), "{:#?}", rep_import.obligations);

    let fluids_rep = verify_file(&stdlib_path().join("physics/fluids.arc"), &[stdlib_path()]);
    assert_eq!(fluids_rep.status, Status::Conditional, "{:#?}", fluids_rep.diagnostics);
    assert!(fluids_rep.obligations.iter().any(|o| o.function.as_deref() == Some("pipe_wall_drag")));
}
