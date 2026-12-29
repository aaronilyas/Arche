//! Regression suite for soundness fixes: TypeTable inference/interpreter parity, fuel, CODATA chem, symbolic params, affine temps, geometry, JSON.
//! Inputs: `.arc` programs and JSON/RuntimeValue inputs; outputs: assertions across static verification and runtime execution.

use arche_core::quantity::{parse_unit, resolve_symbol};
use arche_core::{
    parse_inputs, run_function, run_function_with_fuel, verify_source, ConstraintKind, Instruction,
    RunOutcome, RuntimeValue, Status,
};
use std::collections::BTreeMap;

fn run(source: &str, entry: &str, inputs: &[(&str, RuntimeValue)]) -> RunOutcome {
    let map: BTreeMap<_, _> = inputs.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
    run_function(source, entry, &map, &[])
}

#[test]
fn typed_inference_eliminates_pow_range_list_branch_and_i64_mismatches() {
    let src = "
fn pow_dyn(n: int) -> int { 2 ^ n }
fn pow_lit() -> (int, int, int) { (2 ^ 60, 3 ^ 38, pow(2, 60)) }
fn pow_overflow() -> int { 2 ^ 63 }
fn int_ranges() -> (int, int) {
    let mut s1: int = 0;
    for i in 0..(1 + 2) { s1 += i; }
    let mut s2: int = 0;
    for j in 0..abs(-5) { s2 += j / 2; }
    (s1, s2)
}
fn mixed_composites(k: int) -> (int, int, 1, int, int, int, 1) {
    let rs = [rat(1, 2), 5];
    let rs_rev = [5, rat(1, 2)];
    let cs = [complex(1, 2), 3];
    let is = [int(1), 5];
    let r_if = if false { rat(1, 2) } else { 5 };
    let r_m = match k { 0 => rat(1, 2), _ => 5 };
    (numer(rs[1]), numer(rs_rev[0]), cs[1].re, is[1] / 2, numer(r_if), numer(r_m), ([complex(0, 0), 0])[1].re)
}
fn empty_list_flow(k: int) -> (int, int, int, int) {
    let b: List<rat> = [rat(1, 2)];
    let s0 = sum(if true { [] } else { b });
    let p0 = prod(if true { [] } else { b });
    let mut ys = if true { [] } else { b };
    ys.push(3);
    let mut zs = match k { 0 => [], _ => b };
    zs.push(7);
    (numer(s0), numer(p0), numer(sum(ys)), numer(sum(zs)))
}
fn big_i64_exact(n: int) -> (bool, int, int, int, int, int, int) {
    let cmp = 1000000000000000001 == (1000000000000000000 + 2);
    let r: rat = 1000000000000000001 + 1;
    let r_mod: rat = 1000000000000000001 % 3;
    let a: int = abs(-1000000000000000001);
    let m: int = min(1000000000000000001, 1000000000000000002);
    let chain = 1000000000000000001 + 2 + n;
    let mut acc: int = 0;
    acc += (1000000000000000001 + 1);
    (cmp, numer(r), numer(r_mod), a, m, chain, acc)
}
";
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    assert_eq!(run(src, "pow_dyn", &[("n", RuntimeValue::Int(60))]).value, Some(RuntimeValue::Int(1_i64 << 60)));
    let ov_dyn = run(src, "pow_dyn", &[("n", RuntimeValue::Int(63))]);
    assert!(ov_dyn.value.is_none() && ov_dyn.diagnostics[0].error.to_string().contains("overflow"));
    assert_eq!(
        run(src, "pow_lit", &[]).value,
        Some(RuntimeValue::Tuple(vec![
            RuntimeValue::Int(1_i64 << 60),
            RuntimeValue::Int(1_350_851_717_672_992_089),
            RuntimeValue::Int(1_i64 << 60),
        ]))
    );
    let ov_lit = run(src, "pow_overflow", &[]);
    assert!(ov_lit.value.is_none() && ov_lit.diagnostics[0].error.to_string().contains("overflow"));

    assert_eq!(
        run(src, "int_ranges", &[]).value,
        Some(RuntimeValue::Tuple(vec![RuntimeValue::Int(3), RuntimeValue::Int(4)]))
    );
    assert_eq!(
        run(src, "mixed_composites", &[("k", RuntimeValue::Int(1))]).value,
        Some(RuntimeValue::Tuple(vec![
            RuntimeValue::Int(5),
            RuntimeValue::Int(5),
            RuntimeValue::scalar(3.0, arche_core::Dimension::DIMENSIONLESS),
            RuntimeValue::Int(2),
            RuntimeValue::Int(5),
            RuntimeValue::Int(5),
            RuntimeValue::scalar(0.0, arche_core::Dimension::DIMENSIONLESS),
        ]))
    );
    assert_eq!(
        run(src, "empty_list_flow", &[("k", RuntimeValue::Int(0))]).value,
        Some(RuntimeValue::Tuple(vec![0, 1, 3, 7].into_iter().map(RuntimeValue::Int).collect()))
    );
    assert_eq!(
        run(src, "big_i64_exact", &[("n", RuntimeValue::Int(4))]).value,
        Some(RuntimeValue::Tuple(vec![
            RuntimeValue::Bool(false),
            RuntimeValue::Int(1_000_000_000_000_000_002),
            RuntimeValue::Int(2),
            RuntimeValue::Int(1_000_000_000_000_000_001),
            RuntimeValue::Int(1_000_000_000_000_000_001),
            RuntimeValue::Int(1_000_000_000_000_000_007),
            RuntimeValue::Int(1_000_000_000_000_000_002),
        ]))
    );
}

#[test]
fn fuel_limits_prevent_overflow_bypass_and_allow_early_break() {
    let src = "
fn early_break() -> int {
    let mut last: int = 0;
    for i in 0..1000 {
        last = i;
        if i == 5 { break; }
    }
    last
}
fn full_loop() -> int {
    let mut acc: int = 0;
    for i in 0..1000 { acc += i; }
    acc
}
fn tiny_loop() -> int {
    let mut acc: int = 0;
    for i in 0..10 { acc += i; }
    acc
}
";
    assert_eq!(verify_source(src).status, Status::Verified);
    // Early break succeeds even when total range exceeds `max_steps`.
    let ok = run_function_with_fuel(src, "early_break", &BTreeMap::new(), &[], Some(100));
    assert_eq!(ok.value, Some(RuntimeValue::Int(5)), "{:#?}", ok.diagnostics);

    // Exhausting fuel still halts cleanly with E0014.
    let halted = run_function_with_fuel(src, "full_loop", &BTreeMap::new(), &[], Some(100));
    assert_eq!(halted.value, None);
    assert_eq!(halted.diagnostics[0].error.code(), "E0014");

    // `max_steps = usize::MAX` and `> i64::MAX` must never wrap or cast to negative `i64`.
    let hi = run_function_with_fuel(src, "tiny_loop", &BTreeMap::new(), &[], Some(usize::MAX));
    assert_eq!(hi.value, Some(RuntimeValue::Int(45)));
    let above_i64 = run_function_with_fuel(src, "tiny_loop", &BTreeMap::new(), &[], Some((i64::MAX as usize) + 10));
    assert_eq!(above_i64.value, Some(RuntimeValue::Int(45)));
}

#[test]
fn chem_codata_constants_irrational_units_and_symbolic_system_params() {
    let chem_src = "
network Eyring {
    params: T: K = 300 K;
    species A, B;
    rxn r1: A <-> B [kf = k_B * T / h, kr = pi * 1 s^-1];
    rxn r2: B <-> A [kf = sin(90 deg) * 1 s^-1, kr = k_B * T / h];
    require: detailed_balance;
}
";
    let rep = verify_source(chem_src);
    assert_eq!(rep.diagnostics, [], "{:#?}", rep.diagnostics);
    assert!(!rep.obligations.is_empty());
    for ob in &rep.obligations {
        assert_eq!(ob.kind, ConstraintKind::DetailedBalance, "unexpected overflow obligation: {ob:#?}");
        for bad in ["k_B", "h", "pi"] {
            assert!(!ob.unknowns.iter().any(|u| u == bad), "leaked constant `{bad}` in unknowns: {ob:#?}");
            let has_qty = ob.goal.lhs.iter().chain(&ob.goal.rhs).any(|i| matches!(i, Instruction::Quantity(q) if q == bad));
            assert!(!has_qty, "leaked constant `{bad}` in goal instructions: {ob:#?}");
        }
    }

    let sys_src = "
field F { x: 1; }
system S : F {
    params:
        a: rat = rat(1, 3),
        b: rat = a + rat(1, 6),
        z: complex<1> = complex(1, 2),
        x: 1 = z.re,
        n: int = 1000000000000000001,
        m: int = n + 1,
        d: int = m - n;
    eq: x = 1;
}
";
    let sys_rep = verify_source(sys_src);
    assert_eq!(sys_rep.status, Status::Verified, "{:#?}", sys_rep.diagnostics);
    let bindings = &sys_rep.system_equations[0].bindings;
    assert!((bindings["b"].value - 0.5).abs() < 1e-12);
    assert_eq!(bindings["x"].value, 1.0);
    assert_eq!(bindings["z.re"].value, 1.0);
    assert_eq!(bindings["z.im"].value, 2.0);
    assert_eq!(bindings["d"].value, 1.0);
}

#[test]
fn affine_temp_guards_double_neg_local_list_geometry_and_json_arrays() {
    // Affine temperature units rejected in scalar/field/diagram type annotations and linear resolvers.
    for bad in [
        "fn f() -> K { let t: degC = 0; t }",
        "fn f() -> degC { 25 degC }",
        "fn f(t: degF) -> K { t }",
        "field F { T: degC; }",
        "diagram D { node N (optional out t: degC); }",
    ] {
        let rep = verify_source(bad);
        assert_eq!(rep.status, Status::Rejected, "{bad}");
        assert_eq!(rep.diagnostics[0].error.code(), "E0009", "{bad}");
    }
    assert!(resolve_symbol("degC").is_none());
    assert!(resolve_symbol("degF").is_none());
    assert!(parse_unit("degC").is_err());
    assert!(parse_unit("degF").is_err());

    // Double negation on affine literal: `--40 degC` is `-(-40 degC) == -233.15 K`, NOT `+40 degC`.
    let temp_src = "fn temps() -> (K, K, K) { (-40 degC, --40 degC, -(40 degC)) }";
    assert_eq!(verify_source(temp_src).status, Status::Verified);
    let Some(RuntimeValue::Tuple(ts)) = run(temp_src, "temps", &[]).value else { panic!("tuple") };
    let v = |rv: &RuntimeValue| match rv { RuntimeValue::Scalar(q) => q.value, _ => panic!() };
    assert!((v(&ts[0]) - 233.15).abs() < 1e-12);
    assert!((v(&ts[1]) + 233.15).abs() < 1e-12);
    assert!((v(&ts[2]) + 313.15).abs() < 1e-12);

    // Local `List` literals and indexing must NOT flip 1D `grad(c)` into `vec3`.
    let geom_src = "
fn local_lists_stay_1d(c: mol/m^3) -> mol/m^4 {
    let xs: List<int> = [1, 2, 3];
    let mut ys: List<int> = [];
    ys = [4, 5];
    let zs = [int(10), 20];
    let _total = xs[0] + ys[1] + zs[0];
    grad(c)
}
";
    let geom_rep = verify_source(geom_src);
    assert_eq!(geom_rep.status, Status::Verified, "{:#?}", geom_rep.diagnostics);

    // JSON plain arrays preserve exact >2^53 `i64` and nested/ragged `List<List<int>>` + `mat2<1>`.
    let arr_src = "
fn first_big(xs: List<int>) -> int { xs[0] }
fn sum_nested(xss: List<List<int>>) -> int {
    let mut total: int = 0;
    for row in xss { total += sum(row); }
    total
}
fn trace2(m: mat2<1>) -> 1 { m[0][0] + m[1][1] }
";
    assert_eq!(verify_source(arr_src).status, Status::Verified);
    let big = (1_i64 << 62) + 7;
    let big_in = parse_inputs(&format!(r#"{{"xs": [{big}]}}"#)).expect("big i64 array");
    assert_eq!(run_function(arr_src, "first_big", &big_in, &[]).value, Some(RuntimeValue::Int(big)));
    let rect_in = parse_inputs(r#"{"xss": [[1, 2], [3, 4]]}"#).expect("rect nested");
    assert_eq!(run_function(arr_src, "sum_nested", &rect_in, &[]).value, Some(RuntimeValue::Int(10)));
    let ragged_in = parse_inputs(r#"{"xss": [[1, 2], [3]]}"#).expect("ragged nested");
    assert_eq!(run_function(arr_src, "sum_nested", &ragged_in, &[]).value, Some(RuntimeValue::Int(6)));
    let mat_ok = parse_inputs(r#"{"m": [[1, 2], [3, 4]]}"#).expect("mat2");
    assert_eq!(run_function(arr_src, "trace2", &mat_ok, &[]).value, Some(RuntimeValue::scalar(5.0, arche_core::Dimension::DIMENSIONLESS)));
    let mat_bad = parse_inputs(r#"{"m": [[1, 2], [3]]}"#).expect("ragged parsed as list");
    assert_eq!(run_function(arr_src, "trace2", &mat_bad, &[]).value, None);
}
