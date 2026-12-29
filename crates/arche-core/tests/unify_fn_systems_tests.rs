//! Integration tests unifying `fn` contracts (`requires:`/`assume:`/`in Field`), first-class `system`/`network` access, closures, and numerical solvers.
//! Inputs: `.arc` programs run through `verify_source`, `run_function`, `run_function_with_fuel`; outputs: assertions on diagnostics, obligations, and SI values.

use arche_core::units::{Dimension, LENGTH};
use arche_core::{
    run_function, run_function_with_fuel, verify_source, ArcheError, ConstraintKind, Rat,
    RuntimeValue, Status,
};
use std::collections::BTreeMap;

fn scalar(v: f64, dim: Dimension) -> RuntimeValue {
    RuntimeValue::scalar(v, dim)
}

#[test]
fn fn_contracts_emit_obligations_and_reject_out_of_regime_inputs() {
    let src = r#"
field LaminarPipeFlow {
    rho: kg/m^3;
    v_mean: m/s;
    D_pipe: m;
    mu_visc: Pa*s;
    Re: 1;
    regime: rho > 0 kg/m^3;
    regime: v_mean >= 0 m/s;
    regime: D_pipe > 0 m;
    regime: mu_visc > 0 Pa*s;
    assume: Re < 2300;
}

fn drag(rho: kg/m^3, v_mean: m/s, D_pipe: m, mu_visc: Pa*s, Re: 1, L: m) -> N
    in LaminarPipeFlow
    requires: L > 0 m;
    requires: Re * mu_visc == rho * v_mean * D_pipe;
{
    let dp = 32 * mu_visc * L * v_mean / D_pipe^2;
    dp * (0.25 * pi * D_pipe^2)
}
"#;
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Conditional, "{:#?}", rep.diagnostics);
    assert!(rep.diagnostics.is_empty());
    assert!(rep.obligations.len() >= 6, "{:#?}", rep.obligations);
    assert!(rep.obligations.iter().all(|o| o.function.as_deref() == Some("drag")));
    assert!(rep.obligations.iter().any(|o| o.kind == ConstraintKind::Precondition));
    assert!(rep.obligations.iter().any(|o| o.kind == ConstraintKind::Regime));
    assert!(rep.obligations.iter().any(|o| o.kind == ConstraintKind::Assumption));

    let dim_rho = Dimension::new([-3, 1, 0, 0, 0, 0, 0]);
    let dim_v = Dimension::new([1, 0, -1, 0, 0, 0, 0]);
    let dim_mu = Dimension::new([-1, 1, -1, 0, 0, 0, 0]);
    let mut inputs = BTreeMap::from([
        ("rho".into(), scalar(998.0, dim_rho)),
        ("v_mean".into(), scalar(0.25, dim_v)),
        ("D_pipe".into(), scalar(0.004, LENGTH)),
        ("mu_visc".into(), scalar(1e-3, dim_mu)),
        ("Re".into(), scalar(998.0, Dimension::DIMENSIONLESS)),
        ("L".into(), scalar(1.0, LENGTH)),
    ]);

    // In-regime call succeeds with exact SI Newtons.
    let ok = run_function(src, "drag", &inputs, &[]);
    assert!(ok.diagnostics.is_empty(), "{:#?}", ok.diagnostics);
    let Some(RuntimeValue::Scalar(q)) = ok.value else { panic!("expected scalar") };
    assert_eq!(q.dimension, Dimension::new([1, 1, -2, 0, 0, 0, 0]));
    let expected_force = 32.0 * 1e-3 * 1.0 * 0.25 / (0.004_f64.powi(2)) * (0.25 * std::f64::consts::PI * 0.004_f64.powi(2));
    assert!((q.value - expected_force).abs() < 1e-12);

    // Violating `requires: L > 0 m` fails at runtime with RegimeViolated (E0004).
    inputs.insert("L".into(), scalar(-2.0, LENGTH));
    let bad_req = run_function(src, "drag", &inputs, &[]);
    assert!(bad_req.value.is_none());
    assert_eq!(bad_req.diagnostics[0].error.code(), "E0004");
    assert!(matches!(bad_req.diagnostics[0].error, ArcheError::RegimeViolated { lhs_si, .. } if lhs_si == -2.0));

    // Violating field `assume: Re < 2300` fails at runtime with IdealizationViolated (E0011).
    inputs.insert("L".into(), scalar(1.0, LENGTH));
    inputs.insert("v_mean".into(), scalar(1.0, dim_v));
    inputs.insert("Re".into(), scalar(3992.0, Dimension::DIMENSIONLESS));
    let bad_assume = run_function(src, "drag", &inputs, &[]);
    assert!(bad_assume.value.is_none());
    assert_eq!(bad_assume.diagnostics[0].error.code(), "E0011");
    assert!(matches!(bad_assume.diagnostics[0].error, ArcheError::IdealizationViolated { lhs_si, .. } if lhs_si == 3992.0));

    // Static checks: impossible contract, field param unit mismatch, unknown field.
    assert_eq!(verify_source("fn f(x: m) -> m requires: 1 m > 2 m; { x }").diagnostics[0].error.code(), "E0004");
    assert_eq!(verify_source("field F { x: m; } fn f(x: s) -> s in F { x }").diagnostics[0].error.code(), "E0002");
    assert_eq!(verify_source("fn f(x: m) -> m in NoSuchField { x }").diagnostics[0].error.code(), "E0007");
}

#[test]
fn fn_instantiates_system_evaluates_equations_and_simulates_ode() {
    let src = r#"
field LinearRC {
    R: Ohm;
    C: F;
    V_cap: V;
    tau: s;
    P_diss: W;
    regime: R > 0 Ohm;
    regime: C > 0 F;
    regime: tau > 0 s;
}

system RCDischarge : LinearRC {
    params:
        R = 1 kOhm,
        C = 10 uF,
        V_cap = 5 V,
        tau = R * C;
    eq: ddt(V_cap) = -V_cap / (R * C);
    eq: P_diss = V_cap^2 / R;
}

fn simulate_rc(v0: V, dt: s, steps: int) -> (V, W, W) {
    let sys = RCDischarge { V_cap: v0 };
    let end = simulate(sys, dt, steps);
    (end.V_cap, end.P_diss, end.residual(1))
}
"#;
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let inputs = BTreeMap::from([
        ("v0".into(), scalar(10.0, Dimension::new([2, 1, -3, -1, 0, 0, 0]))),
        ("dt".into(), scalar(0.0005, Dimension::TIME)),
        ("steps".into(), RuntimeValue::Int(20)), // t = 0.01 s = 1 * tau
    ]);
    let out = run_function(src, "simulate_rc", &inputs, &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    let Some(RuntimeValue::Tuple(items)) = out.value else { panic!("expected tuple") };
    let RuntimeValue::Scalar(v_end) = &items[0] else { panic!("expected V") };
    let RuntimeValue::Scalar(p_end) = &items[1] else { panic!("expected W") };
    let RuntimeValue::Scalar(res) = &items[2] else { panic!("expected residual W") };
    let exact_v = 10.0 * (-1.0_f64).exp();
    assert!((v_end.value - exact_v).abs() < 1e-6, "got {}", v_end.value);
    assert!((p_end.value - exact_v * exact_v / 1000.0).abs() < 1e-8);
    assert!(res.value.abs() < 1e-12);

    // Wrong unit on system instantiation override rejected statically (E0002).
    let bad_unit = format!("{src}\nfn bad() -> V {{ let s = RCDischarge {{ V_cap: 5 m }}; s.V_cap }}");
    assert_eq!(verify_source(&bad_unit).diagnostics[0].error.code(), "E0002");

    // Out-of-regime runtime override rejected with RegimeViolated (E0004).
    let bad_reg = format!("{src}\nfn bad_r() -> Ohm {{ let s = RCDischarge {{ R: -1 Ohm }}; s.R }}");
    let bad_out = run_function(&bad_reg, "bad_r", &BTreeMap::new(), &[]);
    assert_eq!(bad_out.diagnostics[0].error.code(), "E0004");
}

#[test]
fn fn_queries_methane_combustion_stoichiometry_masses_and_balances() {
    let src = r#"
molecule Methane { formula: CH4; charge: 0; }
molecule Dioxygen { formula: O2; charge: 0; }
molecule CarbonDioxide { formula: CO2; charge: 0; }
molecule Water { formula: H2O; charge: 0; }

network MethaneCombustion {
    species CH4: Methane, O2: Dioxygen, CO2: CarbonDioxide, H2O: Water;
    rxn burn: CH4 + 2 O2 -> CO2 + 2 H2O;
    require: element_balance, charge_balance;
}

fn inspect_combustion() -> (List<List<rat>>, kg/mol, int, bool, List<kg/mol>, List<rat>, List<List<rat>>) {
    let S = MethaneCombustion.stoichiometry;
    let m_ch4 = MethaneCombustion.CH4.molar_mass;
    let h_in_ch4 = MethaneCombustion.CH4.H;
    let bal = MethaneCombustion.is_balanced;
    let mb = MethaneCombustion.mass_balance;
    let cb = MethaneCombustion.charge_balance;
    let laws = MethaneCombustion.conservation_laws;
    (S, m_ch4, h_in_ch4, bal, mb, cb, laws)
}

fn verify_conservation_laws() -> bool {
    let S = MethaneCombustion.stoichiometry;
    let laws = MethaneCombustion.conservation_laws;
    let mut ok = laws.len() == 3;
    for w in laws {
        let mut dot_val: rat = 0;
        for i in 0..4 {
            dot_val = dot_val + w[i] * S[i][0];
        }
        if dot_val != 0 {
            ok = false;
        }
    }
    ok
}
"#;
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let out = run_function(src, "inspect_combustion", &BTreeMap::new(), &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    let Some(RuntimeValue::Tuple(items)) = out.value else { panic!("expected tuple") };
    assert_eq!(
        items[0],
        RuntimeValue::List(vec![
            RuntimeValue::List(vec![RuntimeValue::Rat(Rat::from_int(-1))]),
            RuntimeValue::List(vec![RuntimeValue::Rat(Rat::from_int(-2))]),
            RuntimeValue::List(vec![RuntimeValue::Rat(Rat::from_int(1))]),
            RuntimeValue::List(vec![RuntimeValue::Rat(Rat::from_int(2))]),
        ])
    );
    let RuntimeValue::Scalar(m_ch4) = &items[1] else { panic!("expected molar mass") };
    assert_eq!(m_ch4.dimension, Dimension::new([0, 1, 0, 0, 0, -1, 0]));
    assert!((m_ch4.value - 0.016043).abs() < 1e-6);
    assert_eq!(items[2], RuntimeValue::Int(4));
    assert_eq!(items[3], RuntimeValue::Bool(true));
    let RuntimeValue::List(mb) = &items[4] else { panic!("expected mass_balance") };
    let RuntimeValue::Scalar(dm) = &mb[0] else { panic!("expected kg/mol") };
    assert!(dm.value.abs() < 1e-12);
    assert_eq!(items[5], RuntimeValue::List(vec![RuntimeValue::Rat(Rat::ZERO)]));

    let law_check = run_function(src, "verify_conservation_laws", &BTreeMap::new(), &[]);
    assert_eq!(law_check.value, Some(RuntimeValue::Bool(true)));
}

#[test]
fn closures_and_numerical_solvers_check_dimensions_accuracy_and_fuel() {
    let src = r#"
fn poly_area(x: m) -> m^2 { x^2 }

fn run_solvers() -> (m^3, m, vec2<A>, mol/m^3) {
    let scale = 1.0;
    let vol = integrate(|x: m| -> m^2 { scale * poly_area(x) }, 0 m, 3 m, 8);
    let root = solve_root(|x| x^2 - 9 m^2, 0 m, 5 m, 1e-12 m);
    let R_mat: mat2<Ohm> = [[2 Ohm, 1 Ohm], [1 Ohm, 3 Ohm]];
    let V_vec: vec2<V> = [5 V, 5 V];
    let currents = linear_solve(R_mat, V_vec);
    let k = 0.5 s^-1;
    let c_end = ode_step(|t: s, c: mol/m^3| -> mol/(m^3*s) { -k * c }, 2 mol/m^3, 0 s, 0.05 s, 40);
    (vol, root, currents, c_end)
}

fn bad_bracket() -> m { solve_root(|x: m| x^2 + 1 m^2, 0 m, 2 m, 1e-6 m) }
fn singular_sys() -> vec2<A> { linear_solve([[1 Ohm, 2 Ohm], [2 Ohm, 4 Ohm]], [1 V, 2 V]) }
fn heavy_ode() -> mol/m^3 { ode_step(|c: mol/m^3| -> mol/(m^3*s) { -0.1 s^-1 * c }, 1 mol/m^3, 0 s, 0.01 s, 5000) }
"#;
    let rep = verify_source(src);
    assert_eq!(rep.status, Status::Verified, "{:#?}", rep.diagnostics);

    let out = run_function(src, "run_solvers", &BTreeMap::new(), &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    let Some(RuntimeValue::Tuple(items)) = out.value else { panic!("expected tuple") };
    let RuntimeValue::Scalar(vol) = &items[0] else { panic!("expected m^3") };
    assert_eq!(vol.dimension, Dimension::new([3, 0, 0, 0, 0, 0, 0]));
    assert!((vol.value - 9.0).abs() < 1e-12);
    let RuntimeValue::Scalar(root) = &items[1] else { panic!("expected m") };
    assert_eq!(root.dimension, LENGTH);
    assert!((root.value - 3.0).abs() < 1e-11);
    let RuntimeValue::Vector { values, dimension } = &items[2] else { panic!("expected vec2<A>") };
    assert_eq!(*dimension, Dimension::CURRENT);
    assert!((values[0] - 2.0).abs() < 1e-12 && (values[1] - 1.0).abs() < 1e-12);
    let RuntimeValue::Scalar(c_end) = &items[3] else { panic!("expected mol/m^3") };
    assert!((c_end.value - 2.0 * (-1.0_f64).exp()).abs() < 1e-8);

    // Runtime diagnostics: no sign change, singular matrix, and fuel cap enforcement.
    assert_eq!(run_function(src, "bad_bracket", &BTreeMap::new(), &[]).diagnostics[0].error.code(), "E0014");
    assert_eq!(run_function(src, "singular_sys", &BTreeMap::new(), &[]).diagnostics[0].error.code(), "E0014");
    let fuel_out = run_function_with_fuel(src, "heavy_ode", &BTreeMap::new(), &[], Some(50));
    assert!(fuel_out.value.is_none());
    assert_eq!(fuel_out.diagnostics[0].error.code(), "E0014");

    // Compile-time dimensional checks across all 4 solvers.
    let bad_cases = [
        ("fn f() -> m^3 { integrate(|x: m| x^2, 0 m, 3 s, 4) }", "E0002"),
        ("fn f() -> m { solve_root(|x: m| x^2 - 1 m^2, 0 m, 2 m, 1e-6 s) }", "E0002"),
        ("fn f() -> vec2<m> { linear_solve([[1 Ohm, 0 Ohm], [0 Ohm, 1 Ohm]], [1 V, 1 V]) }", "E0002"),
        ("fn f() -> m { ode_step(|t: s, y: m| -> m/s^2 { 1 m/s^2 }, 1 m, 0 s, 0.1 s, 5) }", "E0002"),
    ];
    for (code_src, expected) in bad_cases {
        let r = verify_source(code_src);
        assert_eq!(r.status, Status::Rejected, "{code_src}");
        assert!(r.diagnostics.iter().any(|d| d.error.code() == expected), "{code_src}: {:#?}", r.diagnostics);
    }
}
