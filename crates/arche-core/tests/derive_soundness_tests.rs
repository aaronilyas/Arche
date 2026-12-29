//! Adversarial soundness regression tests for `derive`, `equiv.rs`, `prop_test.rs`, `spec_shadow.rs`, and imports.
//! Inputs: adversarial and valid `.arc` programs and spec/candidate pairs; outputs: assertions on diagnostics, statuses, counterexamples, and runtime.

use arche_core::{
    run_function, verify_against_spec, verify_source, verify_source_with_paths, Dimension,
    Quantity, RuntimeValue, Status, StepStatus,
};
use std::collections::BTreeMap;

#[test]
fn bind_domain_guards_param_const_hijacking_and_derive_shadowing_blocked() {
    // Fix 1: zero-precondition Bind domain-guard smuggling must be rejected.
    let cheat_neq = r#"
derive cheat_neq(x: 1) -> 1 {
  step bad = 1 / (x - 7.123456) by: definition;
  step x != 7.123456 by: algebra;
  conclude x
}
"#;
    assert_eq!(verify_source(cheat_neq).status, Status::Rejected);

    let cheat_ge = r#"
derive cheat_ge(x: 1) -> 1 {
  step bad = sqrt(x - 1000) + 0 * ddt(x) * 1 s by: definition;
  step x >= 1000 by: algebra;
  conclude x
}
"#;
    assert_eq!(verify_source(cheat_ge).status, Status::Rejected);

    // Fix 2: parameter shadowing and constant shadowing inside `derive` rejected with E0018.
    let shadow_param = "derive bad_p(x: m) -> m { step x = 0 m by: definition; conclude x }";
    let rep_p = verify_source(shadow_param);
    assert_eq!(rep_p.status, Status::Rejected);
    assert!(rep_p.diagnostics.iter().any(|d| d.error.code() == "E0018"));

    let shadow_const = "derive bad_c(x: 1) -> 1 { step pi = 3 by: definition; conclude x }";
    let rep_c = verify_source(shadow_const);
    assert_eq!(rep_c.status, Status::Rejected);
    assert!(rep_c.diagnostics.iter().any(|d| d.error.code() == "E0018"));

    // Fix 2: `spec_shadow.rs` walks `f.derive` directly (including skipped derivative Bind steps).
    let spec = "spec PiSpec { fn circ(x: m) -> m ensures: result == 2 * pi * x; }";
    let cand_deriv_pi = r#"
implements PiSpec;
derive circ(x: m) -> m {
  step pi = ddt(x) / (1 m/s) by: definition;
  step y = 2 * pi * x by: algebra;
  conclude y
}
"#;
    let rep_sp = verify_against_spec(spec, cand_deriv_pi, &[]);
    assert_eq!(rep_sp.status, Status::Rejected);
    assert!(rep_sp.diagnostics.iter().any(|d| d.error.code() == "E0017"));

    let cand_emb_pi = r#"
implements PiSpec;
fn circ(x: m) -> m {
  derive {
    step pi = 0 by: definition;
    conclude 2 * pi * x
  }
}
"#;
    let rep_emb = verify_against_spec(spec, cand_emb_pi, &[]);
    assert_eq!(rep_emb.status, Status::Rejected);
    assert!(rep_emb.diagnostics.iter().any(|d| d.error.code() == "E0017"));
}

#[test]
fn equiv_soundness_rejects_shadowed_codata_partial_zero_one_pow_and_neg_sqrt() {
    // Fix 3a: parameter `c` shadows CODATA speed of light.
    let speed_bug = "derive speed_bug(c: m/s) -> m/s { step c > 1e8 m/s by: algebra; conclude c }";
    let rep_c = verify_source(speed_bug);
    assert_eq!(rep_c.status, Status::Rejected);
    assert_eq!(rep_c.derive_steps[0].status, StepStatus::Refuted);

    // Fix 3b: `0 * partial(x) == 0` must NOT reduce to 0 without domain guards.
    for expr in ["0 * (1 + 1 / x)", "0 * sqrt(x)", "0 * ln(x)"] {
        let src = format!("derive z(x: 1) -> 1 {{ step {expr} == 0 by: algebra; conclude x }}");
        let rep = verify_source(&src);
        assert_ne!(rep.derive_steps[0].status, StepStatus::Proved, "should not prove `{expr} == 0`");
    }

    // Fix 3c: `1^exp == 1` must NOT drop undefined exponents.
    for exp in ["1 / (x - 7.123456)", "sqrt(x)"] {
        let src = format!("derive p(x: 1) -> 1 {{ step pow(1, {exp}) == 1 by: algebra; conclude x }}");
        let rep = verify_source(&src);
        assert_ne!(rep.derive_steps[0].status, StepStatus::Proved, "should not prove `1^({exp}) == 1`");
    }

    // Fix 3d: `sqrt(x)` must NOT be tagged NONZERO when `x < 0` is allowed.
    let neg_sqrt = "derive s(x: 1) -> 1 requires: x != 0 { step sqrt(x) != 0 by: algebra; conclude x }";
    let rep_s = verify_source(neg_sqrt);
    assert_eq!(rep_s.status, Status::Rejected);
    assert_eq!(rep_s.derive_steps[0].status, StepStatus::Refuted);
}

#[test]
fn prop_test_tier_order_cancellation_overflow_tight_intervals_and_coupled_constraints() {
    // Fix 6: provable identities prove at Tier-1 before prop_test; exp(x) does not falsely fail on overflow.
    let good_ids = r#"
derive ids(x: 1) -> 1 requires: x > 0 {
  step a = (x + 1)^2 - x^2 - 2 * x - 1 by: definition;
  step a == 0 by: algebra;
  step b = sin(x)^2 + cos(x)^2 - 1 by: definition;
  step b == 0 by: algebra;
  step d = exp(ln(x)) - x by: definition;
  step d == 0 by: algebra;
  step exp(x) > 0 by: algebra;
  conclude x
}
"#;
    let rep_ids = verify_source(good_ids);
    assert!(rep_ids.diagnostics.is_empty(), "{:#?}", rep_ids.diagnostics);
    assert!(rep_ids.derive_steps.iter().all(|s| s.status == StepStatus::Proved));

    // Fix 6: benign f64 overflow in total `exp(x)` on a function `ensures` does not cause false refutation.
    let exp_spec = "spec ExpSpec { fn grow(x: 1) -> 1 ensures: result > 0; }";
    let exp_cand = "implements ExpSpec;\nfn grow(x: 1) -> 1 { exp(10 * x) }";
    let rep_exp = verify_against_spec(exp_spec, exp_cand, &[]);
    assert!(rep_exp.diagnostics.is_empty(), "{:#?}", rep_exp.diagnostics);

    // Fix 7a: tight interval `(100.0, 100.001)` samples interior points and refutes wrong formula.
    let tight_spec = "spec Tight { fn f(x: 1) -> 1 requires: x > 100, x < 100.001 ensures: result == x; }";
    let tight_bad = "implements Tight;\nfn f(x: 1) -> 1 { 2 * x }";
    let rep_tight = verify_against_spec(tight_spec, tight_bad, &[]);
    assert_eq!(rep_tight.status, Status::Rejected);
    assert_eq!(rep_tight.counterexamples.len(), 1);
    let x_ce = rep_tight.counterexamples[0].inputs["x"];
    assert!(x_ce > 100.0 && x_ce < 100.001, "expected x in (100, 100.001), got {x_ce}");

    // Fix 7b: coupled Carnot inequality `tc > 300 K, th > tc` and coupled sum `a + b == 10 m`.
    let carnot_spec = "spec Carnot { fn eta(tc: K, th: K) -> 1 requires: tc > 300 K, th > tc ensures: result > 0; }";
    let carnot_bad = "implements Carnot;\nfn eta(tc: K, th: K) -> 1 { 1 - th / tc }";
    let rep_carnot = verify_against_spec(carnot_spec, carnot_bad, &[]);
    assert_eq!(rep_carnot.status, Status::Rejected);
    assert!(!rep_carnot.counterexamples.is_empty());
    let ce = &rep_carnot.counterexamples[0].inputs;
    assert!(ce["tc"] > 300.0 && ce["th"] > ce["tc"], "invalid Carnot CE: {ce:?}");

    let sum_spec = "spec SumTen { fn total(a: m, b: m) -> m requires: a > 0 m, b > 0 m, a + b == 10 m ensures: result == 10 m; }";
    let sum_bad = "implements SumTen;\nfn total(a: m, b: m) -> m { 2 * (a + b) }";
    let rep_sum = verify_against_spec(sum_spec, sum_bad, &[]);
    assert_eq!(rep_sum.status, Status::Rejected);
    assert!(!rep_sum.counterexamples.is_empty());
}

#[test]
fn derive_justifications_propagation_scoping_gaming_transitive_deriv_and_imports() {
    // Fix 8a: unknown justification and fresh `by: algebra` without prior bindings rejected.
    let bad_just = "derive j(x: 1) -> 1 { step y = x by: nonexistent_law; conclude y }";
    assert_eq!(verify_source(bad_just).status, Status::Rejected);
    let bad_fresh = "derive j(x: 1) -> 1 { step y = x + 1 by: algebra; conclude y }";
    assert_eq!(verify_source(bad_fresh).status, Status::Rejected);

    // Fix 8b: refuted step 0 must not leak into downstream step 1.
    let leak = r#"
derive no_leak(x: 1) -> 1 {
  step a = x / x by: definition;
  step b = a + 1 by: algebra;
  conclude x
}
"#;
    let rep_leak = verify_source(leak);
    assert_eq!(rep_leak.derive_steps[0].status, StepStatus::Refuted);
    assert_eq!(rep_leak.derive_steps[1].status, StepStatus::Refuted);

    // Fix 8c: embedded `derive` sees enclosing `let`, and rejects contracts on embedded `derive`.
    let emb_let = r#"
fn ke(m: kg, v: m/s) -> J {
  let p = m * v;
  derive {
    step ek = p * v / 2 by: definition;
    step    = 0.5 * m * v^2 by: algebra;
    conclude ek
  }
}
"#;
    let rep_let = verify_source(emb_let);
    assert!(rep_let.diagnostics.is_empty(), "{:#?}", rep_let.diagnostics);
    assert!(rep_let.derive_steps.iter().all(|s| s.status == StepStatus::Proved));

    let emb_contract = "fn f(x: 1) -> 1 { derive { requires: x > 0; step a = x by: definition; conclude a } }";
    assert_eq!(verify_source(emb_contract).status, Status::Rejected);

    // Fix 8d: empty 0-step `derive` and dead-let `spec` `derive` gaming rejected.
    let empty_drv = "derive e(x: 1) -> 1 { conclude x }";
    assert_eq!(verify_source(empty_drv).status, Status::Rejected);
    let spec_drv = "spec D { derive f(x: 1) -> 1 ensures: result == 2 * x; }";
    let dead_cand = "implements D;\nfn f(x: 1) -> 1 { let _ = derive { step a = 0 by: definition; conclude a }; 2 * x }";
    let rep_dead = verify_against_spec(spec_drv, dead_cand, &[]);
    assert_eq!(rep_dead.status, Status::Rejected);
    assert!(rep_dead.diagnostics.iter().any(|d| d.error.code() == "E0017"));

    // Fix 8e: transitive derivative binding (`dy = ddt(y); r = dy / y;`) compiles and runs cleanly.
    let trans_ode = r#"
derive decay_ratio(y0: m, k: Hz, t: s) -> m requires: y0 > 0 m, k > 0 Hz {
  step y = y0 * exp(-k * t) by: definition;
  step dy = ddt(y) by: calculus;
  step r = dy / y by: algebra;
  step r == -k by: calculus;
  conclude y
}
"#;
    let rep_trans = verify_source(trans_ode);
    assert!(rep_trans.diagnostics.is_empty(), "{:#?}", rep_trans.diagnostics);
    let mut inputs = BTreeMap::new();
    inputs.insert("y0".into(), RuntimeValue::Scalar(Quantity { value: 2.0, dimension: Dimension::LENGTH }));
    inputs.insert("k".into(), RuntimeValue::Scalar(Quantity { value: 0.5, dimension: Dimension::FREQUENCY }));
    inputs.insert("t".into(), RuntimeValue::Scalar(Quantity { value: 2.0, dimension: Dimension::TIME }));
    let run_out = run_function(trans_ode, "decay_ratio", &inputs, &[]);
    assert!(run_out.diagnostics.is_empty(), "{:#?}", run_out.diagnostics);

    // Fix 9: imported Tier-2 `derive` does not emit Undecided steps with `obligation_index: None`.
    let tmp = std::env::temp_dir().join(format!("arche_imp_derive_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let mod_path = tmp.join("ode_mod.arc");
    let _ = std::fs::write(&mod_path, trans_ode);
    let caller = "import ode_mod;\nfn use_it(t: s) -> m { decay_ratio(2 m, 0.5 Hz, t) }";
    let rep_imp = verify_source_with_paths(caller, std::slice::from_ref(&tmp));
    let _ = std::fs::remove_dir_all(&tmp);
    assert_eq!(rep_imp.status, Status::Verified, "{:#?}", rep_imp);
    assert!(rep_imp.derive_steps.iter().all(|s| s.status != StepStatus::Undecided));
}

#[test]
fn spec_derive_rejects_definition_only_and_noop_chain_cheats() {
    let spec = "spec DoubleSpec { derive dbl(x: 1) -> 1 ensures: result == 2 * x; }";
    let cheats = [
        "implements DoubleSpec;\nderive dbl(x: 1) -> 1 { step y = 2 * x by: definition; conclude y }",
        "implements DoubleSpec;\nderive dbl(x: 1) -> 1 { step y = 2 * x by: definition; step = y by: algebra; conclude y }",
        "implements DoubleSpec;\nderive dbl(x: 1) -> 1 { step y = 2 * x by: definition; step = x * 2 by: algebra; conclude y }",
        "implements DoubleSpec;\nfn dbl(x: 1) -> 1 { derive { step y = 2 * x by: definition; conclude y } }",
        "implements DoubleSpec;\nderive dbl(x: 1) -> 1 { step y = 2 * x by: definition; step y == y by: algebra; conclude y }",
    ];
    for cheat in cheats {
        let rep = verify_against_spec(spec, cheat, &[]);
        assert_eq!(rep.status, Status::Rejected, "cheat unexpectedly passed:\n{cheat}");
        assert!(rep.diagnostics.iter().any(|d| d.error.code() == "E0017"), "{:#?}", rep.diagnostics);
    }
    let legit = "implements DoubleSpec;\nderive dbl(x: 1) -> 1 { step y = x + x by: definition; step = 2 * x by: algebra; conclude y }";
    let rep_ok = verify_against_spec(spec, legit, &[]);
    assert_eq!(rep_ok.status, Status::Verified, "{:#?}", rep_ok.diagnostics);
}
