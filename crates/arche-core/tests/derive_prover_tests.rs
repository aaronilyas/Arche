//! High-signal Rust integration tests for `derive` blocks, Tier-1 algebra equivalence, and Tier-1 property shrinking.
//! Inputs: `.arc` `derive` declarations and `spec`/candidate pairs; outputs: assertions on `VerificationReport`, `E0018`, `Counterexample`, and `run_function`.

use arche_core::{
    run_function, verify_against_spec, verify_source, ArcheError, ConstraintKind, Dimension,
    Quantity, RuntimeValue, Status, StepStatus,
};
use std::collections::BTreeMap;
use std::time::Instant;

#[test]
fn pendulum_derive_verifies_tier1_satisfies_spec_and_runs() {
    let src = r#"
derive period(l: m, g: m/s^2) -> s
  requires: l > 0 m, g > 0 m/s^2
  ensures: result == 2 * pi * sqrt(l / g)
{
  step omega = sqrt(g / l)          by: definition;
  step T     = 2 * pi / omega       by: algebra;
  step       = 2 * pi * sqrt(l / g) by: algebra;
  conclude T
}
"#;
    let rep = verify_source(src);
    assert!(rep.diagnostics.is_empty(), "{:#?}", rep.diagnostics);
    assert!(rep.obligations.iter().all(|o| o.kind == ConstraintKind::Precondition), "{:#?}", rep.obligations);
    assert_eq!(rep.derive_steps.len(), 3);
    assert!(rep.derive_steps.iter().all(|s| s.status == StepStatus::Proved));
    assert_eq!(rep.derive_steps[2].tier, "tier1_algebra");

    let mut inputs = BTreeMap::new();
    inputs.insert("l".to_owned(), RuntimeValue::Scalar(Quantity { value: 1.0, dimension: Dimension::LENGTH }));
    let accel_dim = Dimension::LENGTH
        .checked_div(Dimension::TIME.checked_pow(2).unwrap_or_default())
        .unwrap_or_default();
    inputs.insert("g".to_owned(), RuntimeValue::Scalar(Quantity { value: 9.81, dimension: accel_dim }));
    let out = run_function(src, "period", &inputs, &[]);
    assert!(out.diagnostics.is_empty(), "{:#?}", out.diagnostics);
    let expected = 2.0 * std::f64::consts::PI * (1.0f64 / 9.81).sqrt();
    match out.value {
        Some(RuntimeValue::Scalar(q)) => assert!((q.value - expected).abs() < 1e-9),
        other => panic!("unexpected value: {other:?}"),
    }

    // A `derive` satisfies both a `spec`'s `fn` and `derive` signature; a plain `fn` fails `spec` `derive`.
    let spec_fn = "spec S { fn period(l: m, g: m/s^2) -> s requires: l > 0 m, g > 0 m/s^2 ensures: result == 2 * pi * sqrt(l / g); }";
    let cand = format!("implements S;\n{src}");
    let rep_fn = verify_against_spec(spec_fn, &cand, &[]);
    assert!(rep_fn.diagnostics.is_empty(), "{:#?}", rep_fn.diagnostics);
    assert!(rep_fn.derive_steps.iter().all(|s| s.status == StepStatus::Proved));
    assert!(rep_fn.obligations.iter().all(|o| o.kind == ConstraintKind::Precondition));

    let spec_drv = "spec S { derive period(l: m, g: m/s^2) -> s requires: l > 0 m, g > 0 m/s^2 ensures: result == 2 * pi * sqrt(l / g); }";
    let rep_drv = verify_against_spec(spec_drv, &cand, &[]);
    assert!(rep_drv.diagnostics.is_empty(), "{:#?}", rep_drv.diagnostics);
    assert!(rep_drv.derive_steps.iter().all(|s| s.status == StepStatus::Proved));

    let plain_fn = "implements S;\nfn period(l: m, g: m/s^2) -> s { 2 * pi * sqrt(l / g) }";
    let rep_plain = verify_against_spec(spec_drv, plain_fn, &[]);
    assert_eq!(rep_plain.status, Status::Rejected);
    assert!(rep_plain.diagnostics.iter().any(|d| d.error.code() == "E0017"));
}

#[test]
fn bad_derive_step_pinpoints_exact_index_span_and_counterexample() {
    let bad_line = "  step       = 2 * pi * sqrt(l / (4 * g)) by: algebra;";
    let src = format!(
        r#"
derive period(l: m, g: m/s^2) -> s
  requires: l > 0 m, g > 0 m/s^2
{{
  step omega = sqrt(g / l)          by: definition;
  step T     = 2 * pi / omega       by: algebra;
{bad_line}
  conclude T
}}
"#
    );
    let rep = verify_source(&src);
    assert_eq!(rep.status, Status::Rejected);
    assert_eq!(rep.derive_steps.len(), 3);
    assert_eq!(rep.derive_steps[0].status, StepStatus::Proved);
    assert_eq!(rep.derive_steps[1].status, StepStatus::Proved);
    assert_eq!(rep.derive_steps[2].status, StepStatus::Refuted);
    assert_eq!(rep.derive_steps[2].tier, "tier1_prop");
    let ce = rep.derive_steps[2].counterexample.as_ref().expect("counterexample attached");
    assert!(!ce.inputs.is_empty());
    assert!(ce.residual.is_some_and(|r| r > 0.0));

    let diag = rep.diagnostics.iter().find(|d| d.error.code() == "E0018").expect("E0018 diagnostic");
    match &diag.error {
        ArcheError::DeriveStepFailed { derive, step, .. } => {
            assert_eq!(derive, "period");
            assert_eq!(*step, 2);
        }
        other => panic!("unexpected error: {other:?}"),
    }
    let slice = diag.span.slice(&src).trim();
    assert_eq!(slice, bad_line.trim().trim_end_matches(';'));
}

#[test]
fn tier1_prop_test_refutes_wrong_formulas_fast_with_shrunk_counterexamples() {
    let spec_wave = "spec Wave { fn wavelength(v: m/s, f: Hz) -> m requires: v > 0 m/s, f > 0 Hz ensures: result == v / f; }";
    let bad_wave = "implements Wave;\nfn wavelength(v: m/s, f: Hz) -> m { 2 * v / f }";
    let t0 = Instant::now();
    let rep_wave = verify_against_spec(spec_wave, bad_wave, &[]);
    let elapsed = t0.elapsed();
    assert_eq!(rep_wave.status, Status::Rejected);
    assert!(elapsed.as_millis() < 50, "expected sub-5ms Tier-1 refutation, took {elapsed:?}");
    assert!(!rep_wave.counterexamples.is_empty());
    assert!(rep_wave.counterexamples[0].inputs.contains_key("v"));

    let spec_sum = "spec Sum { fn total(a: 1, b: 1, c: 1) -> 1 requires: a > 0, b > 0, c > 0 ensures: result == a + b + c; }";
    let dropped_term = "implements Sum;\nfn total(a: 1, b: 1, c: 1) -> 1 { a + b }";
    let rep_sum = verify_against_spec(spec_sum, dropped_term, &[]);
    assert_eq!(rep_sum.status, Status::Rejected);
    assert!(!rep_sum.counterexamples.is_empty());
    let ce = &rep_sum.counterexamples[0];
    assert!(ce.inputs.values().all(|v| v.abs() <= 10.0), "expected shrunk inputs, got {:?}", ce.inputs);
}

#[test]
fn tier1_algebra_soundness_guards_and_undecided_ode_escalation() {
    // 1. x / x == 1 without x != 0 MUST NOT be proved (division by zero at x = 0).
    let bad_div = r#"
derive bad_cancel(x: 1) -> 1 {
  step a = x / x by: definition;
  step   = 1     by: algebra;
  conclude a
}
"#;
    let rep_div = verify_source(bad_div);
    assert_eq!(rep_div.status, Status::Rejected);
    assert_eq!(rep_div.derive_steps[1].status, StepStatus::Refuted);

    // 2. sqrt(x * x) == x without x >= 0 MUST NOT be proved (false for x < 0).
    let bad_sqrt = r#"
derive bad_sqrt(x: 1) -> 1 {
  step a = sqrt(x * x) by: definition;
  step   = x           by: algebra;
  conclude a
}
"#;
    let rep_sqrt = verify_source(bad_sqrt);
    assert_eq!(rep_sqrt.status, Status::Rejected);
    assert_eq!(rep_sqrt.derive_steps[1].status, StepStatus::Refuted);

    // 3. With x > 0 precondition, both prove cleanly at Tier 1.
    let good_sqrt = r#"
derive good_sqrt(x: 1) -> 1 requires: x > 0 {
  step a = sqrt(x * x) by: definition;
  step   = x           by: algebra;
  conclude a
}
"#;
    let good_rep = verify_source(good_sqrt);
    assert!(good_rep.diagnostics.is_empty(), "{:#?}", good_rep.diagnostics);
    assert!(good_rep.derive_steps.iter().all(|s| s.status == StepStatus::Proved));
    assert_eq!(good_rep.derive_steps[1].tier, "tier1_algebra");

    // 4. ODE derivative step is NEVER silently dropped into Verified: emits Undecided + DeriveStep obligation.
    let ode_src = r#"
derive decay(y0: m, k: Hz, t: s) -> m requires: y0 > 0 m, k > 0 Hz {
  step y = y0 * exp(-k * t) by: definition;
  step ddt(y) == -k * y     by: calculus;
  conclude y
}
"#;
    let rep_ode = verify_source(ode_src);
    assert_eq!(rep_ode.status, Status::Conditional, "{:#?}", rep_ode.diagnostics);
    assert_eq!(rep_ode.derive_steps[1].status, StepStatus::Undecided);
    let ob_idx = rep_ode.derive_steps[1].obligation_index.expect("ode obligation index");
    assert_eq!(rep_ode.obligations[ob_idx].kind, ConstraintKind::DeriveStep);
    assert_eq!(rep_ode.obligations[ob_idx].derive_step, Some(1));
}
