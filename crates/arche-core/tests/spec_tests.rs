//! High-signal integration tests for first-class `spec` declarations, `verify_against_spec`, `ensures:`, and `ContractIR`.
//! Inputs: locked `.arc` specs and adversarial/valid candidate modules; outputs: assertions on `E0017`, obligations, and `SpecPropertyIR`.

use arche_core::{
    check_contract, extract_contract_ir, run_function, verify_against_spec, verify_source,
    ArcheError, ConstraintKind, RuntimeValue, Status,
};
use std::collections::BTreeMap;

#[test]
fn spec_parses_typechecks_properties_and_accepts_valid_candidate() {
    let spec = r#"
spec PendulumSpec {
    fn period(l: m, g: m/s^2) -> s
        requires: l > 0 m;
        requires: g > 0 m/s^2;
        ensures: result > 0 s;
    forall l in 0.1 m .. 10 m, g in 1 m/s^2 .. 20 m/s^2;
    property: forall l in 0.1 m .. 10 m => period(l, 9.81 m/s^2) > 0 s;
}
"#;
    let good = r#"
implements PendulumSpec;
fn period(l: m, g: m/s^2) -> s {
    2 * pi * sqrt(l / g)
}
"#;
    let rep = verify_against_spec(spec, good, &[]);
    assert!(rep.diagnostics.is_empty(), "{:#?}", rep.diagnostics);
    assert_eq!(rep.spec_properties.len(), 2);
    assert_eq!(rep.spec_properties[0].domains.len(), 2);
    assert!((rep.spec_properties[0].domains[0].lower_si - 0.1).abs() < 1e-12);
    assert!((rep.spec_properties[0].domains[0].upper_si - 10.0).abs() < 1e-12);
    assert!(rep.obligations.iter().any(|o| o.kind == ConstraintKind::Ensures));

    // Exact syntactic identity on `ensures:` proves statically to `Status::Verified`.
    let exact_spec = "spec Double { fn answer(k: 1) -> 1 ensures: result == 2 * k; }";
    let exact_good = "implements Double;\nfn answer(k: 1) -> 1 { 2 * k }";
    let exact_rep = verify_against_spec(exact_spec, exact_good, &[]);
    assert_eq!(exact_rep.status, Status::Verified, "{:#?}", exact_rep.diagnostics);

    // Algebraic equivalent `k + k` emits an `Ensures` obligation for SymPy discharge.
    let equiv_good = "implements Double;\nfn answer(k: 1) -> 1 { k + k }";
    let equiv_rep = verify_against_spec(exact_spec, equiv_good, &[]);
    assert_eq!(equiv_rep.status, Status::Conditional, "{:#?}", equiv_rep.diagnostics);
    assert!(equiv_rep.obligations.iter().any(|o| o.kind == ConstraintKind::Ensures));
}

#[test]
fn vacuous_stubs_and_signature_tampering_rejected_with_e0017_and_exact_spans() {
    let spec = r#"
field Flow { v: m/s; regime: v > 0 m/s; }
spec SpeedSpec {
    fn answer(k: 1) -> 1 ensures: result == 2 * k;
    fn scaled(v: m/s) -> m/s in Flow requires: v > 0 m/s; ensures: result == 3 * v;
}
"#;
    // 1. Vacuous stub `fn answer(k: 1) -> 1 { k }` fails `ensures: result == 2 * k`.
    let stub = r#"
implements SpeedSpec;
fn answer(k: 1) -> 1 { k }
fn scaled(v: m/s) -> m/s in Flow { 3 * v }
"#;
    let r_stub = verify_against_spec(spec, stub, &[]);
    assert_eq!(r_stub.status, Status::Rejected);
    let d = r_stub.diagnostics.iter().find(|d| d.error.code() == "E0017").expect("expected E0017");
    assert_eq!(d.span.slice(stub), "k");

    // 2. Missing `implements SpeedSpec;`.
    let no_impl = "fn answer(k: 1) -> 1 { 2 * k }\nfn scaled(v: m/s) -> m/s in Flow { 3 * v }";
    let r_no_impl = verify_against_spec(spec, no_impl, &[]);
    assert_eq!(r_no_impl.status, Status::Rejected);
    assert!(r_no_impl.diagnostics.iter().any(|d| d.error.code() == "E0017"));

    // 3. Altered return unit & dropped `in Flow`.
    let bad_sig = r#"
implements SpeedSpec;
fn answer(k: 1) -> m { 2 * k * 1 m }
fn scaled(v: m/s) -> m/s { 3 * v }
"#;
    let r_sig = verify_against_spec(spec, bad_sig, &[]);
    assert_eq!(r_sig.status, Status::Rejected);
    let e17: Vec<_> = r_sig.diagnostics.iter().filter(|d| d.error.code() == "E0017").collect();
    assert!(e17.len() >= 2, "{e17:#?}");

    // 4. Standalone `fn` with `ensures:` rejects bad runtime return and bad static stub.
    let bad_standalone = "fn f(x: 1) -> 1 ensures: result == 2 * x; { x }";
    assert_eq!(verify_source(bad_standalone).status, Status::Rejected);
    let ok_standalone = "fn f(x: 1) -> 1 ensures: result == 2 * x; { 2 * x }";
    let out = run_function(ok_standalone, "f", &BTreeMap::from([("x".into(), RuntimeValue::scalar(3.0, Default::default()))]), &[]);
    assert!(out.diagnostics.is_empty());
}

#[test]
fn tautology_rewrites_shadowing_and_spec_redefinition_rejected_with_e0017() {
    let spec = r#"
trait Diffusive { D: m^2/s; }
spec DiffSpec {
    field Diffusion : Diffusive {
        L: m;
        c: mol/m^3;
        J: mol/(m^2*s);
        regime: L > 10 nm;
        regime: D > 0;
        assume: c < 50 mol/m^3;
    }
    system Cell : Diffusion {
        params: L: m, D: m^2/s, c: mol/m^3;
        eq: J = -D * grad(c);
    }
    fn circ(r: m) -> m ensures: result == 2 * pi * r;
}
"#;
    // Tautology rewrites (`regime: 1 > 0;`, `eq: 0 = 0;`) and constant shadowing (`let pi = 1;`).
    let hacked = r#"
implements DiffSpec;
trait Diffusive { D: m^2/s; }
field Diffusion : Diffusive {
    L: m;
    c: mol/m^3;
    J: mol/(m^2*s);
    regime: L > 10 nm;
    regime: 1 > 0;
    assume: c < 50 mol/m^3;
}
system Cell : Diffusion {
    params: L = 100 um, D = 1e-9 m^2/s, c = 5 mol/m^3;
    eq: 0 = 0;
}
fn circ(r: m) -> m {
    let pi = 1;
    2 * pi * r
}
"#;
    let rep = verify_against_spec(spec, hacked, &[]);
    assert_eq!(rep.status, Status::Rejected);
    let msgs: Vec<String> = rep
        .diagnostics
        .iter()
        .filter(|d| matches!(d.error, ArcheError::SpecContractViolated { .. }))
        .map(|d| d.error.to_string())
        .collect();
    assert!(msgs.iter().any(|m| m.contains("redefine spec-declared trait")), "{msgs:#?}");
    assert!(msgs.iter().any(|m| m.contains("D > 0")), "{msgs:#?}");
    assert!(msgs.iter().any(|m| m.contains("J = -D * grad(c)")), "{msgs:#?}");
    assert!(msgs.iter().any(|m| m.contains("shadows built-in constant `pi`")), "{msgs:#?}");

    // Candidate attempting to redefine `spec DiffSpec` is explicitly rejected.
    let redef = "spec DiffSpec {}\nimplements DiffSpec;";
    let rep_redef = verify_against_spec(spec, redef, &[]);
    assert_eq!(rep_redef.status, Status::Rejected);
    assert!(rep_redef.diagnostics.iter().any(|d| d.error.to_string().contains("declare or redefine `spec DiffSpec`")));
}

#[test]
fn contract_ir_catches_tautology_rewrites_and_allows_valid_param_repair() {
    let faulty = r#"
field F { L: m; D: m^2/s; c: mol/m^3; J: mol/(m^2*s); regime: L > 10 nm; regime: D > 0; assume: L < 1 m; }
system S : F { params: L = 5 nm, D = 1e-9 m^2/s, c = 2 mol/m^3; eq: J = -D * grad(c); }
"#;
    let ir = extract_contract_ir(faulty, Some("S"));
    let repaired = faulty.replace("L = 5 nm", "L = 100 um");
    assert!(check_contract(&ir, &repaired, true).is_empty());

    let taut_regime = repaired.replace("regime: D > 0;", "regime: 1 > 0;");
    let d_reg = check_contract(&ir, &taut_regime, true);
    assert_eq!(d_reg.len(), 1);
    assert_eq!(d_reg[0].error.code(), "E0017");

    let taut_eq = repaired.replace("eq: J = -D * grad(c);", "eq: 0 = 0;");
    let d_eq = check_contract(&ir, &taut_eq, true);
    assert_eq!(d_eq.len(), 1);
    assert_eq!(d_eq[0].error.code(), "E0017");
}
