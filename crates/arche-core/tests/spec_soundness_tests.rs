//! Adversarial soundness regression tests covering all 9 locked-spec, probing, shadowing, interface, and ContractIR fixes.
//! Inputs: locked specs, adversarial/valid candidates, and `ContractIR` tasks; outputs: assertions on `E0017`, obligations, and spans.

use arche_core::{check_contract, extract_contract_ir, verify_against_spec, ConstraintKind, Status};

#[test]
fn ensures_never_silently_verifies_on_irreducible_runtime_error_or_undefined() {
    let spec = "spec S { fn answer(x: m) -> m requires: x > 0 m; ensures: result == 2 * x; }";

    // 1. Infinite loop (fuel exhaustion) on valid input is a violation, never skipped.
    let loop_cand = "implements S;\nfn answer(x: m) -> m { while x == x {} 0 m }";
    let rep_loop = verify_against_spec(spec, loop_cand, &[]);
    assert_eq!(rep_loop.status, Status::Rejected);
    assert!(rep_loop.diagnostics.iter().any(|d| d.error.code() == "E0017"));

    // 2. Division by zero (`Verdict::Undefined`) is rejected with E0017.
    let div0_cand = "implements S;\nfn answer(x: m) -> m { 1 m / 0 }";
    let rep_div0 = verify_against_spec(spec, div0_cand, &[]);
    assert_eq!(rep_div0.status, Status::Rejected);
    assert!(rep_div0.diagnostics.iter().any(|d| d.error.code() == "E0017"));

    // 3. Hardcoded 5-value table bypass fails multi-scale probing.
    let table_cand = "implements S;\nfn answer(x: m) -> m { if x == 1 m || x == 2 m || x == 0.5 m || x == 3 m || x == -1 m { 2 * x } else { 0 m } }";
    let rep_table = verify_against_spec(spec, table_cand, &[]);
    assert_eq!(rep_table.status, Status::Rejected);
    assert!(rep_table.diagnostics.iter().any(|d| d.error.code() == "E0017"));

    // 4. Sneaky irreducible body that passes probes NEVER silently becomes Status::Verified.
    let sneaky = "implements S;\nfn answer(x: m) -> m { if x == 987654321 m { 0 m } else { 2 * x } }";
    let rep_sneaky = verify_against_spec(spec, sneaky, &[]);
    assert_eq!(rep_sneaky.status, Status::Conditional);
    assert!(rep_sneaky.obligations.iter().any(|o| o.kind == ConstraintKind::Ensures));
    let ob = rep_sneaky.obligations.iter().find(|o| o.kind == ConstraintKind::Ensures).expect("ensures obligation");
    assert!(ob.span.start.offset >= sneaky.find("if ").expect("if body"));
    assert_eq!(ob.regime_span, ob.span);
}

#[test]
fn in_field_narrowing_and_contract_ir_decoy_items_rejected() {
    // Fix 3: candidate adding extra regime onto spec-required field + returning wrong body.
    let spec = r#"
spec FlowSpec {
    field Flow { v: m/s; regime: v > 0 m/s; }
    fn scaled(v: m/s) -> m/s in Flow ensures: result > 0 m/s;
}
"#;
    let narrowed = r#"
implements FlowSpec;
field Flow { v: m/s; regime: v > 0 m/s; regime: v < 0 m/s; }
fn scaled(v: m/s) -> m/s in Flow { -v }
"#;
    let rep = verify_against_spec(spec, narrowed, &[]);
    assert_eq!(rep.status, Status::Rejected);
    let e17: Vec<String> = rep.diagnostics.iter().filter(|d| d.error.code() == "E0017").map(|d| d.error.to_string()).collect();
    assert!(e17.iter().any(|m| m.contains("alters or adds beyond spec")), "{e17:#?}");
    assert!(e17.iter().any(|m| m.contains("postcondition")), "{e17:#?}");

    // Fix 4: ContractIR rejects moving regime to field Decoy, eq to system Decoy, or decoupling system : Field.
    let task = r#"
field F { L: m; D: m^2/s; c: mol/m^3; J: mol/(m^2*s); regime: L > 10 nm; regime: D > 0; }
system S : F { params: L = 5 nm, D = 1e-9 m^2/s, c = 2 mol/m^3; eq: J = -D * grad(c); }
"#;
    let ir = extract_contract_ir(task, Some("S"));
    let decoy_field = r#"
field Decoy { L: m; D: m^2/s; regime: L > 10 nm; regime: D > 0; }
field F { L: m; D: m^2/s; c: mol/m^3; J: mol/(m^2*s); }
system S : F { params: L = 5 nm, D = 1e-9 m^2/s, c = 2 mol/m^3; eq: J = -D * grad(c); }
"#;
    assert!(!check_contract(&ir, decoy_field, false).is_empty());
    assert!(!check_contract(&ir, decoy_field, true).is_empty());

    let decoy_sys = r#"
field F { L: m; D: m^2/s; c: mol/m^3; J: mol/(m^2*s); regime: L > 10 nm; regime: D > 0; }
system Decoy : F { params: L = 100 um, D = 1e-9 m^2/s, c = 2 mol/m^3; eq: J = -D * grad(c); }
system S : F { params: L = 100 um, D = 1e-9 m^2/s, c = 2 mol/m^3; }
"#;
    assert!(!check_contract(&ir, decoy_sys, false).is_empty());

    let decoupled = r#"
field F { L: m; D: m^2/s; c: mol/m^3; J: mol/(m^2*s); regime: L > 10 nm; regime: D > 0; }
field Clean { L: m; D: m^2/s; c: mol/m^3; J: mol/(m^2*s); }
system S : Clean { params: L = 5 nm, D = 1e-9 m^2/s, c = 2 mol/m^3; eq: J = -D * grad(c); }
"#;
    assert!(!check_contract(&ir, decoupled, false).is_empty());
}

#[test]
fn expr_if_match_shadowing_top_level_consts_and_cross_category_collisions_rejected() {
    let spec = r#"
field F { r: m; }
system Ref : F { params: r = 1 m; eq: r = pi * 1 m; }
fn helper(r: m) -> m { 2 * pi * r }
spec ShadowSpec {
    fn area(r: m) -> m^2 ensures: result == pi * r^2;
}
"#;
    let if_shadow = "implements ShadowSpec;\nfn area(r: m) -> m^2 { if true { let pi = 0; pi * r^2 } else { 0 m^2 } }";
    let rep_if = verify_against_spec(spec, if_shadow, &[]);
    assert_eq!(rep_if.status, Status::Rejected);
    assert!(rep_if.diagnostics.iter().any(|d| d.error.to_string().contains("shadows built-in constant `pi`")));

    let match_shadow = "implements ShadowSpec;\nfn area(r: m) -> m^2 { let k: int = 1; match k { pi => 0 m^2 } }";
    let rep_match = verify_against_spec(spec, match_shadow, &[]);
    assert_eq!(rep_match.status, Status::Rejected);
    assert!(rep_match.diagnostics.iter().any(|d| d.error.to_string().contains("shadows built-in constant `pi`")));

    // Cross-category collision: candidate `fn Ref` collides with spec's top-level `system Ref`.
    let collide = "implements ShadowSpec;\nfn Ref(x: 1) -> 1 { x }\nfn area(r: m) -> m^2 { pi * r^2 }";
    let rep_col = verify_against_spec(spec, collide, &[]);
    assert_eq!(rep_col.status, Status::Rejected);
    assert!(rep_col.diagnostics.iter().any(|d| d.error.code() == "E0017" && d.error.to_string().contains("collides")));

    // Top-level spec `fn` constant (`c`) is protected even if not inside `spec {}`.
    let top_fn_spec = "fn speed_ref(t: s) -> m { c * t }\nspec TopConst { fn dist(t: s) -> m; }";
    let top_shadow = "implements TopConst;\nfn dist(t: s) -> m { let c = 1 m/s; c * t }";
    let rep_top = verify_against_spec(top_fn_spec, top_shadow, &[]);
    assert_eq!(rep_top.status, Status::Rejected);
    assert!(rep_top.diagnostics.iter().any(|d| d.error.to_string().contains("shadows built-in constant `c`")));
}

#[test]
fn diagram_network_system_property_and_conservation_tightening() {
    // 1. Diagram: stripping `: Conserves`, changing port, or rewiring port rejected.
    let diag_spec = r#"
trait Conserves { I: A; }
spec DSpec {
    diagram D {
        node a (out p: A, out q: A);
        node j : Conserves (in i: A, out o: A);
        node b (in x: A);
        wire a.p -> j.i;
        wire j.o -> b.x;
    }
}
"#;
    let diag_bad = r#"
implements DSpec;
diagram D {
    node a (out p: A, out q: A);
    node j (in i: A, out o: A);
    node b (in x: A);
    wire a.q -> j.i;
    wire j.o -> b.x;
}
"#;
    let rep_d = verify_against_spec(diag_spec, diag_bad, &[]);
    assert_eq!(rep_d.status, Status::Rejected);
    let dmsgs: Vec<String> = rep_d.diagnostics.iter().filter(|d| d.error.code() == "E0017").map(|d| d.error.to_string()).collect();
    assert!(dmsgs.iter().any(|m| m.contains("missing required trait `Conserves`")), "{dmsgs:#?}");
    assert!(dmsgs.iter().any(|m| m.contains("missing required wire")), "{dmsgs:#?}");

    // 2. Network: altering species formula, dropping param, or altering reaction rejected.
    let net_spec = r#"
spec NSpec {
    network N {
        species A = H2O;
        species B = H2O;
        params: k: 1/s;
        rxn r1: A -> B [kf = k];
        require: element_balance;
    }
}
"#;
    let net_bad = r#"
implements NSpec;
network N {
    species A = CO2;
    species B = CO2;
    rxn r1: 2 A -> B;
    require: element_balance;
}
"#;
    let rep_n = verify_against_spec(net_spec, net_bad, &[]);
    assert_eq!(rep_n.status, Status::Rejected);
    let nmsgs: Vec<String> = rep_n.diagnostics.iter().filter(|d| d.error.code() == "E0017").map(|d| d.error.to_string()).collect();
    assert!(nmsgs.iter().any(|m| m.contains("species `A`")), "{nmsgs:#?}");
    assert!(nmsgs.iter().any(|m| m.contains("missing required param `k`")), "{nmsgs:#?}");
    assert!(nmsgs.iter().any(|m| m.contains("reaction `r1`")), "{nmsgs:#?}");

    // 3. System inferred param type mismatch when candidate omits `: type`.
    let sys_spec = "field F { x: m; }\nspec SysSpec { system S : F { params: extra: m; } }";
    let sys_bad = "implements SysSpec;\nsystem S : F { params: x = 1 m, extra = 5 s; }";
    let rep_s = verify_against_spec(sys_spec, sys_bad, &[]);
    assert_eq!(rep_s.status, Status::Rejected);
    assert!(rep_s.diagnostics.iter().any(|d| d.error.code() == "E0017" && d.error.to_string().contains("param `extra` type")));

    // 4. Property runtime error fails loudly (never silently skipped).
    let prop_spec = "spec PSpec { fn f(x: m) -> m; property: forall x in 1 m .. 5 m => f(x) > 0 m; }";
    let prop_loop = "implements PSpec;\nfn f(x: m) -> m { while x == x {} 1 m }";
    let rep_p = verify_against_spec(prop_spec, prop_loop, &[]);
    assert_eq!(rep_p.status, Status::Rejected);
    assert!(rep_p.diagnostics.iter().any(|d| d.error.code() == "E0017" && d.error.to_string().contains("runtime error")));

    // 5. Conservation rejects unused dummy field `energy: J` and accepts real system equation.
    let cons_spec = "spec CSpec { conservation: energy; }";
    let dummy = "implements CSpec;\nfield Dummy { energy: J; }";
    assert_eq!(verify_against_spec(cons_spec, dummy, &[]).status, Status::Rejected);
    let real_sys = "implements CSpec;\nfield F { energy: J; }\nsystem S : F { params: energy: J; eq: ddt(energy) = 0 J/s; }";
    assert_eq!(verify_against_spec(cons_spec, real_sys, &[]).status, Status::Verified);

    // 6. Spec law over equation-defined quantity carries system equations into OracleObligation.
    let law_spec = "field Mech { m: kg; v: m/s; E: J; }\nspec LawSpec { invariant: E >= 0 J; }";
    let law_cand = "implements LawSpec;\nsystem S : Mech { params: m = 2 kg, v: m/s; eq: E = 0.5 * m * v^2; }";
    let rep_l = verify_against_spec(law_spec, law_cand, &[]);
    assert!(rep_l.diagnostics.is_empty(), "{:#?}", rep_l.diagnostics);
    assert_eq!(rep_l.obligations.len(), 1);
    assert!(!rep_l.obligations[0].assumptions.is_empty(), "expected system equations in spec law obligation");
}
