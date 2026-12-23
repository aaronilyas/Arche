use arche_core::ast::{CmpOp, ExprKind, Item};
use arche_core::units::{Dimension, LENGTH, MASS};
use arche_core::{parse, verify_source, ArcheError, Diagnostic, Status, VerificationReport};

/// A membrane diffusion model whose `params:` clause is filled in by each test.
fn membrane(params: &str) -> String {
    format!(
        "trait HasDiffusion {{ D: m^2/s; c: mol/m^3; }}
trait Conserves {{ J: mol/m^2/s; }}
field ContinuumField : HasDiffusion + Conserves {{
    regime: length_scale > 1e-8 m;
}}
system Membrane : ContinuumField {{
    params: {params};
    eq: ddt(c) = D * laplacian(c);
    eq: ddt(c) + div(J) = 0;
}}
"
    )
}

fn only_error(report: &VerificationReport) -> &Diagnostic {
    assert_eq!(report.status, Status::Rejected);
    assert_eq!(report.diagnostics.len(), 1, "{:#?}", report.diagnostics);
    &report.diagnostics[0]
}

fn line_column(diagnostic: &Diagnostic) -> (usize, usize) {
    (diagnostic.span.start.line, diagnostic.span.start.column)
}

#[test]
fn valid_source_parses_to_flat_ast() {
    let source = "field F : A + B { regime: 1 nm < L < 1 m && -x^2 <= 2 J/(mol*K); }";
    let outcome = parse(source);
    assert_eq!(outcome.diagnostics, []);
    let [Item::Field(field)] = outcome.program.items.as_slice() else {
        panic!("expected one field, got {:#?}", outcome.program);
    };
    let traits: Vec<_> = field.traits.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(traits, ["A", "B"]);

    let regimes: Vec<_> = field
        .regimes
        .iter()
        .map(|c| (c.op, c.span.slice(source)))
        .collect();
    let expected = [
        (CmpOp::Lt, "1 nm < L"),
        (CmpOp::Lt, "L < 1 m"),
        (CmpOp::Le, "-x^2 <= 2 J/(mol*K)"),
    ];
    assert_eq!(regimes, expected);
    assert!(matches!(field.regimes[2].lhs.kind, ExprKind::Neg(_)));
    let ExprKind::Literal { unit, .. } = &field.regimes[2].rhs.kind else {
        panic!("a number with its unit must be one literal");
    };
    let factors = unit.iter().flat_map(|unit| &unit.factors);
    let factors: Vec<_> = factors
        .map(|f| (f.symbol.name.as_str(), f.exponent))
        .collect();
    assert_eq!(factors, [("J", 1), ("mol", -1), ("K", -1)]);
}

#[test]
fn syntax_errors_are_located_and_recovered_from() {
    let source =
        "trait A { x m; y: s; }\nfield F : A { regime: x >; }\nsystem S : F { params: x = 1 m; }";
    let outcome = parse(source);
    assert_eq!(outcome.program.items.len(), 3);
    let Item::Trait(decl) = &outcome.program.items[0] else {
        panic!("expected the trait to survive its faulty clause");
    };
    assert_eq!(decl.quantities[0].name.name, "y");

    let report = verify_source(source);
    assert_eq!(report.status, Status::Rejected);
    let found: Vec<_> = report
        .diagnostics
        .iter()
        .map(|d| (d.error.code(), line_column(d)))
        .collect();
    assert_eq!(found, [("E0001", (1, 13)), ("E0001", (2, 26))]);

    // Hostile nesting must be reported, not overflow the stack.
    let nested = format!(
        "field F {{ regime: {}x > 0; }}\ntrait T {{}}",
        "(".repeat(100_000)
    );
    let outcome = parse(&nested);
    assert_eq!(outcome.diagnostics.len(), 1);
    assert!(matches!(outcome.program.items.last(), Some(Item::Trait(_))));
}

#[test]
fn unit_mismatch_in_equation() {
    let source = membrane("length_scale = 1e-6 m").replace("laplacian(c)", "grad(c)");
    let report = verify_source(&source);
    let diagnostic = only_error(&report);
    assert_eq!(
        diagnostic.error,
        ArcheError::UnitMismatch {
            operation: "=".to_owned(),
            expected: Dimension::new([-3, 0, -1, 0, 0, 1, 0]),
            found: Dimension::new([-2, 0, -1, 0, 0, 1, 0]),
            distance: 1,
        }
    );
    assert_eq!(diagnostic.error.code(), "E0002");
    assert_eq!(diagnostic.span.slice(&source), "D * grad(c)");
    assert_eq!(line_column(diagnostic), (8, 18));
}

#[test]
fn missing_trait() {
    let source = membrane("length_scale = 1e-6 m").replace("+ Conserves", "+ Conserved");
    let report = verify_source(&source);
    let diagnostic = only_error(&report);
    assert_eq!(
        diagnostic.error,
        ArcheError::TraitMissing {
            target: "ContinuumField".to_owned(),
            missing_trait: "Conserved".to_owned(),
        }
    );
    assert_eq!(line_column(diagnostic), (3, 39));
}

#[test]
fn static_regime_pass() {
    for params in ["length_scale = 1e-6 m", "R = 1 µm, length_scale = R / 2"] {
        let report = verify_source(&membrane(params));
        assert_eq!(report.status, Status::Verified, "{report:#?}");
        assert_eq!(report.system_equations.len(), 1);
        assert_eq!(report.system_equations[0].relations.len(), 2);
    }
}

#[test]
fn static_regime_violation() {
    // `10 nm` lies on the strict bound; rounding in the conversion must not let it pass.
    for params in ["length_scale = 2e-9 m", "length_scale = 10 nm"] {
        let source = membrane(params);
        let report = verify_source(&source);
        let diagnostic = only_error(&report);
        assert_eq!(diagnostic.error.code(), "E0004");
        assert!(matches!(
            &diagnostic.error,
            ArcheError::RegimeViolated { regime, .. } if regime == "length_scale > 1e-8 m"
        ));
        assert_eq!(diagnostic.span.slice(&source), params);
        assert_eq!(line_column(diagnostic), (7, 13));
        assert_eq!(diagnostic.related.map(|span| span.start.line), Some(4));
        assert_eq!(verify_source(&source), report);
    }
}

#[test]
fn symbolic_regime_emits_obligation() {
    let source = membrane("R: m, shape = 2, length_scale = shape * R");
    let report = verify_source(&source);
    assert_eq!(report.status, Status::Conditional);
    assert_eq!(report.diagnostics, []);
    let [obligation] = report.obligations.as_slice() else {
        panic!("expected one obligation, got {:#?}", report.obligations);
    };
    assert_eq!(obligation.system, "Membrane");
    assert_eq!(obligation.regime, "length_scale > 1e-8 m");
    assert_eq!(obligation.unknowns, ["length_scale"]);
    assert_eq!(obligation.bindings["shape"].value, 2.0);
    assert_eq!(obligation.equations[0], "length_scale = shape * R");
    assert_eq!(obligation.equations.len(), 3);

    // Oracles get the same relations without units or syntax to parse.
    assert_eq!(obligation.assumptions.len(), 3);
    let json = serde_json::json!({
        "lhs": [{"Quantity": "length_scale"}],
        "op": "Gt",
        "rhs": [{"Number": 1e-8}, {"Number": 1.0}, "Mul"],
    });
    assert_eq!(serde_json::to_value(&obligation.goal).unwrap(), json);
}

#[test]
fn undecidable_regimes_never_pass() {
    // Neither a misspelled, a wrongly dimensioned, nor an undefined parameter may satisfy a regime.
    let cases = [
        ("lenght_scale = 1e-6 m", "E0007"),
        ("length_scale = 1e-6", "E0002"),
        ("length_scale = 1 m / 0", "E0009"),
    ];
    for (params, code) in cases {
        let report = verify_source(&membrane(params));
        assert_eq!(only_error(&report).error.code(), code, "{params}");
    }
    let json = serde_json::to_string(&verify_source(&membrane("length_scale = 2 kg")));
    let report: VerificationReport = serde_json::from_str(&json.expect("report must serialize"))
        .expect("report must deserialize");
    assert_eq!(
        only_error(&report).error,
        ArcheError::UnitMismatch {
            operation: ">".to_owned(),
            expected: MASS,
            found: LENGTH,
            distance: 2,
        }
    );
}

#[test]
fn cancellation_superluminal_and_standalone_field_soundness() {
    // Stale cancellation magnitude must not swallow subsequent terms.
    let cancel = "field F { x: m; regime: (1e13 m - 1e13 m) + 5 m == 0 m; }
                  system S : F { params: x = 1 m; }";
    assert_eq!(only_error(&verify_source(cancel)).error.code(), "E0004");

    // A 0.2 mm/s superluminal violation must not pass `<=`.
    let superluminal = "field Rel { v: m/s; regime: v <= 299792458 m/s; }
                        system Ship : Rel { params: v = 299792458.0002 m/s; }";
    assert_eq!(
        only_error(&verify_source(superluminal)).error.code(),
        "E0004"
    );

    // Unit-conversion equality still holds at the boundary.
    let boundary_eq = "field F { L: m; regime: L == 1e-8 m; }
                       system S : F { params: L = 10 nm; }";
    assert_eq!(verify_source(boundary_eq).status, Status::Verified);

    // Standalone fields surface concrete Violated and Undefined regimes without duplicating on systems.
    let impossible = "field Impossible { regime: 1 m > 2 m; }";
    assert_eq!(only_error(&verify_source(impossible)).error.code(), "E0004");
    let with_system = format!("{impossible}\nsystem S : Impossible {{}}");
    assert_eq!(
        only_error(&verify_source(&with_system)).error.code(),
        "E0004"
    );
    let div_zero = "field DivZero { regime: 1 / 0 > 0; }\nsystem S : DivZero {}";
    assert_eq!(only_error(&verify_source(div_zero)).error.code(), "E0009");
}

#[test]
fn bare_zero_wildcard_clamped_in_multiplicative_ops() {
    let cases = [
        "field F {} system S : F { eq: (0 + 0) * 1 kg = 1 m; }",
        "field F {} system S : F { eq: abs(0) * 1 kg = 1 m; }",
        "field F { v: vec3<m>; } system S : F { eq: dot([0, 0, 0], v) + 1 kg = 2 kg; }",
        "field F { v: vec3<m>; w: vec3<N>; } system S : F { eq: cross([0, 0, 0], v) + w = w; }",
    ];
    for source in cases {
        assert_eq!(
            only_error(&verify_source(source)).error.code(),
            "E0002",
            "{source}"
        );
    }
}
