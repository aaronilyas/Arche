//! Tests of the lowered systems in reports, which simulators execute.
//! Inputs: `.arc` source `&str`s; outputs: assertions on `SystemEquations` in `VerificationReport`.

use arche_core::ast::CmpOp;
use arche_core::units::Dimension;
use arche_core::{verify_source, ConstraintKind, Instruction, Status};

const SOURCE: &str = "field F { L: m; k: 1/m; regime: 1 nm < L < 1 m; assume: k * L < 0.1; }
system Static : F { params: r = 1 µm, L = 2 * r; }
system Open : F { params: L = 2 µm; eq: k * L = 1; }";

#[test]
fn every_system_carries_all_constraints_even_decided_ones() {
    let report = verify_source(SOURCE);
    assert_eq!(report.status, Status::Conditional);
    // Only the assumption is undecided, but simulation can leave any of the constraints.
    assert_eq!(report.obligations.len(), 2);
    assert_eq!(report.system_equations.len(), 2);
    for system in &report.system_equations {
        let found: Vec<_> = system
            .constraints
            .iter()
            .map(|c| (c.text.as_str(), c.kind, c.relation.op, c.span.slice(SOURCE)))
            .collect();
        let regime = ConstraintKind::Regime;
        let assumption = ConstraintKind::Assumption;
        let expected = [
            ("1 nm < L", regime, CmpOp::Lt, "1 nm < L"),
            ("L < 1 m", regime, CmpOp::Lt, "L < 1 m"),
            ("k * L < 0.1", assumption, CmpOp::Lt, "k * L < 0.1"),
        ];
        assert_eq!(found, expected);
        let wavenumber = Some(Dimension::new([-1, 0, 0, 0, 0, 0, 0]));
        assert_eq!(system.symbolic.get("k"), Some(&wavenumber));
    }

    // A violated regime is an error, but the system can still be simulated.
    let violated = verify_source(&SOURCE.replace("r = 1 µm", "r = 1 m"));
    assert_eq!(violated.status, Status::Rejected);
    assert_eq!(violated.system_equations[0].constraints.len(), 3);
}

#[test]
fn definitions_of_known_parameters_are_kept_apart_from_equations() {
    let report = verify_source(SOURCE);
    let [fixed, open] = report.system_equations.as_slice() else {
        panic!("expected two systems, got {:#?}", report.system_equations);
    };
    assert!(fixed.relations.is_empty() && open.definitions.is_empty());
    assert_eq!(fixed.bindings["L"].value, 2e-6);
    let [definition] = fixed.definitions.as_slice() else {
        panic!("expected one definition, got {:#?}", fixed.definitions);
    };
    assert_eq!(definition.name, "L");
    assert_eq!(definition.text, "L = 2 * r");
    assert_eq!(
        definition.relation.lhs,
        [Instruction::Quantity("L".to_owned())]
    );
}

#[test]
fn matrix_equations_use_row_col_component_labels() {
    let mat = "field M { A: mat2<1>; B: mat2<1>; } system S : M { eq: A = B; }";
    let rep = verify_source(mat);
    assert_eq!(
        rep.system_equations[0].equations,
        [
            "A = B // [0][0]",
            "A = B // [0][1]",
            "A = B // [1][0]",
            "A = B // [1][1]",
        ]
    );
}
