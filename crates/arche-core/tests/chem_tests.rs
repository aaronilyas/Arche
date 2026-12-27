//! High-signal integration tests for reaction stoichiometry, Lewis valence graphs, Wegscheider detailed balance, and exact `Rat`.
//! Inputs: `.arc` chemistry programs and `Rat` values; outputs: assertions on `VerificationReport`, `ReactionNetworkIR`, and errors.

use arche_core::rational::{nullspace_int_basis, Rat};
use arche_core::{
    verify_source, ArcheError, ConstraintKind, Status, VerificationReport, ERROR_SCHEMA_VERSION,
};

#[test]
fn redox_element_and_charge_conservation_and_ir() {
    let valid = "
        molecule Water { formula: H2O; }
        network PermanganateRedox {
            species MnO4 = MnO4 [charge = -1],
                    C2O4 = C2O4 [charge = -2],
                    H = H [charge = +1],
                    Mn = Mn [charge = +2],
                    CO2 = CO2,
                    H2O : Water,
                    Hydrated = Ca(OH)2,
                    O2 = O2,
                    CaO = CaO;
            rxn redox: 2 MnO4 + 5 C2O4 + 16 H -> 2 Mn + 10 CO2 + 8 H2O;
            rxn dehydrate: Hydrated -> CaO + H2O;
            rxn half_ox: 2 H2O -> 2 H2O;
            require: element_balance, charge_balance;
        }
    ";
    // First confirm zero-net-stoichiometry is rejected with E0009.
    let zero_net = verify_source(valid);
    assert_eq!(zero_net.status, Status::Rejected);
    assert!(zero_net.diagnostics.iter().any(|d| d.error.code() == "E0009"));

    // Remove the degenerate reaction and verify balanced redox + nested formula + fractional O2.
    let clean = valid.replace("rxn half_ox: 2 H2O -> 2 H2O;", "rxn split: H2O -> 1/2 O2 + H2;");
    let clean = clean.replace("CaO = CaO;", "CaO = CaO, H2 = H2;");
    let rep = verify_source(&clean);
    assert_eq!(rep.status, Status::Verified, "diagnostics: {:?}", rep.diagnostics);
    assert_eq!(rep.reaction_networks.len(), 1);
    let ir = &rep.reaction_networks[0];
    assert_eq!(ir.name, "PermanganateRedox");
    assert_eq!(ir.reactions.len(), 3);
    assert_eq!(ir.stoichiometry_matrix.len(), ir.species.len());
    // O2 has net +1/2 in `split` (col 2).
    let o2_idx = ir.species.iter().position(|s| s.name == "O2").unwrap();
    assert_eq!(ir.stoichiometry_matrix[o2_idx][2], (1, 2));

    // Element imbalance -> E0015 element_imbalance.
    let bad_elem = clean.replace("8 H2O", "7 H2O");
    let rep_elem = verify_source(&bad_elem);
    assert_eq!(rep_elem.status, Status::Rejected);
    assert_eq!(rep_elem.metrics.stoichiometry.count, 1);
    assert!(matches!(
        &rep_elem.diagnostics[0].error,
        ArcheError::StoichiometryViolated { violation, imbalance, .. }
            if violation == "element_imbalance" && *imbalance > 0.0
    ));

    // Charge imbalance (elements balanced, charge off by 2) -> E0015 charge_imbalance.
    let bad_charge = clean.replace("MnO4 = MnO4 [charge = -1]", "MnO4 = MnO4 [charge = -2]");
    let rep_charge = verify_source(&bad_charge);
    assert_eq!(rep_charge.status, Status::Rejected);
    assert!(matches!(
        &rep_charge.diagnostics[0].error,
        ArcheError::StoichiometryViolated { violation, .. } if violation == "charge_imbalance"
    ));
}

#[test]
fn molecular_graph_valence_octet_parity_and_d_block_unknown() {
    let valid_graphs = "
        molecule Methane { formula: CH4; charge: 0; atom c1: C, h1: H, h2: H, h3: H, h4: H; bond c1-h1, c1-h2, c1-h3, c1-h4; }
        molecule Ammonium { formula: NH4; charge: +1; atom n1: N [charge = +1], h1: H, h2: H, h3: H, h4: H; bond n1-h1, n1-h2, n1-h3, n1-h4; }
        molecule CarbonMonoxide { formula: CO; atom c1: C [charge = -1], o1: O [charge = +1]; bond c1-o1:3; }
        molecule SF6 { formula: SF6; atom s1: S, f1: F, f2: F, f3: F, f4: F, f5: F, f6: F; bond s1-f1, s1-f2, s1-f3, s1-f4, s1-f5, s1-f6; }
        molecule HydroxylRadical { atom o1: O [radical = 1], h1: H; bond o1-h1; }
        molecule Helium { atom he1: He; }
    ";
    let rep = verify_source(valid_graphs);
    assert_eq!(rep.status, Status::Verified, "diagnostics: {:?}", rep.diagnostics);

    // Pentavalent carbon (octet), neutral CH3 without radical (parity), bonded He (max_shell=2).
    let invalid_valences = "
        molecule TexasCarbon { atom c1: C, h1: H, h2: H, h3: H, h4: H, h5: H; bond c1-h1, c1-h2, c1-h3, c1-h4, c1-h5; }
        molecule UnmarkedRadical { atom c1: C, h1: H, h2: H, h3: H; bond c1-h1, c1-h2, c1-h3; }
        molecule BondedHelium { atom he1: He, h1: H; bond he1-h1; }
    ";
    let rep_bad = verify_source(invalid_valences);
    assert_eq!(rep_bad.status, Status::Rejected);
    assert_eq!(rep_bad.metrics.stoichiometry.count, 3);
    assert!(rep_bad.diagnostics.iter().all(|d| matches!(
        &d.error,
        ArcheError::StoichiometryViolated { violation, .. } if violation == "valence_violation"
    )));

    // Formula/charge mismatch with graph -> E0015 graph_formula_mismatch.
    let mismatch = "molecule BadWater { formula: H2O; charge: +1; atom o1: O, h1: H; bond o1-h1; }";
    let rep_mm = verify_source(mismatch);
    assert_eq!(rep_mm.status, Status::Rejected);
    assert!(rep_mm.diagnostics.iter().any(|d| matches!(
        &d.error,
        ArcheError::StoichiometryViolated { violation, .. } if violation == "graph_formula_mismatch"
    )));

    // d-block transition metal must NEVER be Verified: emits Conditional + StoichiometryUnknown.
    let d_block = "molecule IronChloride { atom fe1: Fe, cl1: Cl, cl2: Cl; bond fe1-cl1, fe1-cl2; }";
    let rep_fe = verify_source(d_block);
    assert_eq!(rep_fe.status, Status::Conditional, "diagnostics: {:?}", rep_fe.diagnostics);
    assert_eq!(rep_fe.obligations.len(), 1);
    assert_eq!(rep_fe.obligations[0].kind, ConstraintKind::StoichiometryUnknown);
}

#[test]
fn wegscheider_detailed_balance_exact_units_multicycle_and_symbolic() {
    // Exact decimal (0.1 + 0.2 == 0.3) and mixed SI units (120 min^-1 == 2 s^-1).
    let exact_ok = "
        network Cycle3 {
            species A, B, C;
            params: k_sum = 0.1 s^-1 + 0.2 s^-1;
            rxn r1: A <-> B [kf = k_sum, kr = 0.1 s^-1];
            rxn r2: B <-> C [kf = 120 min^-1, kr = 3 s^-1];
            rxn r3: C <-> A [kf = 0.5 s^-1, kr = 1 s^-1];
            require: detailed_balance;
        }
    ";
    let rep_ok = verify_source(exact_ok);
    assert_eq!(rep_ok.status, Status::Verified, "diagnostics: {:?}", rep_ok.diagnostics);
    assert_eq!(rep_ok.reaction_networks[0].internal_cycle_basis, Some(vec![vec![1, 1, 1]]));

    // Tiny violation (exact Rat catches even 1e-7 discrepancy without float slop).
    let exact_bad = exact_ok.replace("kr = 1 s^-1", "kr = 1.0000001 s^-1");
    let rep_bad = verify_source(&exact_bad);
    assert_eq!(rep_bad.status, Status::Rejected);
    assert_eq!(rep_bad.metrics.regime.count, 1);
    assert!(matches!(
        &rep_bad.diagnostics[0].error,
        ArcheError::DetailedBalanceViolated { cycle, margin, .. }
            if cycle == &[1, 1, 1] && *margin > 0.0
    ));

    // Dimensional inhomogeneity across cycle -> E0002 UnitMismatch.
    let bad_unit = exact_ok.replace("kf = 0.5 s^-1", "kf = 0.5 m/s");
    let rep_unit = verify_source(&bad_unit);
    assert_eq!(rep_unit.status, Status::Rejected);
    assert!(rep_unit.diagnostics.iter().any(|d| d.error.code() == "E0002"));

    // Multi-cycle (2 independent cycles): cycle 1 holds, cycle 2 fails -> E0016.
    let multi_bad = "
        network TwoCycles {
            species A, B, C, D;
            rxn r1: A <-> B [kf = 2 s^-1, kr = 1 s^-1];
            rxn r2: B <-> C [kf = 3 s^-1, kr = 1 s^-1];
            rxn r3: C <-> A [kf = 1 s^-1, kr = 6 s^-1];
            rxn r4: C <-> D [kf = 2 s^-1, kr = 1 s^-1];
            rxn r5: D <-> A [kf = 1 s^-1, kr = 5 s^-1];
            require: detailed_balance;
        }
    ";
    let rep_multi = verify_source(multi_bad);
    assert_eq!(rep_multi.status, Status::Rejected);
    assert_eq!(rep_multi.reaction_networks[0].internal_cycle_basis.as_ref().unwrap().len(), 2);
    assert!(rep_multi.diagnostics.iter().any(|d| d.error.code() == "E0016"));

    // Symbolic rates + `eq:` -> Conditional with DetailedBalance obligations & lowered assumptions.
    let symbolic = "
        network SymCycle {
            species A, B, C;
            params: k1: s^-1, k2: s^-1;
            eq: k1 * k2 = 6 s^-2;
            rxn r1: A <-> B [kf = k1, kr = 1 s^-1];
            rxn r2: B <-> C [kf = k2, kr = 2 s^-1];
            rxn r3: C <-> A [kf = 1 s^-1, kr = 3 s^-1];
            require: detailed_balance;
        }
    ";
    let rep_sym = verify_source(symbolic);
    assert_eq!(rep_sym.status, Status::Conditional, "diagnostics: {:?}", rep_sym.diagnostics);
    assert_eq!(rep_sym.system_equations.len(), 1);
    assert!(rep_sym.obligations.len() >= 3); // k1 > 0, k2 > 0, cycle equality
    assert!(rep_sym.obligations.iter().all(|o| o.kind == ConstraintKind::DetailedBalance));
    assert!(rep_sym.obligations.iter().all(|o| !o.assumptions.is_empty()));
}

#[test]
fn stoichiometry_anti_smuggling_and_exchange_isolation() {
    // Mixing formula and abstract species in one internal reaction -> E0015 incomplete_composition.
    let mixed = "
        network Smuggle {
            species H2O = H2O, Mystery;
            rxn bad: H2O -> Mystery;
        }
    ";
    let rep_mixed = verify_source(mixed);
    assert_eq!(rep_mixed.status, Status::Rejected);
    assert!(matches!(
        &rep_mixed.diagnostics[0].error,
        ArcheError::StoichiometryViolated { violation, .. } if violation == "incomplete_composition"
    ));

    // `require: element_balance` rejects abstract species even without reactions.
    let req_abs = "
        network AbstractNet {
            species X, Y;
            rxn r1: X -> Y;
            require: element_balance;
        }
    ";
    let rep_abs = verify_source(req_abs);
    assert_eq!(rep_abs.status, Status::Rejected);
    assert_eq!(rep_abs.metrics.stoichiometry.count, 2);

    // Open pathway with exchanges: exchanges excluded from element balance & internal cycle basis.
    let open_ok = "
        network OpenPath {
            species A = C6H12O6, B = C6H12O6;
            exchange ex_in: -> A;
            rxn iso: A <-> B [kf = 2 s^-1, kr = 1 s^-1];
            exchange ex_out: B ->;
            require: element_balance, charge_balance, detailed_balance;
        }
    ";
    let rep_open = verify_source(open_ok);
    assert_eq!(rep_open.status, Status::Verified, "diagnostics: {:?}", rep_open.diagnostics);
    assert_eq!(rep_open.reaction_networks[0].internal_cycle_basis, Some(vec![]));
}

#[test]
fn rational_exact_math_and_error_schema_roundtrip() {
    let a = Rat::from_decimal_str("0.1").unwrap();
    let b = Rat::from_decimal_str("0.2").unwrap();
    let c = Rat::from_decimal_str("0.3").unwrap();
    assert_eq!(a.checked_add(b), Some(c));
    assert_eq!(Rat::from_decimal_str("1_000.25"), Rat::new(4001, 4));
    assert_eq!(Rat::from_decimal_str("1.5e-3"), Rat::new(3, 2000));
    assert_eq!(Rat::new(1, 0), None);
    assert_eq!(Rat::new(i128::MIN, -1), None);

    let rows = vec![
        vec![Rat::from_int(-1), Rat::from_int(0), Rat::from_int(1)],
        vec![Rat::from_int(1), Rat::from_int(-1), Rat::from_int(0)],
        vec![Rat::from_int(0), Rat::from_int(1), Rat::from_int(-1)],
    ];
    assert_eq!(nullspace_int_basis(&rows, 3), Some(vec![vec![1, 1, 1]]));

    assert_eq!(ERROR_SCHEMA_VERSION, "1.5.0");
    for err in [
        ArcheError::StoichiometryViolated {
            subject: "r1".to_owned(),
            violation: "element_imbalance".to_owned(),
            reason: "O: -1".to_owned(),
            imbalance: 1.0,
        },
        ArcheError::DetailedBalanceViolated {
            network: "N".to_owned(),
            cycle: vec![1, 1, 1],
            reason: "mismatch".to_owned(),
            margin: 0.5,
        },
    ] {
        let json = err.to_json().unwrap();
        let decoded: ArcheError = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, err);
    }

    let rep = verify_source("network N { species A = H2O, B = H2O; rxn r: A -> B; }");
    let json = serde_json::to_string(&rep).unwrap();
    let decoded: VerificationReport = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, rep);
}
