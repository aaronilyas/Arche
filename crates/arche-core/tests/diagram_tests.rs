use arche_core::units::CURRENT;
use arche_core::{verify_source, ArcheError, Status, VerificationReport};

/// Checks that `source` is accepted outright and depends on no oracle.
fn assert_verified(source: &str) {
    let report = verify_source(source);
    assert_eq!(report.status, Status::Verified, "{report:#?}");
}

/// The errors of a rejected source, each with the text it points at.
fn errors<'s>(report: &VerificationReport, source: &'s str) -> Vec<(ArcheError, &'s str)> {
    assert_eq!(report.status, Status::Rejected);
    let diagnostics = report.diagnostics.iter();
    diagnostics
        .map(|d| (d.error.clone(), d.span.slice(source)))
        .collect()
}

#[test]
fn valid_rc_circuit() {
    // Kirchhoff's voltage law, Ohm's law and the capacitor as a causal loop.
    assert_verified(
        "diagram RC {
            wire source.out -> mesh.supply;
            node source (out: Voltage);
            node mesh (in supply: Voltage, in drop: Voltage, out across_r: mV);
            node R1 (in: Voltage, out: Current);
            node C1 (in: A, out: V, optional out charge: Charge);
            wire mesh.across_r -> R1.in;
            wire R1.out -> C1.in;
            wire C1.out -> mesh.drop;
        }",
    );
}

#[test]
fn valid_reaction_network() {
    // A + B -> C with mass-action kinetics: one hyperedge drives all three species.
    assert_verified(
        "diagram Synthesis {
            node A (in rate: ReactionRate, out: Concentration);
            node B (in rate: ReactionRate, out: Concentration);
            node C (in rate: ReactionRate, optional out: Concentration);
            node forward (in a: mol/m^3, in b: mol/L, out rate: mol/m^3/s);
            wire A.out -> forward.a;
            wire B.out -> forward.b;
            wire forward.rate -> A.rate, B.rate, C.rate;
        }",
    );
}

#[test]
fn incompatible_ports_on_wire() {
    let source = "diagram Mixed {
        node cell (out v: Voltage, out n: MolarFlux);
        node pore (in flux: MolarFlux, in bias: V);
        wire cell.v -> pore.bias, pore.flux;
        wire pore.bias -> pore.flux;
        wire cell.n -> pore.flux;
    }";
    let report = verify_source(source);
    let mismatch = |source_port: &str, reason: &str, distance: Option<u16>| {
        ArcheError::DiagramPortMismatch {
            source_port: source_port.to_owned(),
            target_port: "pore.flux".to_owned(),
            reason: reason.to_owned(),
            distance,
        }
    };
    let expected = [
        (
            mismatch(
                "cell.v",
                "`cell.v` is `Voltage` (dimension L^2 M T^-3 I^-1), \
                 but `pore.flux` is `MolarFlux` (dimension L^-2 T^-1 N)",
                Some(9),
            ),
            "pore.flux",
        ),
        (
            mismatch(
                "pore.bias",
                "`pore.bias` is an input port and cannot be the source of a wire",
                None,
            ),
            "pore.bias",
        ),
    ];
    assert_eq!(errors(&report, source), expected);
    assert_eq!(report.diagnostics[0].span.start.line, 4);
    let declaration = report.diagnostics[0].related.map(|span| span.slice(source));
    assert_eq!(declaration, Some("in flux: MolarFlux"));
    assert_eq!(verify_source(source), report);
}

#[test]
fn dangling_and_unknown_ports() {
    let source = "diagram Open {
        node amp (in: Voltage, optional in trim: Voltage, out: Voltage);
        node load (in: Voltage);
        wire amp.out -> load.in;
        wire amp.monitor -> load.in;
    }";
    let dangling = ArcheError::DiagramPortDangling {
        port: "amp.in".to_owned(),
        direction: "input".to_owned(),
    };
    let unknown = ArcheError::UnresolvedName {
        name: "amp.monitor".to_owned(),
        expected: "port".to_owned(),
    };
    let expected = [(dangling, "in: Voltage"), (unknown, "monitor")];
    assert_eq!(errors(&verify_source(source), source), expected);
}

#[test]
fn conserving_node_emits_obligation() {
    let diagram = "diagram Node {
        node supply (out: Current, out v: Voltage);
        node junction : Conserves (in i: Current, in v: Voltage, out a: Current, out b: Current);
        node load (in a: Current, in b: Current);
        wire supply.out -> junction.i;
        wire supply.v -> junction.v;
        wire junction.a -> load.a;
        wire junction.b -> load.b;
    }";
    // Only currents balance: the junction's voltage is not a conserved quantity.
    let report = verify_source(&format!("trait Conserves {{ I: A; }}\n{diagram}"));
    assert_eq!(report.status, Status::Conditional, "{report:#?}");
    let [balance] = report.conservation.as_slice() else {
        panic!("expected one balance, got {:#?}", report.conservation);
    };
    assert_eq!((&*balance.diagram, &*balance.node), ("Node", "junction"));
    assert_eq!(balance.dimension, CURRENT);
    assert_eq!(balance.equation, "junction.i == junction.a + junction.b");

    // A claim that no port can back must not pass silently.
    let source = format!("trait Conserves {{ m: kg/s; }}\n{diagram}");
    let report = verify_source(&source);
    let errors = errors(&report, &source);
    let [(ArcheError::InvalidExpression { expression, .. }, "Conserves")] = errors.as_slice()
    else {
        panic!("expected one vacuous claim, got {errors:#?}");
    };
    assert_eq!(expression, "junction : Conserves");
    assert_eq!(report.conservation, []);
}

#[test]
fn hyperedge_reports_all_bad_sources_and_exports_wires() {
    let source = "diagram Bus {
        node s1 (out: Voltage);
        node s2 (out: Current);
        node s3 (out: m);
        node t1 (in: Voltage);
        wire s1.out, s2.out, s3.out -> t1.in;
        wire s1.out, s2.out -> missing.in;
    }";
    let report = verify_source(source);
    let mismatches: Vec<_> = report
        .diagnostics
        .iter()
        .filter(|d| d.error.code() == "E0005")
        .map(|d| d.span.slice(source))
        .collect();
    // Both s2.out and s3.out are reported on wire 1, and s2.out is still reported when target is missing.
    assert_eq!(mismatches, ["s2.out", "s3.out", "s2.out"]);

    // Valid hyperedge exports topology in `diagram_wires`.
    let valid = "diagram Net {
        node a (out: A);
        node b (out: A);
        node c (in: A);
        wire a.out, b.out -> c.in;
    }";
    let report = verify_source(valid);
    assert_eq!(report.status, Status::Verified);
    assert_eq!(report.diagram_wires.len(), 1);
    assert_eq!(report.diagram_wires[0].diagram, "Net");
    assert_eq!(report.diagram_wires[0].sources, ["a.out", "b.out"]);
    assert_eq!(report.diagram_wires[0].targets, ["c.in"]);
    assert_eq!(
        report.diagram_wires[0].span.slice(valid),
        "wire a.out, b.out -> c.in"
    );
}

#[test]
fn unconnected_optional_port_excluded_from_conservation() {
    let source = "trait Conserves { I: A; }
    diagram Circuit {
        node src (out: A);
        node j : Conserves (in i: A, out a: A, optional out bleed: A);
        node dst (in: A);
        wire src.out -> j.i;
        wire j.a -> dst.in;
    }";
    let report = verify_source(source);
    assert_eq!(report.status, Status::Conditional, "{report:#?}");
    let [balance] = report.conservation.as_slice() else {
        panic!("expected one balance, got {:#?}", report.conservation);
    };
    assert_eq!(balance.inflows, ["j.i"]);
    assert_eq!(balance.outflows, ["j.a"]);
    assert_eq!(balance.equation, "j.i == j.a");
}
