//! Diagram validator: a typed directed hypergraph of nodes, ports, and wires, independent of any domain.
//! Inputs: `&str` source, `&DiagramDecl`, `&Traits`; outputs: pushed `Diagnostic`s, `Vec<ConservationObligation>`, and `Vec<DiagramWire>`.

use crate::ast::{DiagramDecl, NodeDecl, PortDecl, PortDirection, PortRef, UnitExpr, WireDecl};
pub use crate::conservation::ConservationObligation;
use crate::conservation::{conserve, CONSERVES};
use crate::declarations::{find_trait, report_duplicates, unit_dimension, unresolved, Traits};
use crate::diagnostic::Diagnostic;
use crate::dimension_tags::named_dimension;
use crate::error::ArcheError;
use crate::span::Span;
use crate::units::Dimension;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A resolved wire (or hyperedge) in a diagram, connecting output ports to input ports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagramWire {
    pub diagram: String,
    /// Source ports as `node.port`, in source order.
    pub sources: Vec<String>,
    /// Target ports as `node.port`, in source order.
    pub targets: Vec<String>,
    /// Span of the wire statement.
    pub span: Span,
}

/// A port declaration with its dimension, or `None` if its tag is erroneous.
pub struct Port<'a> {
    pub decl: &'a PortDecl,
    pub dimension: Option<Dimension>,
}

/// The node and port names of a port.
type Key<'a> = (&'a str, &'a str);

/// The nodes and ports of a diagram that wires can refer to.
#[derive(Default)]
struct Graph<'a> {
    nodes: BTreeSet<&'a str>,
    ports: BTreeMap<Key<'a>, Port<'a>>,
}

/// One end of a wire whose port has the right direction and a known dimension.
struct End<'a> {
    reference: &'a PortRef,
    port: &'a PortDecl,
    dimension: Dimension,
}

/// Checks one diagram and returns its conservation balances and resolved wires, in source order.
pub fn check_diagram(
    source: &str,
    diagram: &DiagramDecl,
    traits: &Traits,
    diagnostics: &mut Vec<Diagnostic>,
) -> (Vec<ConservationObligation>, Vec<DiagramWire>) {
    report_duplicates("node", diagram.nodes.iter().map(|n| &n.name), diagnostics);
    let connected: BTreeSet<Key> = diagram
        .wires
        .iter()
        .flat_map(|wire| wire.sources.iter().chain(&wire.targets))
        .map(key)
        .collect();
    let mut graph = Graph::default();
    let mut conservation = Vec::new();
    for node in &diagram.nodes {
        let mut claim = None;
        for reference in &node.traits {
            let quantities = find_trait(traits, &node.name, reference, diagnostics);
            if reference.name == CONSERVES && claim.is_none() {
                claim = quantities.map(|quantities| (reference, quantities));
            }
        }
        let ports = resolve_ports(source, node, diagnostics);
        // A repeated definition is checked by itself, but is not part of the graph.
        if !graph.nodes.insert(&node.name.name) {
            continue;
        }
        if let Some((reference, quantities)) = claim {
            let args = (diagram, node, &ports[..], &connected, reference, quantities);
            conservation.extend(conserve(args.0, args.1, args.2, args.3, args.4, args.5, diagnostics));
        }
        for port in ports {
            let key = (node.name.name.as_str(), port.decl.name.name.as_str());
            graph.ports.insert(key, port);
        }
    }

    let mut wires = Vec::with_capacity(diagram.wires.len());
    for wire in &diagram.wires {
        check_wire(source, wire, &graph, diagnostics);
        wires.push(DiagramWire {
            diagram: diagram.name.name.clone(),
            sources: wire.sources.iter().map(written).collect(),
            targets: wire.targets.iter().map(written).collect(),
            span: wire.span,
        });
    }
    report_dangling(&connected, &graph, diagnostics);
    (conservation, wires)
}

/// Resolves the ports of a node, dropping repeated names after reporting them.
fn resolve_ports<'a>(
    source: &str,
    node: &'a NodeDecl,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<Port<'a>> {
    report_duplicates("port", node.ports.iter().map(|p| &p.name), diagnostics);
    let mut seen = BTreeSet::new();
    let mut ports = Vec::new();
    for decl in &node.ports {
        let dimension = tag_dimension(source, &decl.tag, diagnostics);
        if seen.insert(decl.name.name.as_str()) {
            ports.push(Port { decl, dimension });
        }
    }
    ports
}

/// Resolves a port tag: a lone quantity name such as `Voltage`, or else a unit.
fn tag_dimension(
    source: &str,
    tag: &UnitExpr,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<Dimension> {
    let named = match tag.factors.as_slice() {
        [factor] if factor.exponent == 1 && factor.den == 1 => {
            named_dimension(&factor.symbol.name)
        }
        _ => None,
    };
    named.or_else(|| unit_dimension(source, tag, diagnostics))
}

fn check_wire(source: &str, wire: &WireDecl, graph: &Graph<'_>, diagnostics: &mut Vec<Diagnostic>) {
    let sources = graph.ends(wire, PortDirection::Output, diagnostics);
    let targets = graph.ends(wire, PortDirection::Input, diagnostics);
    let Some(first) = sources.first() else {
        return;
    };
    // Report every incompatible source even if targets are missing or invalid.
    for other in &sources[1..] {
        if other.dimension != first.dimension {
            report_mismatch(source, first, other, diagnostics);
        }
    }
    for target in &targets {
        if target.dimension != first.dimension {
            report_mismatch(source, first, target, diagnostics);
        }
    }
}

fn report_mismatch(
    source: &str,
    expected: &End<'_>,
    offending: &End<'_>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let reason = format!("{}, but {}", expected.describe(source), offending.describe(source));
    let distance = Some(expected.dimension.l1_distance(offending.dimension));
    let error = mismatch(Some(expected.reference), Some(offending.reference), reason, distance);
    diagnostics.push(Diagnostic::new(error, offending.reference.span).with_related(offending.port.span));
}

impl Graph<'_> {
    /// Resolves the wire's sources (`Output`) or targets (`Input`). Reports unknown and misdirected
    /// ports, and leaves these and ports with an erroneous tag out.
    fn ends<'s>(
        &'s self,
        wire: &'s WireDecl,
        direction: PortDirection,
        diagnostics: &mut Vec<Diagnostic>,
    ) -> Vec<End<'s>> {
        let references = match direction {
            PortDirection::Output => &wire.sources,
            PortDirection::Input => &wire.targets,
        };
        let mut ends = Vec::new();
        for reference in references {
            let Some(port) = self.find(reference, diagnostics) else {
                continue;
            };
            if port.decl.direction != direction {
                let error = misdirected(wire, reference, direction);
                let diagnostic = Diagnostic::new(error, reference.span);
                diagnostics.push(diagnostic.with_related(port.decl.span));
            } else if let Some(dimension) = port.dimension {
                ends.push(End {
                    reference,
                    port: port.decl,
                    dimension,
                });
            }
        }
        ends
    }

    fn find<'s>(
        &'s self,
        reference: &'s PortRef,
        diagnostics: &mut Vec<Diagnostic>,
    ) -> Option<&'s Port<'s>> {
        let port = self.ports.get(&key(reference));
        if port.is_none() {
            let PortRef { node, port, .. } = reference;
            diagnostics.push(if self.nodes.contains(node.name.as_str()) {
                Diagnostic::new(unresolved(&written(reference), "port"), port.span)
            } else {
                Diagnostic::new(unresolved(&node.name, "node"), node.span)
            });
        }
        port
    }
}

impl End<'_> {
    /// `V1.out` is `Voltage` (dimension L^2 M T^-3 I^-1)
    fn describe(&self, source: &str) -> String {
        let port = written(self.reference);
        let tag = self.port.tag.span.slice(source);
        format!("`{port}` is `{tag}` (dimension {})", self.dimension)
    }
}

/// The error for a port on the wrong side of a wire, named with the first port of the other side.
fn misdirected(wire: &WireDecl, reference: &PortRef, expected: PortDirection) -> ArcheError {
    let port = written(reference);
    match expected {
        PortDirection::Output => mismatch(
            Some(reference),
            wire.targets.first(),
            format!("`{port}` is an input port and cannot be the source of a wire"),
            None,
        ),
        PortDirection::Input => mismatch(
            wire.sources.first(),
            Some(reference),
            format!("`{port}` is an output port and cannot be the target of a wire"),
            None,
        ),
    }
}

fn mismatch(
    source: Option<&PortRef>,
    target: Option<&PortRef>,
    reason: String,
    distance: Option<u16>,
) -> ArcheError {
    ArcheError::DiagramPortMismatch {
        source_port: source.map(written).unwrap_or_default(),
        target_port: target.map(written).unwrap_or_default(),
        reason,
        distance,
    }
}

/// Reports required ports that no wire mentions; a mention counts even if the wire is erroneous.
fn report_dangling(connected: &BTreeSet<Key>, graph: &Graph<'_>, diagnostics: &mut Vec<Diagnostic>) {
    for (key, port) in &graph.ports {
        if port.decl.required && !connected.contains(key) {
            let direction = match port.decl.direction {
                PortDirection::Input => "input",
                PortDirection::Output => "output",
            };
            let error = ArcheError::DiagramPortDangling {
                port: format!("{}.{}", key.0, key.1),
                direction: direction.to_owned(),
            };
            diagnostics.push(Diagnostic::new(error, port.decl.span));
        }
    }
}

fn key(reference: &PortRef) -> Key<'_> {
    (&reference.node.name, &reference.port.name)
}

/// The port as `node.port`.
fn written(reference: &PortRef) -> String {
    format!("{}.{}", reference.node.name, reference.port.name)
}
