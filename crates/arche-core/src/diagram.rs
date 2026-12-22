//! Diagram validator: a typed directed hypergraph of nodes, ports, and wires, independent of any domain.
//! Inputs: `&str` source, `&DiagramDecl`, `&Traits`; outputs: pushed `Diagnostic`s and `Vec<ConservationObligation>`.

use crate::ast::{DiagramDecl, NodeDecl, PortDecl, PortDirection, PortRef, UnitExpr, WireDecl};
use crate::conservation::{conserve, CONSERVES};
use crate::declarations::{find_trait, report_duplicates, unit_dimension, unresolved, Traits};
use crate::diagnostic::Diagnostic;
use crate::dimension_tags::named_dimension;
use crate::error::ArcheError;
use crate::span::Span;
use crate::units::Dimension;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// A balance that a node claims through the trait `Conserves`: what flows in of one dimension flows out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConservationObligation {
    pub diagram: String,
    pub node: String,
    /// The dimension of every port in the balance; the node's other ports are not conserved.
    pub dimension: Dimension,
    /// Input ports as `node.port`, in declaration order.
    pub inflows: Vec<String>,
    /// Output ports as `node.port`, in declaration order.
    pub outflows: Vec<String>,
    /// `R1.a + R1.b == R1.out`; a side without ports is `0`.
    pub equation: String,
    /// The node's name.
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

/// Checks one diagram and returns the balances its nodes claim, in source order; first definitions win.
pub fn check_diagram(
    source: &str,
    diagram: &DiagramDecl,
    traits: &Traits,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<ConservationObligation> {
    report_duplicates("node", diagram.nodes.iter().map(|n| &n.name), diagnostics);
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
            let balances = conserve(diagram, node, &ports, reference, quantities, diagnostics);
            conservation.extend(balances);
        }
        for port in ports {
            let key = (node.name.name.as_str(), port.decl.name.name.as_str());
            graph.ports.insert(key, port);
        }
    }

    for wire in &diagram.wires {
        check_wire(source, wire, &graph, diagnostics);
    }
    report_dangling(diagram, &graph, diagnostics);
    conservation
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
        [factor] if factor.exponent == 1 => named_dimension(&factor.symbol.name),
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
    // Every target disagrees with one of these two sources unless the whole wire agrees.
    let other = sources.iter().find(|s| s.dimension != first.dimension);
    for target in &targets {
        let conflict = if target.dimension == first.dimension {
            other
        } else {
            Some(first)
        };
        if let Some(conflict) = conflict {
            let reason = format!(
                "{}, but {}",
                conflict.describe(source),
                target.describe(source)
            );
            let distance = Some(conflict.dimension.l1_distance(target.dimension));
            let error = mismatch(
                Some(conflict.reference),
                Some(target.reference),
                reason,
                distance,
            );
            let diagnostic = Diagnostic::new(error, target.reference.span);
            diagnostics.push(diagnostic.with_related(target.port.span));
        }
    }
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
fn report_dangling(diagram: &DiagramDecl, graph: &Graph<'_>, diagnostics: &mut Vec<Diagnostic>) {
    let wires = diagram.wires.iter();
    let mentions = wires.flat_map(|wire| wire.sources.iter().chain(&wire.targets));
    let connected: BTreeSet<Key> = mentions.map(key).collect();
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
