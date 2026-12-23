//! The conservation hook: a node carrying the trait `Conserves` claims a balance per conserved dimension.
//! Inputs: `&DiagramDecl`, `&NodeDecl`, `&[Port]`, connected port keys, `&[Declared]`; outputs: `Vec<ConservationObligation>`, pushed `Diagnostic`s.

use crate::ast::{DiagramDecl, Ident, NodeDecl, PortDirection};
use crate::declarations::Declared;
use crate::diagnostic::Diagnostic;
use crate::diagram::Port;
use crate::error::ArcheError;
use crate::span::Span;
use crate::types::ValueType;
use crate::units::Dimension;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The trait whose quantities name what a node conserves.
pub const CONSERVES: &str = "Conserves";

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

/// The input and output ports of one dimension.
type Flows = (Vec<String>, Vec<String>);

/// Derives one balance per distinct dimension in `quantities` that active `ports` carry, in declaration order.
/// Unconnected `optional` ports carry no flow and are excluded. A claim yielding no balance is reported at `reference`.
pub fn conserve(
    diagram: &DiagramDecl,
    node: &NodeDecl,
    ports: &[Port],
    connected: &BTreeSet<(&str, &str)>,
    reference: &Ident,
    quantities: &[Declared],
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<ConservationObligation> {
    let mut vacuous = |reason: String| {
        let error = ArcheError::InvalidExpression {
            expression: format!("{} : {CONSERVES}", node.name.name),
            reason,
        };
        diagnostics.push(Diagnostic::new(error, reference.span));
        Vec::new()
    };
    if quantities.is_empty() {
        return vacuous(format!("trait `{CONSERVES}` declares no quantity"));
    }
    let mut flows: BTreeMap<[i8; 7], Flows> = BTreeMap::new();
    for port in ports {
        let is_connected =
            connected.contains(&(node.name.name.as_str(), port.decl.name.name.as_str()));
        if !port.decl.required && !is_connected {
            continue;
        }
        let Some(dimension) = port.dimension else {
            // The port could belong to any balance, so none can be stated.
            return Vec::new();
        };
        let (inflows, outflows) = flows.entry(dimension.exponents()).or_default();
        let side = match port.decl.direction {
            PortDirection::Input => inflows,
            PortDirection::Output => outflows,
        };
        side.push(format!("{}.{}", node.name.name, port.decl.name.name));
    }
    let known = quantities.iter().all(|(_, ty)| ty.is_some());
    let dimensions = quantities
        .iter()
        .filter_map(|(_, ty)| ty.and_then(ValueType::dimension));
    // Taking the flows out keeps quantities of the same dimension from repeating a balance.
    let balances: Vec<_> = dimensions
        .filter_map(|dimension| {
            let (inflows, outflows) = flows.remove(&dimension.exponents())?;
            Some(ConservationObligation {
                diagram: diagram.name.name.clone(),
                node: node.name.name.clone(),
                dimension,
                equation: format!("{} == {}", sum(&inflows), sum(&outflows)),
                inflows,
                outflows,
                span: node.name.span,
            })
        })
        .collect();
    if balances.is_empty() && known {
        return vacuous(format!(
            "no port has the dimension of a quantity declared by trait `{CONSERVES}`"
        ));
    }
    balances
}

fn sum(terms: &[String]) -> String {
    if terms.is_empty() {
        "0".to_owned()
    } else {
        terms.join(" + ")
    }
}
