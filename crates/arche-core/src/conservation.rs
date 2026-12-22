//! The conservation hook: a node carrying the trait `Conserves` claims a balance per conserved dimension.
//! Inputs: `&NodeDecl`, `&[Port]`, `&[Declared]` conserved quantities; outputs: `Vec<ConservationObligation>`, pushed `Diagnostic`s.

use crate::ast::{DiagramDecl, Ident, NodeDecl, PortDirection};
use crate::declarations::Declared;
use crate::diagnostic::Diagnostic;
use crate::diagram::{ConservationObligation, Port};
use crate::error::ArcheError;
use crate::types::ValueType;
use std::collections::BTreeMap;

/// The trait whose quantities name what a node conserves.
pub const CONSERVES: &str = "Conserves";

/// The input and output ports of one dimension.
type Flows = (Vec<String>, Vec<String>);

/// Derives one balance per distinct dimension in `quantities` that `ports` carry, in declaration order.
/// A claim that yields none is reported at `reference`, the node's mention of the trait.
pub fn conserve(
    diagram: &DiagramDecl,
    node: &NodeDecl,
    ports: &[Port],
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
