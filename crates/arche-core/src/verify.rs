//! End-to-end static verification of `.arc` source: parse, resolve imports, then check.
//! Inputs: `&str` source or `&Path`, `&[PathBuf]` search roots; output: `VerificationReport`.

use crate::ast::{
    Counterexample, DeriveStepReport, ReactionNetworkIR, SpecPropertyIR, StepStatus,
};
use crate::checker::{check_with_main_len, CheckOutcome};
use crate::diagnostic::Diagnostic;
use crate::diagram::{ConservationObligation, DiagramWire};
use crate::error::ArcheError;
use crate::metrics::ErrorMetrics;
use crate::regime::{OracleObligation, SystemEquations};
use crate::resolver::{resolve, Resolved, SourceMap};
use crate::span::{Position, Span};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// The overall verdict on a source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    /// Names resolve, dimensions agree, every system is statically inside its field's regime, and every
    /// diagram is well wired without conservation claims.
    Verified,
    /// No errors, but some regime constraints or conservation claims await an oracle.
    Conditional,
    /// At least one error.
    Rejected,
}

/// The result of verifying a source file and the modules it imports. All spans are in the main file: whatever
/// comes from a module is located at the `import` that led to it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub status: Status,
    /// Errors in source order. Syntax errors suppress semantic ones, which would be spurious.
    pub diagnostics: Vec<Diagnostic>,
    /// Quantitative per-category severity summary of `diagnostics`.
    pub metrics: ErrorMetrics,
    /// Regime constraints that could not be decided statically.
    pub obligations: Vec<OracleObligation>,
    /// Balances claimed by diagram nodes, which are never decided statically.
    pub conservation: Vec<ConservationObligation>,
    /// Resolved wires and hyperedges of every diagram, including imported modules.
    #[serde(default)]
    pub diagram_wires: Vec<DiagramWire>,
    /// Lowered equations and constraints of every system, for consistency checking and simulation.
    #[serde(default)]
    pub system_equations: Vec<SystemEquations>,
    /// Exact stoichiometry matrices and internal cycle bases for chemistry reaction networks.
    #[serde(default)]
    pub reaction_networks: Vec<ReactionNetworkIR>,
    /// Typechecked `property:` / `forall` test domains declared by `spec` items.
    #[serde(default)]
    pub spec_properties: Vec<SpecPropertyIR>,
    /// Per-step verification verdicts for `derive` declarations and embedded `derive { ... }` blocks.
    #[serde(default)]
    pub derive_steps: Vec<DeriveStepReport>,
    /// Concrete shrunk counterexamples produced by Tier-1 property testing.
    #[serde(default)]
    pub counterexamples: Vec<Counterexample>,
}

/// Parses and statically checks self-contained `source`; an `import` is an error.
pub fn verify_source(source: &str) -> VerificationReport {
    verify_source_with_paths(source, &[])
}

/// Parses and statically checks `source` and the modules it imports, looked up in `search_paths` in order.
pub fn verify_source_with_paths(source: &str, search_paths: &[PathBuf]) -> VerificationReport {
    report(&resolve(source, None, search_paths))
}

/// Like `verify_source_with_paths` for the file at `path`; a file that cannot be read is an error in the report.
pub fn verify_file(path: &Path, search_paths: &[PathBuf]) -> VerificationReport {
    match fs::read_to_string(path) {
        Ok(source) => report(&resolve(&source, Some(path), search_paths)),
        Err(error) => {
            let error = ArcheError::ImportFailed {
                module: path.display().to_string(),
                reason: format!("cannot read the file: {error}"),
            };
            let start = Position::START;
            let diagnostic = Diagnostic::new(error, Span { start, end: start });
            assemble(CheckOutcome {
                diagnostics: vec![diagnostic],
                ..CheckOutcome::default()
            })
        }
    }
}

/// Checks a resolved program, unless it has syntax or import errors.
fn report(resolved: &Resolved) -> VerificationReport {
    let outcome = if resolved.diagnostics.is_empty() {
        check_with_main_len(&resolved.source, &resolved.program, resolved.map.main_len())
    } else {
        CheckOutcome {
            diagnostics: resolved.diagnostics.clone(),
            ..CheckOutcome::default()
        }
    };
    relocate_and_assemble(outcome, &resolved.map)
}

pub(crate) fn relocate_and_assemble(mut outcome: CheckOutcome, map: &SourceMap) -> VerificationReport {
    if !map.is_single_file() {
        let diagnostics = outcome.diagnostics.into_iter();
        outcome.diagnostics = diagnostics.map(|d| map.relocate(d)).collect();
        for obligation in &mut outcome.obligations {
            let regime_in_main = map.is_in_main(obligation.regime_span);
            obligation.span = map.in_main(obligation.span);
            obligation.regime_span = if regime_in_main { obligation.regime_span } else { obligation.span };
        }
        for balance in &mut outcome.conservation { balance.span = map.in_main(balance.span); }
        for wire in &mut outcome.diagram_wires { wire.span = map.in_main(wire.span); }
        for system in &mut outcome.system_equations {
            system.span = map.in_main(system.span);
            let constraints = system.constraints.iter_mut().map(|c| &mut c.span);
            for span in system.equation_spans.iter_mut().chain(constraints) { *span = map.in_main(*span); }
        }
        for net in &mut outcome.reaction_networks {
            net.span = map.in_main(net.span);
            for rxn in &mut net.reactions { rxn.span = map.in_main(rxn.span); }
        }
        for prop in &mut outcome.spec_properties {
            prop.span = map.in_main(prop.span);
            for dom in &mut prop.domains { dom.span = map.in_main(dom.span); }
        }
        for step in &mut outcome.derive_steps {
            step.span = map.in_main(step.span);
            if let Some(ce) = &mut step.counterexample { ce.span = map.in_main(ce.span); }
        }
        for ce in &mut outcome.counterexamples { ce.span = map.in_main(ce.span); }
    }
    if outcome.diagnostics.len() > 1 {
        let position = |d: &Diagnostic| (d.span.start.offset, d.span.end.offset);
        outcome.diagnostics.sort_by_key(position);
    }
    assemble(outcome)
}

fn assemble(outcome: CheckOutcome) -> VerificationReport {
    let has_undecided_step = outcome.derive_steps.iter().any(|s| s.status == StepStatus::Undecided);
    let status = if !outcome.diagnostics.is_empty() {
        Status::Rejected
    } else if !(outcome.obligations.is_empty() && outcome.conservation.is_empty() && !has_undecided_step) {
        Status::Conditional
    } else {
        Status::Verified
    };
    let metrics = ErrorMetrics::from_diagnostics(&outcome.diagnostics);
    VerificationReport {
        status,
        diagnostics: outcome.diagnostics,
        metrics,
        obligations: outcome.obligations,
        conservation: outcome.conservation,
        diagram_wires: outcome.diagram_wires,
        system_equations: outcome.system_equations,
        reaction_networks: outcome.reaction_networks,
        spec_properties: outcome.spec_properties,
        derive_steps: outcome.derive_steps,
        counterexamples: outcome.counterexamples,
    }
}
