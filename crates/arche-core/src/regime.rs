//! Validity envelopes: a field's regime constraints, judged against a scope of parameter bindings.
//! Inputs: `&ValidityEnvelope`, `&Scope`, `&str` source; outputs: `Verdict` per `Constraint`, `OracleObligation`.

use crate::ast::{CmpOp, Constraint};
use crate::diagnostic::Diagnostic;
use crate::eval::{Evaluation, Halt, Number};
use crate::infer::Inference;
use crate::quantity::Quantity;
use crate::relation::Relation;
use crate::scope::Scope;
use crate::span::Span;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The conjunction of constraints under which a field's equations are valid.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ValidityEnvelope {
    pub constraints: Vec<Constraint>,
}

/// The judgement of one constraint. Only `Satisfied` is a pass.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Satisfied,
    /// Statically false; `reason` states the SI values of both sides.
    Violated {
        reason: String,
    },
    /// Depends on symbolic or undeclared quantities, in order of first occurrence.
    Undecided {
        unknowns: Vec<String>,
    },
    /// Not dimensionally well-formed, so not evaluated.
    IllFormed(Vec<Diagnostic>),
    /// Well-formed, but without a finite value under these bindings.
    Undefined(Vec<Diagnostic>),
    /// Depends on a parameter whose error has already been reported.
    Blocked,
}

/// A constraint the static checker could not decide, to be discharged by an oracle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OracleObligation {
    pub system: String,
    pub field: String,
    /// Source text of the undecided constraint.
    pub regime: String,
    /// What blocks static evaluation, without duplicates, in order of first occurrence in the regime:
    /// symbolic quantities, or the text of a differential operator applied to known values.
    pub unknowns: Vec<String>,
    /// The system's parameters with statically known values.
    pub bindings: BTreeMap<String, Quantity>,
    /// Definitions of the system's symbolic parameters (`L = 2 * R`), then its equations, as source text.
    pub equations: Vec<String>,
    /// `regime` in machine form.
    pub goal: Relation,
    /// `equations` in machine form, in the same order.
    pub assumptions: Vec<Relation>,
    /// The system's name.
    pub span: Span,
    pub regime_span: Span,
}

impl ValidityEnvelope {
    /// Judges every constraint, in order. Undeclared quantities are unconstrained and unknown.
    pub fn evaluate<'a>(
        &'a self,
        source: &'a str,
        scope: &'a Scope,
    ) -> impl Iterator<Item = (&'a Constraint, Verdict)> {
        let judge = move |constraint| (constraint, evaluate_constraint(source, scope, constraint));
        self.constraints.iter().map(judge)
    }
}

fn evaluate_constraint(source: &str, scope: &Scope, constraint: &Constraint) -> Verdict {
    let Constraint { lhs, op, rhs, .. } = constraint;
    let mut diagnostics = Vec::new();
    let dimension = Inference {
        source,
        scope,
        report_undeclared: false,
        diagnostics: &mut diagnostics,
    }
    .matching(symbol(*op), lhs, rhs);
    if !diagnostics.is_empty() {
        return Verdict::IllFormed(diagnostics);
    }

    let mut evaluation = Evaluation {
        source,
        scope,
        unknowns: Vec::new(),
    };
    let sides = evaluation
        .eval(lhs)
        .and_then(|left| Ok((left, evaluation.eval(rhs)?)));
    let (left, right) = match sides {
        Ok((Some(left), Some(right))) => (left, right),
        Ok(_) => {
            return Verdict::Undecided {
                unknowns: evaluation.unknowns,
            }
        }
        Err(Halt::Blocked) => return Verdict::Blocked,
        Err(Halt::Invalid(diagnostics)) => return Verdict::Undefined(diagnostics),
    };
    if holds(*op, left, right) {
        return Verdict::Satisfied;
    }
    let quantity = |number: Number| Quantity {
        value: number.value,
        dimension: dimension.unwrap_or_default(),
    };
    let equal = if left.approx_eq(right) {
        " (equal within tolerance)"
    } else {
        ""
    };
    Verdict::Violated {
        reason: format!(
            "in SI units, `{}` is {} and `{}` is {}{equal}, so `{}` does not hold",
            lhs.span.slice(source),
            quantity(left),
            rhs.span.slice(source),
            quantity(right),
            symbol(*op),
        ),
    }
}

/// Compares two numbers, treating those within tolerance as equal: strict comparisons fail at a boundary.
fn holds(op: CmpOp, lhs: Number, rhs: Number) -> bool {
    let equal = lhs.approx_eq(rhs);
    match op {
        CmpOp::Lt => !equal && lhs.value < rhs.value,
        CmpOp::Le => equal || lhs.value < rhs.value,
        CmpOp::Gt => !equal && lhs.value > rhs.value,
        CmpOp::Ge => equal || lhs.value > rhs.value,
        CmpOp::Eq => equal,
        CmpOp::Ne => !equal,
    }
}

const fn symbol(op: CmpOp) -> &'static str {
    match op {
        CmpOp::Lt => "<",
        CmpOp::Le => "<=",
        CmpOp::Gt => ">",
        CmpOp::Ge => ">=",
        CmpOp::Eq => "==",
        CmpOp::Ne => "!=",
    }
}
