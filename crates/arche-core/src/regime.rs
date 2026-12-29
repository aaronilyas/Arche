//! Validity envelopes: a field's regime constraints, judged against a scope of parameter bindings.
//! Inputs: `&ValidityEnvelope`, `&Scope`, `Context`; outputs: `Verdict` per `Constraint`, `OracleObligation`, `SystemEquations`.

use crate::ast::{CmpOp, Constraint, ConstraintKind, ExprKind};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::eval::{Evaluation, Halt, Number};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::lowering::reduce_constraint;
use crate::quantity::Quantity;
use crate::relation::Relation;
use crate::scope::Scope;
use crate::signature::Context;
use crate::span::Span;
use crate::symbolic::Reducer;
use crate::type_table::TypeTable;
use crate::types::Typing;
use crate::units::Dimension;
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
    /// Statically false; includes SI operand values and normalized violation magnitude `margin`.
    Violated {
        reason: String,
        lhs_si: f64,
        rhs_si: f64,
        margin: f64,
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
    /// One about vectors is repeated for every component, which is given in a comment.
    pub equations: Vec<String>,
    /// `regime` in machine form.
    pub goal: Relation,
    /// `equations` in machine form, in the same order.
    pub assumptions: Vec<Relation>,
    /// Whether this obligation comes from a hard `regime:` law or an `assume:` idealization.
    #[serde(default)]
    pub kind: ConstraintKind,
    /// The system's (or function's) name span.
    pub span: Span,
    pub regime_span: Span,
    /// Present when this obligation originates from a `fn` contract (`requires:`/`assume:`/`in Field`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub function: Option<String>,
    /// Present when this obligation originates from a `derive` step (0-based step index).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derive_step: Option<usize>,
    /// Variable names defined by candidate body or `derive` bindings (whose domain guards must be verified, never assumed).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub body_definitions: Vec<String>,
    /// Inferred differentiation variable names by operator (`"ddt"`, `"grad"`, `"laplacian"`) when not literally `t`/`x`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub diff_vars: BTreeMap<String, String>,
}

/// A `regime:` or `assume:` clause of a system's field in machine form, whatever its static verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemConstraint {
    /// Source text of the comparison.
    pub text: String,
    pub kind: ConstraintKind,
    pub relation: Relation,
    pub span: Span,
}

/// `name = value` for a parameter whose value mentions other quantities, so that it follows their changes.
/// Conditions and loop bounds in functions it calls are the exception: they keep their static values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParamDefinition {
    pub name: String,
    /// `L = 2 * R`
    pub text: String,
    pub relation: Relation,
}

/// Everything known about one system in machine form, for consistency verification and simulation. Vectors and
/// matrices are given by component (`v.x`, `m[0][1]`), and a `bool` as 0 or 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemEquations {
    pub system: String,
    pub field: String,
    /// The system's parameters with statically known SI values.
    pub bindings: BTreeMap<String, Quantity>,
    /// Declared quantities without a statically known value, and expressions beyond scalar arithmetic that
    /// are treated as such, e.g. `f(x)` or `grad(c).x`; the dimension is `None` if undetermined.
    #[serde(default)]
    pub symbolic: BTreeMap<String, Option<Dimension>>,
    /// Definitions of symbolic parameters (`L = 2 * R`), then the system's `eq:` statements, as source text.
    pub equations: Vec<String>,
    /// `equations` in machine form, in the same order.
    pub relations: Vec<Relation>,
    /// Source spans of `equations`, in the same order.
    pub equation_spans: Vec<Span>,
    /// All constraints of the field, in source order, including those decided statically.
    #[serde(default)]
    pub constraints: Vec<SystemConstraint>,
    /// Parameters defined by other quantities, whether or not their value is statically known.
    #[serde(default)]
    pub definitions: Vec<ParamDefinition>,
    /// The system's name span.
    pub span: Span,
}

impl ValidityEnvelope {
    /// Judges every constraint, in order. Undeclared quantities are unconstrained and unknown.
    pub fn evaluate<'a>(
        &'a self,
        context: Context<'a>,
        scope: &'a Scope,
    ) -> impl Iterator<Item = (&'a Constraint, Verdict)> {
        let judge = move |constraint| (constraint, evaluate_constraint(context, scope, constraint));
        self.constraints.iter().map(judge)
    }
}

fn evaluate_constraint(context: Context, scope: &Scope, constraint: &Constraint) -> Verdict {
    let Constraint { lhs, op, rhs, .. } = constraint;
    let source = context.source;
    let mut diagnostics = Vec::new();
    let geometry = Geometry::of_exprs(&[lhs, rhs], None, scope, context.functions);
    let mut reducer = Reducer::new(context, scope);
    let bypass = reducer.can_bypass(lhs, geometry) && reducer.can_bypass(rhs, geometry);
    let mut local_types = TypeTable::default();
    let ty = if bypass {
        Inference { report_undeclared: false, ..Inference::new(context, scope, geometry, &mut diagnostics) }
            .comparison(*op, lhs, rhs)
    } else {
        Inference { report_undeclared: false, ..Inference::new(context, scope, geometry, &mut diagnostics).with_types(&mut local_types) }
            .comparison(*op, lhs, rhs)
    };
    if !diagnostics.is_empty() {
        return Verdict::IllFormed(diagnostics);
    }

    let mut evaluation = Evaluation { source, scope, unknowns: Vec::new() };
    let sides = if bypass {
        evaluation.eval(lhs).and_then(|l| Ok((l, evaluation.eval(rhs)?)))
    } else {
        reducer = reducer.with_types(&local_types);
        reduce_constraint(&mut reducer, constraint)
            .and_then(|(l, r)| Ok((evaluation.eval(&l)?, evaluation.eval(&r)?)))
    };
    let (left, right) = match sides {
        Ok((Some(left), Some(right))) => (left, right),
        Ok(_) => {
            return Verdict::Undecided {
                unknowns: evaluation.unknowns,
            }
        }
        Err(Halt::Blocked) => return Verdict::Blocked,
        Err(Halt::Irreducible) => {
            let unknowns = if evaluation.unknowns.is_empty() {
                vec![constraint.span.slice(source).to_owned()]
            } else {
                evaluation.unknowns
            };
            return Verdict::Undecided { unknowns };
        }
        Err(Halt::Invalid(diagnostics)) => return Verdict::Undefined(diagnostics),
    };
    if holds(*op, left, right) {
        return Verdict::Satisfied;
    }
    let quantity = |number: Number| Quantity {
        value: number.value,
        dimension: match &ty {
            Typing::Tensor(_, dimension) | Typing::Complex(dimension) => {
                dimension.unwrap_or_default()
            }
            _ => Dimension::DIMENSIONLESS,
        },
    };
    let approx_equal = left.approx_eq(right);
    let equal = if approx_equal {
        " (equal within tolerance)"
    } else {
        ""
    };
    let lhs_si = left.value;
    let rhs_si = right.value;
    let margin = violation_margin(lhs_si, rhs_si, approx_equal);
    let text = lhs.span.slice(source);
    // A condition that is no comparison is compared to `true`.
    let reason = if matches!(rhs.kind, ExprKind::Bool(_)) && rhs.span == lhs.span {
        format!("`{text}` is false")
    } else {
        format!(
            "in SI units, `{text}` is {} and `{}` is {}{equal}, so `{}` does not hold",
            quantity(left),
            rhs.span.slice(source),
            quantity(right),
            op.symbol(),
        )
    };
    Verdict::Violated {
        reason,
        lhs_si,
        rhs_si,
        margin,
    }
}

/// Constructs the `RegimeViolated` or `IdealizationViolated` error for a violated constraint.
pub fn violation_error(
    source: &str,
    constraint: &Constraint,
    reason: String,
    lhs_si: f64,
    rhs_si: f64,
    margin: f64,
) -> ArcheError {
    let text = constraint.span.slice(source).to_owned();
    match constraint.kind {
        ConstraintKind::Regime
        | ConstraintKind::Precondition
        | ConstraintKind::Ensures
        | ConstraintKind::Invariant
        | ConstraintKind::DeriveStep
        | ConstraintKind::DetailedBalance
        | ConstraintKind::StoichiometryUnknown => ArcheError::RegimeViolated {
            regime: text,
            reason,
            lhs_si,
            rhs_si,
            margin,
        },
        ConstraintKind::Assumption => ArcheError::IdealizationViolated {
            assumption: text,
            reason,
            lhs_si,
            rhs_si,
            margin,
        },
    }
}

/// Dimensionless symmetric violation magnitude `|lhs - rhs| / max(|lhs|, |rhs|)`, finite and `>= 0`.
pub fn violation_margin(lhs_si: f64, rhs_si: f64, approx_equal: bool) -> f64 {
    if approx_equal {
        return 0.0;
    }
    let diff = (lhs_si - rhs_si).abs();
    let denom = lhs_si.abs().max(rhs_si.abs()).max(f64::MIN_POSITIVE);
    let ratio = diff / denom;
    if ratio.is_finite() {
        ratio.max(0.0)
    } else {
        f64::MAX
    }
}

/// Compares two numbers, treating those within tolerance as equal: strict comparisons fail at a boundary.
pub fn holds(op: CmpOp, lhs: Number, rhs: Number) -> bool {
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
