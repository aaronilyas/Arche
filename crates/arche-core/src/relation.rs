//! Machine form of comparisons and equations for oracles: SI-only postfix code, free of units and syntax.
//! Inputs: `&str` source, reduced `&Expr` sides, `CmpOp`; outputs: `Result<Relation, Vec<Diagnostic>>` of `Instruction`s.

use crate::ast::{BinaryOp, CmpOp, Expr, ExprKind};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::quantity::resolve_unit;
use serde::{Deserialize, Serialize};

/// One step of a stack machine; operands are pushed left to right. Postfix code is flat, so neither
/// serialising nor evaluating it recurses, however deeply the expression is nested.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Instruction {
    /// Pushes a finite number. A literal with a unit becomes its number times the unit's SI scale.
    Number(f64),
    /// Pushes a quantity in SI base units.
    Quantity(String),
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    /// Raises the top of the stack to an integer power.
    Pow(i8),
    /// Applies a built-in one-argument function or differential operator to the top of the stack.
    Call(String),
}

/// `lhs op rhs`; an equation has the operator `Eq`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Relation {
    pub lhs: Vec<Instruction>,
    pub op: CmpOp,
    pub rhs: Vec<Instruction>,
}

impl Relation {
    /// Lowers a comparison parsed from `source`. Fails only on units that type inference rejects, and on
    /// expressions that `symbolic::Reducer` has not reduced to scalar arithmetic.
    pub fn lower(source: &str, lhs: &Expr, op: CmpOp, rhs: &Expr) -> Result<Self, Vec<Diagnostic>> {
        Ok(Self {
            lhs: lower(source, lhs)?,
            op,
            rhs: lower(source, rhs)?,
        })
    }

    /// Lowers the definition `name = value`.
    pub fn define(source: &str, name: &str, value: &Expr) -> Result<Self, Vec<Diagnostic>> {
        Ok(Self {
            lhs: vec![Instruction::Quantity(name.to_owned())],
            op: CmpOp::Eq,
            rhs: lower(source, value)?,
        })
    }
}

fn lower(source: &str, expr: &Expr) -> Result<Vec<Instruction>, Vec<Diagnostic>> {
    let mut code = Vec::new();
    push(source, expr, &mut code)?;
    Ok(code)
}

fn push(source: &str, expr: &Expr, code: &mut Vec<Instruction>) -> Result<(), Vec<Diagnostic>> {
    match &expr.kind {
        ExprKind::Literal { value, unit } => {
            code.push(Instruction::Number(*value));
            if let Some(unit) = unit {
                // Kept apart from the number, as their product may be out of floating-point range.
                code.push(Instruction::Number(resolve_unit(source, unit)?.value));
                code.push(Instruction::Mul);
            }
        }
        ExprKind::Symbol(name) => code.push(Instruction::Quantity(name.clone())),
        ExprKind::Neg(inner) => {
            push(source, inner, code)?;
            code.push(Instruction::Neg);
        }
        ExprKind::Binary { op, lhs, rhs } => {
            push(source, lhs, code)?;
            push(source, rhs, code)?;
            code.push(match op {
                BinaryOp::Add => Instruction::Add,
                BinaryOp::Sub => Instruction::Sub,
                BinaryOp::Mul => Instruction::Mul,
                BinaryOp::Div => Instruction::Div,
            });
        }
        ExprKind::Pow { base, exponent } => {
            push(source, base, code)?;
            code.push(Instruction::Pow(*exponent));
        }
        ExprKind::Call { function, args } => {
            for arg in args {
                push(source, arg, code)?;
            }
            code.push(Instruction::Call(function.name.clone()));
        }
        _ => {
            let error = ArcheError::InvalidExpression {
                expression: expr.span.slice(source).to_owned(),
                reason: "not reduced to scalar arithmetic".to_owned(),
            };
            return Err(vec![Diagnostic::new(error, expr.span)]);
        }
    }
    Ok(())
}
