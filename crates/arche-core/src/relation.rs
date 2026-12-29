//! Machine form of comparisons and equations for oracles: SI-only postfix code, free of units and syntax.
//! Inputs: `&str` source, reduced `&Expr` sides, `CmpOp`; outputs: `Result<Relation, Vec<Diagnostic>>` of `Instruction`s.

use crate::ast::{BinaryOp, CmpOp, Expr, ExprKind};
use crate::diagnostic::Diagnostic;
use crate::error::ArcheError;
use crate::infer::static_rational_exp;
use crate::quantity::resolve_unit_scale;
use serde::{Deserialize, Serialize};

/// One step of a stack machine; operands are pushed left to right.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Instruction {
    /// Pushes a finite number. A literal with a unit becomes its SI-converted value.
    Number(f64),
    /// Pushes a quantity in SI base units.
    Quantity(String),
    Neg,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    /// Raises the top of the stack to an integer power.
    Pow(i8),
    /// Applies a built-in function or differential operator to the top 1 or 2 stack items.
    Call(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Relation {
    pub lhs: Vec<Instruction>,
    pub op: CmpOp,
    pub rhs: Vec<Instruction>,
}

impl Relation {
    pub fn lower(source: &str, lhs: &Expr, op: CmpOp, rhs: &Expr) -> Result<Self, Vec<Diagnostic>> {
        Ok(Self {
            lhs: lower(source, lhs)?,
            op,
            rhs: lower(source, rhs)?,
        })
    }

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
        ExprKind::Literal { value, unit, .. } => {
            if let Some(unit) = unit {
                let scale = resolve_unit_scale(source, unit)?;
                if scale.is_affine() {
                    code.push(Instruction::Number(scale.to_si(*value)));
                } else {
                    code.push(Instruction::Number(*value));
                    code.push(Instruction::Number(scale.scale));
                    code.push(Instruction::Mul);
                }
            } else {
                code.push(Instruction::Number(*value));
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
                BinaryOp::Mod => Instruction::Mod,
            });
        }
        ExprKind::Pow { base, exponent } => {
            push(source, base, code)?;
            if let Some(n) = static_rational_exp(exponent).and_then(|r| r.as_int()) {
                code.push(Instruction::Pow(n));
            } else {
                push(source, exponent, code)?;
                code.push(Instruction::Call("pow".to_owned()));
            }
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
