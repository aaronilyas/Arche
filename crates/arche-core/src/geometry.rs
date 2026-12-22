//! Whether an equation is about one-dimensional or three-dimensional space, which decides what `grad` returns.
//! Inputs: `&Expr`s or `&FnDecl`, `&Scope`, `&Functions`; output: `Geometry`.

use crate::ast::{Expr, ExprKind, FnDecl, TypeExpr, TypeKind};
use crate::functions::{lookup, Function};
use crate::scope::Scope;
use crate::signature::Functions;
use crate::types::{Shape, ValueType};

/// The space in which the differential operators of one equation, constraint, parameter, or function act.
///
/// It is `Space` as soon as a vector or matrix occurs anywhere in it, so that `grad` never means a scalar in
/// one term and a vector in another.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Geometry {
    /// One dimension: the gradient, divergence and curl of a scalar are scalars.
    #[default]
    Line,
    /// Three dimensions: `grad` maps a scalar to a `vec3`, `div` a `vec3` to a scalar, `curl` a `vec3` to a `vec3`.
    Space,
}

impl Geometry {
    fn of(space: bool) -> Self {
        if space {
            Self::Space
        } else {
            Self::Line
        }
    }

    /// The geometry of `exprs`, which together form one equation; `declared` is the type required of them.
    pub fn of_exprs(
        exprs: &[&Expr],
        declared: Option<ValueType>,
        scope: &Scope,
        functions: &Functions,
    ) -> Self {
        let mut space = declared.is_some_and(is_tensor);
        for expr in exprs {
            let mut found = false;
            let mut annotated = false;
            expr.walk(
                &mut |e| found |= is_spatial(e, scope, functions),
                &mut |ty| {
                    annotated |= is_tensor_annotation(ty);
                },
            );
            space |= found || annotated;
        }
        Self::of(space)
    }

    /// The geometry of the whole body of a function with the given parameter and return types.
    pub fn of_function(decl: &FnDecl) -> Self {
        let signature = decl.params.iter().map(|param| &param.ty);
        let mut space = signature.chain([&decl.returns]).any(is_tensor_annotation);
        let (scope, functions) = (Scope::default(), Functions::new());
        let mut found = false;
        decl.body.walk(
            &mut |e| found |= is_spatial(e, &scope, &functions),
            &mut |ty| space |= is_tensor_annotation(ty),
        );
        Self::of(space || found)
    }
}

fn is_spatial(expr: &Expr, scope: &Scope, functions: &Functions) -> bool {
    match &expr.kind {
        ExprKind::Vector(_) | ExprKind::Index { .. } => true,
        ExprKind::Symbol(name) => {
            let symbol = scope.symbols.get(name);
            symbol.and_then(|symbol| symbol.ty).is_some_and(is_tensor)
        }
        ExprKind::Call { function, .. } => {
            let builtin = lookup(&function.name);
            matches!(
                builtin,
                Some(Function::Dot | Function::Cross | Function::Norm)
            ) || functions.get(function.name.as_str()).is_some_and(|f| {
                let mut types = f.params.iter().copied().chain([f.returns]).flatten();
                types.any(is_tensor)
            })
        }
        _ => false,
    }
}

fn is_tensor(ty: ValueType) -> bool {
    ty.shape() != Shape::Scalar
}

fn is_tensor_annotation(ty: &TypeExpr) -> bool {
    matches!(ty.kind, TypeKind::Vector { .. } | TypeKind::Matrix { .. })
}
