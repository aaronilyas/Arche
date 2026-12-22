//! What the interpreter computes with: tensors over any scalar arithmetic, be it `f64` or symbolic terms.
//! Inputs: `Tensor<S>` operands and an `Algebra`; outputs: `Outcome<Tensor<S>>`.

use crate::ast::{BinaryOp, Expr, UnitExpr};
use crate::eval::{Halt, Number};
use crate::functions::{lookup, Function, Operator};
use crate::geometry::Geometry;
use crate::span::Span;
use crate::types::Shape;

pub type Outcome<T> = Result<T, Halt>;

/// Components in SI base units; matrices are stored row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<S> {
    pub shape: Shape,
    pub items: Vec<S>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value<S> {
    Tensor(Tensor<S>),
    Bool(bool),
}

/// Arithmetic on scalars. Every operation gets the expression it stems from, to report errors there.
pub trait Algebra {
    type Scalar: Clone;

    /// The steps after which a computation is given up.
    const MAX_STEPS: usize;

    fn literal(
        &mut self,
        expr: &Expr,
        value: f64,
        unit: Option<&UnitExpr>,
    ) -> Outcome<Self::Scalar>;
    /// A plain number, such as a loop counter.
    fn number(&mut self, value: f64, span: Span) -> Self::Scalar;
    /// The value of a quantity that is not a local variable.
    fn free(&mut self, expr: &Expr, name: &str) -> Outcome<Value<Self::Scalar>>;
    fn negate(&mut self, expr: &Expr, operand: Self::Scalar) -> Outcome<Self::Scalar>;
    fn binary(
        &mut self,
        expr: &Expr,
        op: BinaryOp,
        lhs: Self::Scalar,
        rhs: Self::Scalar,
    ) -> Outcome<Self::Scalar>;
    fn power(&mut self, expr: &Expr, base: Self::Scalar, exponent: i8) -> Outcome<Self::Scalar>;
    /// Applies the built-in scalar function called `name`.
    fn apply(
        &mut self,
        expr: &Expr,
        name: &str,
        function: Function,
        arg: Self::Scalar,
    ) -> Outcome<Self::Scalar>;
    /// Applies the differential operator called `name`.
    fn differentiate(
        &mut self,
        expr: &Expr,
        name: &str,
        operator: Operator,
        geometry: Geometry,
        arg: Tensor<Self::Scalar>,
    ) -> Outcome<Tensor<Self::Scalar>>;
    /// The number that a scalar stands for, on which control flow may depend.
    fn concrete(&mut self, expr: &Expr, scalar: &Self::Scalar) -> Outcome<Number>;
    /// Replaces the value of an expression that is `Halt::Irreducible`, if it is outside of any function.
    fn recover(&mut self, expr: &Expr, geometry: Geometry) -> Outcome<Value<Self::Scalar>>;
    /// An error in the program at `span`.
    fn fail(&self, span: Span, reason: String) -> Halt;
    /// The program needs more steps or deeper nesting than allowed.
    fn exhausted(&self, span: Span, reason: String) -> Halt;

    /// The length of a vector.
    fn norm(&mut self, expr: &Expr, items: Vec<Self::Scalar>) -> Outcome<Self::Scalar> {
        let squares = items.iter().map(|item| (item, item));
        let sum = contract(self, expr, squares)?;
        match lookup("sqrt") {
            Some(sqrt) => self.apply(expr, "sqrt", sqrt, sum),
            None => Err(Halt::Irreducible),
        }
    }
}

impl<S: Clone> Tensor<S> {
    pub fn scalar(value: S) -> Self {
        Self {
            shape: Shape::Scalar,
            items: vec![value],
        }
    }

    /// Applies `f` to every component.
    pub fn map(self, f: impl FnMut(S) -> Outcome<S>) -> Outcome<Self> {
        Ok(Self {
            shape: self.shape,
            items: self.items.into_iter().map(f).collect::<Outcome<_>>()?,
        })
    }

    /// The item at `index`: a component, or a row of a matrix.
    pub fn item(&self, index: usize) -> Option<Self> {
        let (shape, _) = self.shape.item()?;
        let size = shape.size();
        let items = self.items.get(index * size..(index + 1) * size)?;
        Some(Self {
            shape,
            items: items.to_vec(),
        })
    }
}

/// `lhs + rhs`, `lhs - rhs`, `lhs * rhs` or `lhs / rhs` for operands whose types have been checked.
pub fn combine<A: Algebra + ?Sized>(
    algebra: &mut A,
    expr: &Expr,
    op: BinaryOp,
    lhs: Tensor<A::Scalar>,
    rhs: Tensor<A::Scalar>,
) -> Outcome<Tensor<A::Scalar>> {
    if op == BinaryOp::Mul && lhs.shape != Shape::Scalar && rhs.shape != Shape::Scalar {
        return multiply(algebra, expr, &lhs, &rhs);
    }
    // Everything else acts on each component, with scalars repeated as needed.
    let shape = lhs.shape.product(rhs.shape).unwrap_or(lhs.shape);
    let size = shape.size();
    let (left, right) = (lhs.items.iter().cycle(), rhs.items.iter().cycle());
    let pairs = left.zip(right).take(size);
    let items = pairs.map(|(a, b)| algebra.binary(expr, op, a.clone(), b.clone()));
    Ok(Tensor {
        shape,
        items: items.collect::<Outcome<_>>()?,
    })
}

/// Matrix times matrix or vector: rows of `lhs` times columns of `rhs`.
fn multiply<A: Algebra + ?Sized>(
    algebra: &mut A,
    expr: &Expr,
    lhs: &Tensor<A::Scalar>,
    rhs: &Tensor<A::Scalar>,
) -> Outcome<Tensor<A::Scalar>> {
    let (Some(shape), Shape::Matrix(_, inner)) = (lhs.shape.product(rhs.shape), lhs.shape) else {
        return Err(algebra.fail(expr.span, "shapes do not match".to_owned()));
    };
    let cols = rhs.items.len() / inner.max(1);
    let mut items = Vec::with_capacity(shape.size());
    for row in lhs.items.chunks(inner.max(1)) {
        for col in 0..cols {
            let column = rhs.items.iter().skip(col).step_by(cols.max(1));
            items.push(contract(algebra, expr, row.iter().zip(column))?);
        }
    }
    Ok(Tensor { shape, items })
}

/// The sum of the products of `pairs`, of which there is at least one.
pub fn contract<'s, A: Algebra + ?Sized>(
    algebra: &mut A,
    expr: &Expr,
    pairs: impl Iterator<Item = (&'s A::Scalar, &'s A::Scalar)>,
) -> Outcome<A::Scalar>
where
    A::Scalar: 's,
{
    let mut sum = None;
    for (a, b) in pairs {
        let product = algebra.binary(expr, BinaryOp::Mul, a.clone(), b.clone())?;
        sum = Some(match sum {
            Some(sum) => algebra.binary(expr, BinaryOp::Add, sum, product)?,
            None => product,
        });
    }
    sum.ok_or(Halt::Irreducible)
}

/// The cross product of two `vec3`.
pub fn cross<A: Algebra + ?Sized>(
    algebra: &mut A,
    expr: &Expr,
    lhs: &Tensor<A::Scalar>,
    rhs: &Tensor<A::Scalar>,
) -> Outcome<Tensor<A::Scalar>> {
    let ([a, b, c], [x, y, z]) = (lhs.items.as_slice(), rhs.items.as_slice()) else {
        return Err(algebra.fail(expr.span, "`cross` takes two vec3".to_owned()));
    };
    let mut minor = |a: &A::Scalar, y: &A::Scalar, b: &A::Scalar, x: &A::Scalar| {
        let plus = algebra.binary(expr, BinaryOp::Mul, a.clone(), y.clone())?;
        let minus = algebra.binary(expr, BinaryOp::Mul, b.clone(), x.clone())?;
        algebra.binary(expr, BinaryOp::Sub, plus, minus)
    };
    let items = vec![minor(b, z, c, y)?, minor(c, x, a, z)?, minor(a, y, b, x)?];
    Ok(Tensor {
        shape: Shape::Vector(3),
        items,
    })
}
