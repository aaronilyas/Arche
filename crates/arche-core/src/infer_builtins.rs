//! Type checking of built-in STEM functions (`atan2`, `min`/`max`, `floor`/`ceil`/`round`, `sum`/`prod`, `re`/`im`/`conj`, `rat`, `complex`, derivatives).
//! Inputs: `&Expr`, `&Ident`, `Function`, `&[Expr]` arguments; outputs: `Typing` and pushed `Diagnostic`s.

use crate::ast::{Expr, Ident};
use crate::functions::{Function, Operator};
use crate::geometry::Geometry;
use crate::infer::Inference;
use crate::infer_call::{DIMLESS, VEC3};
use crate::types::{Shape, Typing, ValueType};
use crate::units::Dimension;

impl Inference<'_> {
    pub(crate) fn builtin_call(
        &mut self,
        expr: &Expr,
        function: &Ident,
        builtin: Function,
        args: &[Expr],
    ) -> Typing {
        let name = function.name.as_str();
        match builtin {
            Function::Pow => self.infer_pow(expr, &args[0], &args[1]),
            Function::Integrate
            | Function::SolveRoot
            | Function::LinearSolve
            | Function::OdeStep
            | Function::Simulate => self.solver_builtin(expr, name, builtin, args),
            Function::Push => self.invalid(
                expr,
                "`push` mutates a list and must be used as a statement (`push(xs, v);`)".to_owned(),
            ),
            Function::Dot | Function::Cross => {
                let (a, b) = (self.infer(&args[0]), self.infer(&args[1]));
                self.vector_product(expr, function, builtin, (&args[0], a), (&args[1], b))
            }
            Function::Atan2 => {
                let (a, b) = (self.infer(&args[0]), self.infer(&args[1]));
                let unified = a.unify(&b).unwrap_or_else(|| {
                    self.conflict(name, &a, &b, args[1].span);
                    Typing::Unknown
                });
                self.scalar(name, &unified, args[0].span);
                DIMLESS
            }
            Function::Min | Function::Max => {
                let (a, b) = (self.infer(&args[0]), self.infer(&args[1]));
                let unified = a.unify(&b).unwrap_or_else(|| {
                    self.conflict(name, &a, &b, args[1].span);
                    Typing::Unknown
                });
                match unified {
                    Typing::Unknown
                    | Typing::Int
                    | Typing::Rat
                    | Typing::IntLit
                    | Typing::ZeroLit
                    | Typing::Tensor(Shape::Scalar, _) => {
                        if let Some(vt) = unified.settled_concrete() {
                            self.concretize(&args[0], &vt);
                            self.concretize(&args[1], &vt);
                        }
                        unified
                    }
                    other => {
                        self.conflict(name, &Typing::scalar(None), &other, args[0].span);
                        Typing::Unknown
                    }
                }
            }
            Function::RatCtor => {
                for arg in args {
                    let t = self.infer(arg);
                    let ok = Typing::Int.unify(&t).is_some() || (args.len() == 1 && t == Typing::Rat);
                    if !ok {
                        self.conflict(name, &Typing::Int, &t, arg.span);
                    } else if t != Typing::Rat {
                        self.concretize(arg, &ValueType::Int);
                    }
                }
                Typing::Rat
            }
            Function::ComplexCtor => {
                if args.len() == 1 {
                    let t = self.infer(&args[0]);
                    match t {
                        Typing::Complex(d) => Typing::Complex(d),
                        _ => self.scalar(name, &t, args[0].span).map_or(Typing::Unknown, Typing::Complex),
                    }
                } else {
                    let (a, b) = (self.infer(&args[0]), self.infer(&args[1]));
                    let unified = a.unify(&b).unwrap_or_else(|| {
                        self.conflict(name, &a, &b, args[1].span);
                        Typing::Unknown
                    });
                    self.scalar(name, &unified, args[0].span).map_or(Typing::Unknown, Typing::Complex)
                }
            }
            _ => {
                let ty = self.infer(&args[0]);
                self.unary_builtin(expr, name, builtin, &args[0], ty)
            }
        }
    }

    fn unary_builtin(&mut self, expr: &Expr, name: &str, builtin: Function, arg: &Expr, ty: Typing) -> Typing {
        match builtin {
            Function::Transcendental(_) => {
                if let Typing::Complex(d) = ty {
                    let dim = d.unwrap_or_default();
                    if !dim.is_dimensionless() {
                        self.conflict(
                            name,
                            &Typing::Complex(Some(Dimension::DIMENSIONLESS)),
                            &Typing::Complex(Some(dim)),
                            arg.span,
                        );
                    }
                    return Typing::Complex(Some(Dimension::DIMENSIONLESS));
                }
                if DIMLESS.unify(&ty).is_none() {
                    self.conflict(name, &DIMLESS, &ty, arg.span);
                }
                DIMLESS
            }
            Function::Abs => match ty {
                Typing::Int | Typing::Rat | Typing::IntLit | Typing::ZeroLit => ty,
                Typing::Complex(d) => Typing::scalar(d),
                _ => self.scalar(name, &ty, arg.span).map_or(Typing::Unknown, Typing::scalar),
            },
            Function::Sqrt => match ty {
                Typing::Complex(d) => match d.unwrap_or_default().checked_sqrt() {
                    Some(r) => Typing::Complex(Some(r)),
                    None => self.invalid(expr, "dimension exponent overflow".to_owned()),
                },
                _ => match self.scalar(name, &ty, arg.span) {
                    Some(dim) => self.derived(expr, Shape::Scalar, dim, Dimension::checked_sqrt),
                    None => Typing::Unknown,
                },
            },
            Function::Floor | Function::Ceil | Function::Round => match ty {
                Typing::Unknown => Typing::Unknown,
                Typing::Int | Typing::Rat => Typing::Int,
                _ => {
                    if DIMLESS.unify(&ty).is_none() {
                        self.conflict(name, &DIMLESS, &ty, arg.span);
                    }
                    DIMLESS
                }
            },
            Function::Re | Function::Im => match ty {
                Typing::Unknown => Typing::Unknown,
                Typing::Complex(d) => Typing::scalar(d),
                _ => self.scalar(name, &ty, arg.span).map_or(Typing::Unknown, Typing::scalar),
            },
            Function::Conj => match ty {
                Typing::Unknown => Typing::Unknown,
                Typing::Complex(d) => Typing::Complex(d),
                _ => self.scalar(name, &ty, arg.span).map_or(Typing::Unknown, Typing::scalar),
            },
            Function::Numer | Function::Denom => {
                if Typing::Rat.unify(&ty).is_none() {
                    self.conflict(name, &Typing::Rat, &ty, arg.span);
                } else {
                    self.concretize(arg, &ValueType::Rat);
                }
                Typing::Int
            }
            Function::IntCast => {
                let ok = matches!(
                    ty,
                    Typing::Unknown | Typing::Int | Typing::Rat | Typing::Bool | Typing::IntLit | Typing::ZeroLit
                ) || DIMLESS.unify(&ty).is_some();
                if !ok {
                    self.conflict(name, &DIMLESS, &ty, arg.span);
                } else if matches!(ty, Typing::IntLit | Typing::ZeroLit) {
                    self.concretize(arg, &ValueType::Int);
                }
                Typing::Int
            }
            Function::FloatCast => {
                let ok = matches!(
                    ty,
                    Typing::Unknown | Typing::Int | Typing::Rat | Typing::IntLit | Typing::ZeroLit
                ) || DIMLESS.unify(&ty).is_some();
                if !ok {
                    self.conflict(name, &DIMLESS, &ty, arg.span);
                }
                DIMLESS
            }
            Function::Len => match ty {
                Typing::Unknown | Typing::List(_) | Typing::Tensor(Shape::Vector(_), _) => Typing::Int,
                other => {
                    self.conflict(name, &Typing::List(None), &other, arg.span);
                    Typing::Int
                }
            },
            Function::Sum => self.infer_sum(expr, ty),
            Function::Prod => self.infer_prod(expr, ty),
            Function::Derivative(operator, by) => {
                let Some((shape, dimension)) = self.differentiate(name, operator, arg, &ty) else {
                    return Typing::Unknown;
                };
                self.derived(expr, shape, dimension, |d| d.checked_div(by))
            }
            Function::Norm => match ty {
                Typing::Tensor(Shape::Vector(_), dimension) => Typing::scalar(dimension),
                _ => self.expected_vector(name, "vector", arg, &ty),
            },
            _ => Typing::Unknown,
        }
    }

    fn infer_sum(&mut self, expr: &Expr, ty: Typing) -> Typing {
        match ty {
            Typing::Unknown => Typing::Unknown,
            Typing::Tensor(Shape::Vector(_), d) => Typing::scalar(d),
            Typing::List(Some(elem)) => match elem.as_ref() {
                Typing::Int | Typing::Rat | Typing::Complex(_) | Typing::Tensor(Shape::Scalar, _) => *elem,
                Typing::IntLit | Typing::ZeroLit => DIMLESS,
                other => self.invalid(expr, format!("cannot `sum` elements of type {other}")),
            },
            Typing::List(None) => self.invalid(expr, "cannot `sum` an empty untyped list".to_owned()),
            other => self.invalid(expr, format!("`sum` expects a list or vector, found {other}")),
        }
    }

    fn infer_prod(&mut self, expr: &Expr, ty: Typing) -> Typing {
        match ty {
            Typing::Unknown => Typing::Unknown,
            Typing::Tensor(Shape::Vector(len), d) => {
                let Ok(n) = i8::try_from(len) else {
                    return self.invalid(expr, "dimension exponent overflow".to_owned());
                };
                self.derived(expr, Shape::Scalar, d, |dim| dim.checked_pow(n))
            }
            Typing::List(Some(elem)) => match elem.as_ref() {
                Typing::Int | Typing::Rat => *elem,
                Typing::IntLit | Typing::ZeroLit => DIMLESS,
                Typing::Tensor(Shape::Scalar, Some(d)) if d.is_dimensionless() => DIMLESS,
                Typing::Complex(Some(d)) if d.is_dimensionless() => {
                    Typing::Complex(Some(Dimension::DIMENSIONLESS))
                }
                other => self.invalid(
                    expr,
                    format!("cannot `prod` dynamic `List<{other}>`: elements must be dimensionless, `int`, or `rat`"),
                ),
            },
            Typing::List(None) => self.invalid(expr, "cannot `prod` an empty untyped list".to_owned()),
            other => self.invalid(expr, format!("`prod` expects a list or vector, found {other}")),
        }
    }

    fn differentiate(
        &mut self,
        name: &str,
        operator: Operator,
        arg: &Expr,
        ty: &Typing,
    ) -> Option<(Shape, Option<Dimension>)> {
        if *ty == Typing::Unknown {
            return None;
        }
        let line = self.geometry == Geometry::Line;
        match (operator, ty) {
            (Operator::Componentwise, Typing::Tensor(shape, dimension)) => Some((*shape, *dimension)),
            (Operator::Componentwise, Typing::ZeroLit) => Some((Shape::Scalar, None)),
            (Operator::Componentwise, Typing::IntLit) => Some((Shape::Scalar, Some(Dimension::DIMENSIONLESS))),
            (Operator::Grad, _) => {
                let dimension = self.scalar(name, ty, arg.span)?;
                Some((if line { Shape::Scalar } else { VEC3 }, dimension))
            }
            (Operator::Div, Typing::Tensor(VEC3, dimension)) => Some((Shape::Scalar, *dimension)),
            (Operator::Curl, Typing::Tensor(VEC3, dimension)) => Some((VEC3, *dimension)),
            (Operator::Div | Operator::Curl, Typing::Tensor(Shape::Scalar, dimension)) if line => {
                Some((Shape::Scalar, *dimension))
            }
            (Operator::Div | Operator::Curl, _) => {
                self.conflict(name, &Typing::Tensor(VEC3, None), ty, arg.span);
                None
            }
            (Operator::Componentwise, _) => {
                self.scalar(name, ty, arg.span);
                None
            }
        }
    }
}
