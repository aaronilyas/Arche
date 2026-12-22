"""Symbolic values with the magnitude of the terms they came from, to tell float rounding from real differences.
Inputs: SI numbers (`float`), names (`str`), `sympy.Expr`; outputs: `Term`, `Difference`."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from sympy import Add, Expr, Rational, S, Symbol, expand

from arche.oracles.signs import TOLERANCE

# Rounding noise relative to the magnitude, as in `eval.rs`.
_NOISE = Rational(4, 2**52)


@dataclass(frozen=True)
class Term:
    """The symbolic counterpart of `Number` in `eval.rs`."""

    value: Expr
    # `value` with all coefficients made positive before like terms are collected. Quantities appear in
    # it as their `twin`, except inside functions and denominators, which are kept as in `value`.
    magnitude: Expr


@dataclass(frozen=True)
class Difference:
    """`lhs - rhs`, with coefficients that are mere rounding noise removed unless `exact`."""

    settled: Expr  # expanded
    raw: Expr  # `settled` in its original structure if nothing was removed
    exact: Expr


def symbol(name: str) -> Symbol:
    """The real symbol of a quantity; nothing is known about its sign."""
    return Symbol(name, real=True)


def twin(plain: Symbol) -> Symbol:
    """The symbol standing for `plain` in magnitudes."""
    return Symbol(plain.name, positive=True)


def number(value: float) -> Term:
    """The shortest decimal that rounds to `value`, exactly: `0.01` is 1/100."""
    decimal = Fraction(repr(float(value)))
    exact = Rational(decimal.numerator, decimal.denominator)
    return Term(exact, abs(exact))


def quantity(name: str) -> Term:
    return Term(symbol(name), twin(symbol(name)))


def majorant(expr: Expr) -> Expr:
    """The magnitude of a value that has no history of cancellation."""
    return Add(*(abs(factor) * monomial for monomial, factor in _coefficients(expr).items()))


def substitute(term: Term, plain: Symbol, solution: Term) -> Term:
    """Replaces a quantity by its solution."""
    replacements = {plain: solution.value, twin(plain): solution.magnitude}
    return Term(term.value.xreplace(replacements), term.magnitude.xreplace(replacements))


def difference(lhs: Term, rhs: Term) -> Difference:
    """Subtracts two terms, treating coefficients of the same monomial as `eval.rs` treats numbers."""
    left, right = _coefficients(lhs.value), _coefficients(rhs.value)
    left_sizes, right_sizes = _sizes(lhs), _sizes(rhs)
    settled, exact = [], []
    for monomial in left | right:
        a, b = left.get(monomial, S.Zero), right.get(monomial, S.Zero)
        a_size, b_size = left_sizes.get(monomial, S.Zero), right_sizes.get(monomial, S.Zero)
        exact.append((a - b) * monomial)
        a = S.Zero if abs(a) <= TOLERANCE * a_size else a
        b = S.Zero if abs(b) <= TOLERANCE * b_size else b
        tolerance = max(TOLERANCE * max(abs(a), abs(b)), _NOISE * max(a_size, b_size))
        if abs(a - b) > tolerance:
            settled.append((a - b) * monomial)
    result, exact_result = Add(*settled), Add(*exact)
    raw = lhs.value - rhs.value if result == exact_result else result
    return Difference(settled=result, raw=raw, exact=exact_result)


def settle(term: Term) -> Expr:
    """The value of `term` without terms that cancelled up to rounding."""
    return difference(term, Term(S.Zero, S.Zero)).raw


def _coefficients(expr: Expr) -> dict[Expr, Expr]:
    """Rational coefficients by monomial."""
    pairs = (term.as_coeff_Mul() for term in Add.make_args(expand(expr)))
    return {monomial: factor for factor, monomial in pairs if factor != 0}


def _sizes(term: Term) -> dict[Expr, Expr]:
    twins = (s for s in term.magnitude.free_symbols if s.is_positive)
    return _coefficients(term.magnitude.xreplace({s: symbol(s.name) for s in twins}))
