"""Sign and zero tests over all real values of an expression's symbols; `True` and `False` are proofs.
Inputs: `sympy.Expr` over real symbols, defined everywhere; outputs: `bool`, `bool | None`, or a `sympy.Expr` number."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count

from sympy import Abs, Add, Expr, Poly, Rational, S, cos, expand, factor, fraction, simplify, sin, tanh, together
from sympy.polys.polyerrors import BasePolynomialError

# Relative difference up to which two values count as equal, as in `eval.rs`.
TOLERANCE = Rational(1, 10**12)
_DIGITS = 30


class Undecided(Exception):
    """No proof was found; the message says what is missing."""


def constant(expr: Expr, *, exact: bool = False) -> Expr:
    """The value of an expression without symbols: rational, or a float that is zero if its terms cancel."""
    expr = expand(expr)
    if expr.is_Rational:
        return expr
    if exact:
        simplified = simplify(expr)
        if simplified.is_Rational:
            return simplified
        expr = expand(simplified)
    # `strict` raises rather than returning digits that cancellation has made meaningless.
    terms = [term.evalf(_DIGITS, strict=True) for term in Add.make_args(expr)]
    total = Add(*terms)
    if not (total.is_Float or total.is_Rational) or not total.is_finite:
        raise Undecided("a constant has no finite real value")
    scale = max(map(abs, terms), default=S.One)
    if exact:
        if abs(total) <= Rational(1, 10 ** (_DIGITS - 6)) * scale:
            raise Undecided("cannot certify exact zero for a non-rational constant")
        return total
    return S.Zero if abs(total) <= TOLERANCE * scale else total


def positive(expr: Expr, strict: bool, thorough: bool = True, *, exact: bool = False) -> bool | None:
    """Whether `expr > 0` everywhere, or `expr >= 0` if not `strict`; `False` if that fails somewhere.
    Without `thorough`, only cheap tests are tried, here and below."""
    verdict = _polynomial_positive(expr, strict, exact=exact)
    if verdict is not None:
        return verdict
    for form in _forms(expr, thorough):
        if form.is_positive or (form.is_nonnegative and not strict):
            return True
        if form.is_negative or (form.is_nonpositive and strict):
            return False
    return None


def nonzero(expr: Expr, thorough: bool = True, *, exact: bool = False) -> bool:
    """Whether `expr` is proven to vanish nowhere."""
    if not expr.free_symbols:
        return bool(constant(expr, exact=exact) != 0)
    if _polynomial_positive(expr, True, exact=exact) or _polynomial_positive(-expr, True, exact=exact):
        return True
    return any(form.is_zero is False for form in _forms(expr, thorough))


def vanishes(expr: Expr, thorough: bool = True, *, exact: bool = False) -> bool:
    """Whether `expr` is proven to be zero everywhere."""
    if not expr.free_symbols:
        return bool(constant(expr, exact=exact) == 0)
    return any(form == 0 for form in _forms(expr, thorough))


def _forms(expr: Expr, thorough: bool) -> Iterator[Expr]:
    """Equivalent forms, cheapest first, whose signs SymPy may see from the signs of their parts."""
    yield expr
    yield expand(expr)
    if thorough:
        yield factor(expr)
        yield simplify(expr)


def _polynomial_positive(expr: Expr, strict: bool, *, exact: bool = False) -> bool | None:
    """Decides `positive` exactly, by counting real roots, for rational functions of one symbol.
    One other subexpression, e.g. `exp(x)`, may take the symbol's place, but then nothing is refuted."""
    numerator, denominator = fraction(together(expr)) if expr.free_symbols else (expr, 1)
    # The denominator vanishes nowhere, so the product has the sign of the quotient.
    product = numerator * denominator
    if not product.free_symbols:
        value = constant(product, exact=exact)
        return bool(value > 0 or (value == 0 and not strict))
    try:
        poly = Poly(product)
    except BasePolynomialError:
        return None
    if len(poly.gens) != 1 or not (poly.domain.is_ZZ or poly.domain.is_QQ) or poly.is_zero:
        return None
    variable = poly.gen
    refuted = False if variable.is_Symbol else None
    if variable.is_positive:
        _, poly = poly.terms_gcd()

    low, high = _range(variable)
    for part, multiplicity in poly.sqf_list()[1]:
        roots = part.count_roots(low, high)
        if not strict:
            # Only an interior root of odd multiplicity changes the sign.
            ends = sum(end is not None and part.eval(end) == 0 for end in (low, high))
            roots = (roots - ends) * (multiplicity % 2)
        if roots:
            return refuted
    # The sign is now the same at all points that are not roots; (0, 1) lies in every range.
    samples = (poly.eval(Rational(1, n)) for n in count(2))
    return True if next(value for value in samples if value != 0) > 0 else refuted


def _range(variable: Expr) -> tuple[int | None, int | None]:
    """Closed bounds on the values of `variable`."""
    if isinstance(variable, (sin, cos, tanh)):
        return -1, 1
    if isinstance(variable, Abs) or variable.is_nonnegative:
        return 0, None
    return None, None
