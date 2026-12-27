"""Elimination of quantities by the equations that a system assumes, only where that loses no solutions.
Inputs: `list` of relations, `Env` (extended in place); output: the number of equations left unused (`int`)."""

from __future__ import annotations

from typing import Any

from sympy import Add, Expr, S, Symbol

from arche.oracles.postfix import Env, Undefined, evaluate
from arche.oracles.signs import Undecided, constant, nonzero
from arche.oracles.terms import Term, difference, majorant, substitute, twin


class Inconsistent(Exception):
    """The assumptions have no common solution, so they would imply anything."""


def eliminate(assumptions: list[dict[str, Any]], env: Env, *, exact: bool = False) -> int:
    """Solves equations for quantities they are linear in and adds the solutions to `env`, until none is
    left that can be used. Raises `Inconsistent` if one is found to hold nowhere."""
    pending = assumptions
    while True:
        unused = [relation for relation in pending if not _use(relation, env, exact=exact)]
        if len(unused) == len(pending):
            return len(unused)
        # What is known by now may have made the others usable.
        pending = unused


def _use(relation: dict[str, Any], env: Env, *, exact: bool = False) -> bool:
    if relation["op"] != "Eq":
        return False
    try:
        lhs, rhs = evaluate(relation["lhs"], env), evaluate(relation["rhs"], env)
    except Undefined as error:
        raise Inconsistent(f"an equation contains an {error}") from error
    except Undecided:
        # The equation itself might be undefined for some values, so nothing is concluded from it.
        return False
    diff = difference(lhs, rhs)
    residual = diff.exact if exact else diff.settled
    if not residual.free_symbols:
        if constant(residual, exact=exact) != 0:
            raise Inconsistent("an equation is numerically false")
        return True
    solution = _solve(residual, relation["lhs"], exact=exact)
    if solution is None:
        if nonzero(residual, thorough=False, exact=exact):
            raise Inconsistent("an equation has no solution")
        return False

    unknown, coefficient, value = solution
    terms = (lhs.magnitude + rhs.magnitude).xreplace({twin(unknown): S.Zero})
    solved = Term(value, terms * majorant(1 / coefficient))
    for name, term in env.items():
        env[name] = substitute(term, unknown, solved)
    env[unknown.name] = solved
    return True


def _solve(residual: Expr, defined: list[Any], *, exact: bool = False) -> tuple[Symbol, Expr, Expr] | None:
    """Solves `residual = 0`, given in expanded form, for a symbol whose coefficient is nonzero everywhere.
    Returns the symbol, its coefficient, and its value."""
    candidates = []
    for unknown in residual.free_symbols:
        coefficients, rest = [], []
        for term in Add.make_args(residual):
            factor, dependent = term.as_independent(unknown, as_Add=False)
            if dependent == 1:
                rest.append(term)
            elif dependent == unknown:
                coefficients.append(factor)
            else:
                break
        else:
            candidates.append((unknown, Add(*coefficients), -Add(*rest)))

    def preference(candidate: tuple[Symbol, Expr, Expr]) -> tuple[bool, bool, str]:
        unknown, coefficient, _ = candidate
        is_definition = defined == [{"Quantity": unknown.name}]
        return not coefficient.is_Rational, not is_definition, unknown.name

    for unknown, coefficient, negated_rest in sorted(candidates, key=preference):
        if nonzero(coefficient, exact=exact):
            return unknown, coefficient, negated_rest / coefficient
    return None
