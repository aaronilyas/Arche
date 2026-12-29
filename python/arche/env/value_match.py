"""Strict runtime value matching for Arche `RuntimeValueDict` outputs against Python expected values.
Inputs: `runtime_val: dict[str, Any] | None`, `expected: Any`, `rtol`, `atol`; outputs: `bool`."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

__all__ = ["matches_expected"]


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _float_close(actual: Any, expected: Any, rtol: float, atol: float) -> bool:
    if not _is_real(actual) or not _is_real(expected):
        return False
    a, e = float(actual), float(expected)
    if not (math.isfinite(a) and math.isfinite(e)):
        return False
    # Use pure relative tolerance for nonzero expected values so small physical quantities (e.g. 1e-21 J) never vacuously match 0.
    eff_atol = atol if e == 0.0 else 0.0
    return math.isclose(a, e, rel_tol=rtol, abs_tol=eff_atol)


def _match_rat(val: Any, expected: Any, rtol: float, atol: float) -> bool:
    if not isinstance(val, list) or len(val) != 2 or not (_is_int(val[0]) and _is_int(val[1])):
        return False
    actual_frac = Fraction(val[0], val[1])
    if isinstance(expected, Fraction):
        return actual_frac == expected
    if isinstance(expected, (tuple, list)) and len(expected) == 2:
        if not (_is_int(expected[0]) and _is_int(expected[1])):
            return False
        return actual_frac == Fraction(expected[0], expected[1])
    if _is_real(expected):
        return _float_close(float(actual_frac), expected, rtol, atol)
    return False


def _match_complex(val: Any, expected: Any, rtol: float, atol: float) -> bool:
    if not isinstance(val, dict):
        return False
    re_v, im_v = val["re"], val["im"]
    if not (_is_real(re_v) and _is_real(im_v)):
        return False
    if isinstance(expected, complex):
        exp_re, exp_im = expected.real, expected.imag
    elif isinstance(expected, (tuple, list)) and len(expected) == 2:
        if not (_is_real(expected[0]) and _is_real(expected[1])):
            return False
        exp_re, exp_im = float(expected[0]), float(expected[1])
    else:
        return False
    return _float_close(re_v, exp_re, rtol, atol) and _float_close(im_v, exp_im, rtol, atol)


def matches_expected(
    runtime_val: dict[str, Any] | None,
    expected: Any,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-7,
) -> bool:
    """Compares an `arche.run` `RuntimeValueDict` against a Python expected value."""
    if runtime_val is None or not isinstance(runtime_val, dict):
        return False
    try:
        kind = runtime_val.get("kind")
        val = runtime_val.get("value")

        if kind == "Scalar":
            return _float_close(val, expected, rtol, atol)
        if kind == "Int":
            return _is_int(val) and _is_int(expected) and val == expected
        if kind == "Bool":
            return isinstance(val, bool) and isinstance(expected, bool) and val is expected
        if kind == "Rat":
            return _match_rat(val, expected, rtol, atol)
        if kind == "Complex":
            return _match_complex(val, expected, rtol, atol)
        if kind == "Vector":
            if not isinstance(val, list) or not isinstance(expected, (list, tuple)) or len(val) != len(expected):
                return False
            return all(_float_close(a, b, rtol, atol) for a, b in zip(val, expected))
        if kind == "Matrix":
            if not isinstance(val, list) or not isinstance(expected, (list, tuple)) or len(val) != len(expected):
                return False
            return all(
                isinstance(r_a, list)
                and isinstance(r_b, (list, tuple))
                and len(r_a) == len(r_b)
                and all(_float_close(a, b, rtol, atol) for a, b in zip(r_a, r_b))
                for r_a, r_b in zip(val, expected)
            )
        if kind in ("List", "Tuple"):
            if not isinstance(val, list) or not isinstance(expected, (list, tuple)) or len(val) != len(expected):
                return False
            return all(matches_expected(item, exp_item, rtol=rtol, atol=atol) for item, exp_item in zip(val, expected))
        return val == expected
    except (ZeroDivisionError, ValueError, TypeError, KeyError):
        return False
