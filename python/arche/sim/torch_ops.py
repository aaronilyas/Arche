"""Guarded PyTorch operation table for differentiable simulation; undefined inputs yield NaN with zero gradient.
Inputs: `Ops` constructor class; output: configured `Ops` instance backed by `torch.float64` tensors."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any


def build_torch_ops(ops_cls: type[Any]) -> Any:
    """Builds an `Ops` instance using PyTorch tensors with domain-guarded gradients."""
    import torch

    def tensor(x: float) -> Any:
        return torch.tensor(x, dtype=torch.float64)

    def guarded(
        function: Callable[[Any], Any], domain: Callable[[Any], Any], fallback: float = 0.0
    ) -> Callable[[Any], Any]:
        def apply(x: Any) -> Any:
            with torch.no_grad():
                inside = domain(x)
            return torch.where(inside, function(torch.where(inside, x, fallback)), torch.nan)

        return apply

    def guarded2(
        function: Callable[[Any, Any], Any],
        domain: Callable[[Any, Any], Any],
        fb_l: float = 1.0,
        fb_r: float = 1.0,
    ) -> Callable[[Any, Any], Any]:
        def apply(left: Any, right: Any) -> Any:
            with torch.no_grad():
                inside = domain(left, right)
            sl, sr = torch.where(inside, left, fb_l), torch.where(inside, right, fb_r)
            out = function(sl, sr)
            with torch.no_grad():
                ok = inside & torch.isfinite(out)
            return torch.where(ok, out, torch.nan)

        return apply

    def mul(left: Any, right: Any) -> Any:
        with torch.no_grad():
            ok = torch.isfinite(left) & torch.isfinite(right)
            ok = ok & torch.isfinite(torch.where(ok, left, 0.0) * torch.where(ok, right, 0.0))
        return torch.where(ok, torch.where(ok, left, 0.0) * torch.where(ok, right, 0.0), torch.nan)

    def divide(left: Any, right: Any) -> Any:
        with torch.no_grad():
            ok = torch.isfinite(left) & torch.isfinite(right) & (right != 0)
            sl, sr = torch.where(ok, left, 0.0), torch.where(ok, right, 1.0)
            q = sl / sr
            ok = ok & torch.isfinite(q) & torch.isfinite(1.0 / sr) & torch.isfinite(q / sr)
        return torch.where(ok, torch.where(ok, left, 0.0) / torch.where(ok, right, 1.0), torch.nan)

    def power(base: Any, exp: int) -> Any:
        if exp == 0:
            return torch.ones_like(base)
        if exp == 1:
            return base
        fallback = 1.0 if exp < 0 else 0.0
        with torch.no_grad():
            ok = torch.isfinite(base) if exp > 0 else (torch.isfinite(base) & (base != 0))
            sb = torch.where(ok, base, fallback)
            ok = ok & torch.isfinite(sb**exp) & torch.isfinite(exp * (sb ** (exp - 1)))
        return torch.where(ok, torch.where(ok, base, fallback) ** exp, torch.nan)

    def tan_domain(x: Any) -> Any:
        min_cos = math.sqrt(torch.finfo(x.dtype).tiny) * 2.0
        return torch.isfinite(x) & (torch.cos(torch.where(torch.isfinite(x), x, 0.0)).abs() > min_cos)

    def atan2_op(y: Any, x: Any) -> Any:
        both_zero = (y == 0) & (x == 0)
        safe = guarded2(torch.atan2, lambda a, b: torch.isfinite(a) & torch.isfinite(b) & ~((a == 0) & (b == 0)), 0.0, 1.0)
        return torch.where(both_zero, torch.zeros_like(y), safe(y, x))

    def pow2_op(base: Any, exp: Any) -> Any:
        zero_pos = (base == 0) & (exp > 0) & torch.isfinite(exp)
        zero_zero = (base == 0) & (exp == 0)
        safe = guarded2(torch.pow, lambda a, b: torch.isfinite(a) & torch.isfinite(b) & (a > 0), 1.0, 1.0)
        return torch.where(zero_zero, torch.ones_like(base), torch.where(zero_pos, torch.zeros_like(base), safe(base, exp)))

    def round_op(x: Any) -> Any:
        t = torch.trunc(x)
        return torch.where(torch.abs(x - t) >= 0.5, t + torch.sign(x), t)

    return ops_cls(
        constant=tensor,
        functions={
            "exp": guarded(torch.exp, lambda x: torch.isfinite(x) & (x <= math.log(torch.finfo(x.dtype).max) - 1e-6)),
            "sin": guarded(torch.sin, torch.isfinite),
            "cos": guarded(torch.cos, torch.isfinite),
            "tan": guarded(torch.tan, tan_domain),
            "asin": guarded(torch.asin, lambda x: torch.isfinite(x) & (x >= -1.0) & (x <= 1.0)),
            "acos": guarded(torch.acos, lambda x: torch.isfinite(x) & (x >= -1.0) & (x <= 1.0)),
            "atan": guarded(torch.atan, torch.isfinite),
            "sinh": guarded(torch.sinh, torch.isfinite),
            "cosh": guarded(torch.cosh, torch.isfinite),
            "tanh": guarded(torch.tanh, torch.isfinite),
            "abs": guarded(torch.abs, torch.isfinite),
            "ln": guarded(torch.log, lambda x: torch.isfinite(x) & (x > torch.finfo(x.dtype).tiny), 1.0),
            "log10": guarded(torch.log10, lambda x: torch.isfinite(x) & (x > torch.finfo(x.dtype).tiny), 1.0),
            "log2": guarded(torch.log2, lambda x: torch.isfinite(x) & (x > torch.finfo(x.dtype).tiny), 1.0),
            "floor": guarded(torch.floor, torch.isfinite),
            "ceil": guarded(torch.ceil, torch.isfinite),
            "round": guarded(round_op, torch.isfinite),
            # The gradient at zero is infinite, so it is cut off there while the value stays zero.
            "sqrt": lambda x: torch.where(x == 0, 0.0, guarded(torch.sqrt, lambda y: torch.isfinite(y) & (y > 0), 1.0)(x)),
        },
        binary_functions={
            "atan2": atan2_op,
            "min": guarded2(torch.minimum, lambda a, b: torch.isfinite(a) & torch.isfinite(b), 0.0, 0.0),
            "max": guarded2(torch.maximum, lambda a, b: torch.isfinite(a) & torch.isfinite(b), 0.0, 0.0),
            "pow": pow2_op,
        },
        mul=mul,
        divide=divide,
        mod=guarded2(torch.fmod, lambda a, b: torch.isfinite(a) & torch.isfinite(b) & (b != 0), 0.0, 1.0),
        power=power,
        size=lambda *_: 0.0,
    )
