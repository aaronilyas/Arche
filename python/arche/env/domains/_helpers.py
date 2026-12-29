"""Shared deterministic parameter samplers and `SpecTask` / `TaskFamily` constructors for STEM domain modules.
Inputs: `random.Random`, disjoint train/eval bounds, `.arc` templates; outputs: typed values, `SpecTask`, `TaskFamily`."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any, TypeVar

from arche.env.task_types import Archetype, SpecTask, Split, TaskBuilder, TaskFamily

__all__ = [
    "fmt",
    "make_family",
    "make_task",
    "qty",
    "split_choice",
    "split_int",
    "split_log_uniform",
    "split_uniform",
    "task_id",
]

T = TypeVar("T")


def _assert_disjoint_ranges(train_range: tuple[float, float], eval_range: tuple[float, float]) -> None:
    t_lo, t_hi = train_range
    e_lo, e_hi = eval_range
    if t_lo > t_hi or e_lo > e_hi:
        raise ValueError(f"invalid interval bounds: train={train_range}, eval={eval_range}")
    if not (t_hi < e_lo or e_hi < t_lo):
        raise ValueError(f"train range {train_range} and eval range {eval_range} must be strictly disjoint")


def split_uniform(
    rng: random.Random,
    split: Split,
    train_range: tuple[float, float],
    eval_range: tuple[float, float],
    *,
    decimals: int | None = 4,
) -> float:
    """Samples a float from strictly disjoint train vs eval intervals."""
    _assert_disjoint_ranges(train_range, eval_range)
    lo, hi = train_range if split == "train" else eval_range
    val = rng.uniform(lo, hi)
    return round(val, decimals) if decimals is not None else val


def split_log_uniform(
    rng: random.Random,
    split: Split,
    train_range: tuple[float, float],
    eval_range: tuple[float, float],
    *,
    sig: int = 5,
) -> float:
    """Samples a positive float log-uniformly from strictly disjoint train vs eval intervals."""
    _assert_disjoint_ranges(train_range, eval_range)
    lo, hi = train_range if split == "train" else eval_range
    if lo <= 0 or hi <= 0:
        raise ValueError(f"log-uniform requires positive bounds, got {(lo, hi)}")
    val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    return float(f"{val:.{sig}g}")


def split_int(
    rng: random.Random,
    split: Split,
    train_range: tuple[int, int],
    eval_range: tuple[int, int],
) -> int:
    """Samples an integer from strictly disjoint inclusive train vs eval bounds."""
    _assert_disjoint_ranges((float(train_range[0]), float(train_range[1])), (float(eval_range[0]), float(eval_range[1])))
    lo, hi = train_range if split == "train" else eval_range
    return rng.randint(lo, hi)


def split_choice(
    rng: random.Random,
    split: Split,
    train_items: Sequence[T],
    eval_items: Sequence[T],
) -> T:
    """Selects an item from strictly disjoint train vs eval item pools."""
    if not train_items or not eval_items:
        raise ValueError("train_items and eval_items must be non-empty")
    overlap = [item for item in train_items if item in eval_items]
    if overlap:
        raise ValueError(f"train_items and eval_items must be strictly disjoint; overlap={overlap[:3]!r}")
    pool = train_items if split == "train" else eval_items
    return pool[rng.randrange(len(pool))]


def fmt(val: float, sig: int = 6) -> str:
    """Formats a numeric value cleanly as an `.arc` literal without `-0`."""
    if val == 0.0:
        return "0"
    return f"{val:.{sig}g}"


def qty(val: float, unit: str) -> dict[str, Any]:
    """Constructs a dimensioned PyO3 input dictionary `{'value': val, 'unit': unit}`."""
    return {"value": float(val), "unit": unit}


def task_id(family_id: str, split: Split, instance_idx: int) -> str:
    """Deterministic unique task identifier for a family, split, and instance index."""
    return f"{family_id}__{split}_{instance_idx:05d}"


def make_task(
    *,
    family_id: str,
    domain: str,
    subdomain: str,
    archetype: Archetype,
    split: Split,
    instance_idx: int,
    difficulty: int,
    prompt: str,
    spec_source: str,
    reference_source: str,
    starter_source: str | None = None,
    entry_fn: str | None = None,
    sample_inputs: dict[str, Any] | None = None,
    expected_output: Any | None = None,
    dummy_candidates: Sequence[str] = (),
    parameters: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> SpecTask:
    """Constructs a validated `SpecTask` with standardized `task_id` and parameter metadata."""
    meta = dict(metadata) if metadata else {}
    if parameters is not None:
        meta["parameters"] = dict(parameters)
    return SpecTask(
        task_id=task_id(family_id, split, instance_idx),
        family_id=family_id,
        domain=domain,
        subdomain=subdomain,
        archetype=archetype,
        split=split,
        difficulty=difficulty,
        prompt=prompt.strip(),
        spec_source=spec_source.strip() + "\n",
        starter_source=starter_source.strip() + "\n" if starter_source is not None else None,
        reference_source=reference_source.strip() + "\n",
        entry_fn=entry_fn,
        sample_inputs=dict(sample_inputs) if sample_inputs else {},
        expected_output=expected_output,
        dummy_candidates=tuple(d.strip() + "\n" for d in dummy_candidates),
        metadata=meta,
    )


def make_family(
    family_id: str,
    domain: str,
    subdomain: str,
    archetype: Archetype,
    difficulty: int,
    builder: TaskBuilder,
    *,
    eval_only: bool = False,
    description: str = "",
) -> TaskFamily:
    """Concise `TaskFamily` constructor for domain pack modules."""
    return TaskFamily(
        family_id=family_id,
        domain=domain,
        subdomain=subdomain,
        archetype=archetype,
        difficulty=difficulty,
        eval_only=eval_only,
        builder=builder,
        description=description,
    )
