"""Deterministic multi-domain STEM RLVR curriculum sampling locked-spec `SpecTask` instances across train and eval splits.
Inputs: RNG `seed`, sample count `n`, optional domain/archetype/difficulty/`eval_mode` filters; outputs: `list[SpecTask]`."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import Any

from arche.env.domains import all_domain_families
from arche.env.task_types import (
    ARCHETYPES,
    Archetype,
    EvalMode,
    SpecTask,
    Split,
    TaskFamily,
    TaskFamilyRegistry,
)

__all__ = ["MultiDomainCurriculum"]


class MultiDomainCurriculum:
    """Seeded procedural generator of multi-domain STEM RLVR tasks backed by immutable `.arc` specs."""

    def __init__(
        self,
        seed: int = 0,
        *,
        families: Sequence[TaskFamily] | None = None,
    ) -> None:
        self.seed = int(seed)
        source_families = tuple(families) if families is not None else all_domain_families()
        self._registry = TaskFamilyRegistry(source_families)
        self._rngs: dict[Split, random.Random] = {
            "train": random.Random(self.seed * 1009 + 17),
            "eval": random.Random(self.seed * 1009 + 31),
        }
        self._family_counters: dict[tuple[Split, str], int] = {}
        self._pool_orders: dict[tuple[Any, ...], tuple[TaskFamily, ...]] = {}
        self._pool_cursors: dict[tuple[Any, ...], int] = {}

    @property
    def registry(self) -> TaskFamilyRegistry:
        return self._registry

    @property
    def domains(self) -> tuple[str, ...]:
        return self._registry.domains()

    @property
    def heldout_family_ids(self) -> frozenset[str]:
        return self._registry.heldout_family_ids()

    def family_count(self) -> int:
        return len(self._registry)

    def summary(self) -> dict[str, Any]:
        """Returns exact registered family counts broken down by domain, archetype, difficulty, and eval_only."""
        by_domain: dict[str, int] = {}
        by_archetype: dict[str, int] = {a: 0 for a in ARCHETYPES}
        by_difficulty: dict[int, int] = {d: 0 for d in range(1, 6)}
        heldout_by_domain: dict[str, int] = {}
        for fam in self._registry.all_families():
            by_domain[fam.domain] = by_domain.get(fam.domain, 0) + 1
            by_archetype[fam.archetype] = by_archetype.get(fam.archetype, 0) + 1
            by_difficulty[fam.difficulty] = by_difficulty.get(fam.difficulty, 0) + 1
            if fam.eval_only:
                heldout_by_domain[fam.domain] = heldout_by_domain.get(fam.domain, 0) + 1
        return {
            "total_families": len(self._registry),
            "heldout_families": sum(heldout_by_domain.values()),
            "train_eligible_families": len(self._registry) - sum(heldout_by_domain.values()),
            "by_domain": dict(sorted(by_domain.items())),
            "heldout_by_domain": dict(sorted(heldout_by_domain.items())),
            "by_archetype": by_archetype,
            "by_difficulty": by_difficulty,
        }

    def sample_train(
        self,
        n: int,
        *,
        domains: Sequence[str] | None = None,
        archetypes: Sequence[Archetype] | None = None,
        difficulties: Sequence[int] | None = None,
    ) -> list[SpecTask]:
        """Samples `n` training tasks from train-eligible families using training parameter regimes."""
        return self._sample(
            n,
            split="train",
            eval_mode="all",
            domains=domains,
            archetypes=archetypes,
            difficulties=difficulties,
        )

    def sample_eval(
        self,
        n: int,
        *,
        domains: Sequence[str] | None = None,
        archetypes: Sequence[Archetype] | None = None,
        difficulties: Sequence[int] | None = None,
        eval_mode: EvalMode = "all",
    ) -> list[SpecTask]:
        """Samples `n` evaluation tasks from held-out families, OOD parameter regimes, or both."""
        return self._sample(
            n,
            split="eval",
            eval_mode=eval_mode,
            domains=domains,
            archetypes=archetypes,
            difficulties=difficulties,
        )

    def _sample(
        self,
        n: int,
        *,
        split: Split,
        eval_mode: EvalMode,
        domains: Sequence[str] | None,
        archetypes: Sequence[Archetype] | None,
        difficulties: Sequence[int] | None,
    ) -> list[SpecTask]:
        if n < 0:
            raise ValueError(f"sample count must be non-negative, got {n}")
        if isinstance(domains, (str, bytes)) or isinstance(archetypes, (str, bytes)) or isinstance(difficulties, (str, bytes)):
            raise TypeError("domains, archetypes, and difficulties must be sequences, not bare strings")
        if n == 0:
            self._registry.filter(
                split=split,
                eval_mode=eval_mode,
                domains=domains,
                archetypes=archetypes,
                difficulties=difficulties,
            )
            return []

        filter_key = (
            split,
            eval_mode,
            tuple(sorted(set(domains))) if domains is not None else None,
            tuple(sorted(set(archetypes))) if archetypes is not None else None,
            tuple(sorted(set(difficulties))) if difficulties is not None else None,
        )
        order = self._pool_orders.get(filter_key)
        if order is None:
            pool = list(
                self._registry.filter(
                    split=split,
                    eval_mode=eval_mode,
                    domains=domains,
                    archetypes=archetypes,
                    difficulties=difficulties,
                )
            )
            if not pool:
                raise ValueError(
                    f"no task families match split={split!r}, eval_mode={eval_mode!r}, "
                    f"domains={domains!r}, archetypes={archetypes!r}, difficulties={difficulties!r}"
                )
            digest = hashlib.sha256(f"{self.seed}:{filter_key!r}".encode()).digest()
            order_rng = random.Random(int.from_bytes(digest[:8], "big"))
            order_rng.shuffle(pool)
            order = tuple(pool)
            self._pool_orders[filter_key] = order

        rng = self._rngs[split]
        tasks: list[SpecTask] = []
        cursor = self._pool_cursors.get(filter_key, 0)
        for offset in range(n):
            fam = order[(cursor + offset) % len(order)]
            key = (split, fam.family_id)
            inst_idx = self._family_counters.get(key, 0)
            self._family_counters[key] = inst_idx + 1
            tasks.append(fam.build(rng, split, inst_idx))
        self._pool_cursors[filter_key] = cursor + n
        return tasks
