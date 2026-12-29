"""Core immutable task, family, and registry types for Arche's multi-domain STEM RLVR curriculum.
Inputs: `TaskFamily` specs, seeded `random.Random`, split/filter selectors; outputs: `SpecTask`s and filtered registries."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "ARCHETYPES",
    "Archetype",
    "EvalMode",
    "SpecTask",
    "Split",
    "TaskBuilder",
    "TaskFamily",
    "TaskFamilyRegistry",
]

Archetype = Literal["derive_proof", "fn_synthesis", "physical_model", "bug_repair"]
Split = Literal["train", "eval"]
EvalMode = Literal["heldout_families", "ood_params", "all"]

ARCHETYPES: tuple[Archetype, ...] = (
    "derive_proof",
    "fn_synthesis",
    "physical_model",
    "bug_repair",
)


@dataclass(frozen=True)
class SpecTask:
    """An immutable, locked-spec RLVR STEM task across derive, synthesis, modeling, or bug repair."""

    task_id: str
    family_id: str
    domain: str
    subdomain: str
    archetype: Archetype
    split: Split
    difficulty: int
    prompt: str
    spec_source: str
    starter_source: str | None
    reference_source: str
    entry_fn: str | None
    sample_inputs: dict[str, Any]
    expected_output: Any | None
    dummy_candidates: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task_id or not self.family_id or not self.domain:
            raise ValueError("task_id, family_id, and domain must be non-empty")
        if self.archetype not in ARCHETYPES:
            raise ValueError(f"unknown archetype {self.archetype!r}; expected one of {ARCHETYPES}")
        if self.split not in ("train", "eval"):
            raise ValueError(f"unknown split {self.split!r}; expected 'train' or 'eval'")
        if not 1 <= self.difficulty <= 5:
            raise ValueError(f"difficulty must be in 1..5, got {self.difficulty}")
        if not self.prompt.strip() or not self.spec_source.strip() or not self.reference_source.strip():
            raise ValueError(f"task {self.task_id}: prompt, spec_source, and reference_source must be non-empty")
        if self.archetype == "bug_repair" and not (self.starter_source and self.starter_source.strip()):
            raise ValueError(f"bug_repair task {self.task_id} must provide a non-empty starter_source")
        if not self.dummy_candidates and self.archetype != "bug_repair":
            raise ValueError(f"task {self.task_id} must provide at least one dummy candidate")


TaskBuilder = Callable[[random.Random, Split, int], SpecTask]


@dataclass(frozen=True)
class TaskFamily:
    """A parameterized STEM task family producing disjoint train/eval `SpecTask` instances."""

    family_id: str
    domain: str
    subdomain: str
    archetype: Archetype
    difficulty: int
    eval_only: bool
    builder: TaskBuilder
    description: str = ""

    def __post_init__(self) -> None:
        if not self.family_id or not self.domain or not self.subdomain:
            raise ValueError("family_id, domain, and subdomain must be non-empty")
        if self.archetype not in ARCHETYPES:
            raise ValueError(f"unknown archetype {self.archetype!r}")
        if not 1 <= self.difficulty <= 5:
            raise ValueError(f"difficulty must be in 1..5, got {self.difficulty}")

    def build(self, rng: random.Random, split: Split, instance_idx: int) -> SpecTask:
        """Instantiates one concrete `SpecTask` and checks metadata consistency with this family."""
        if self.eval_only and split == "train":
            raise ValueError(f"held-out eval family {self.family_id!r} cannot be sampled for train split")
        task = self.builder(rng, split, instance_idx)
        if task.family_id != self.family_id:
            raise ValueError(f"builder emitted family_id={task.family_id!r}, expected {self.family_id!r}")
        if task.domain != self.domain:
            raise ValueError(f"builder emitted domain={task.domain!r}, expected {self.domain!r}")
        if task.subdomain != self.subdomain:
            raise ValueError(f"builder emitted subdomain={task.subdomain!r}, expected {self.subdomain!r}")
        if task.archetype != self.archetype:
            raise ValueError(f"builder emitted archetype={task.archetype!r}, expected {self.archetype!r}")
        if task.difficulty != self.difficulty:
            raise ValueError(f"builder emitted difficulty={task.difficulty!r}, expected {self.difficulty!r}")
        if task.split != split:
            raise ValueError(f"builder emitted split={task.split!r}, expected {split!r}")
        return task


class TaskFamilyRegistry:
    """Deterministic registry of `TaskFamily` definitions with domain, archetype, and split filtering."""

    def __init__(self, families: Iterable[TaskFamily] = ()) -> None:
        self._families: dict[str, TaskFamily] = {}
        self.register_many(families)

    def register(self, family: TaskFamily) -> None:
        if family.family_id in self._families:
            raise ValueError(f"duplicate task family_id {family.family_id!r}")
        self._families[family.family_id] = family

    def register_many(self, families: Iterable[TaskFamily]) -> None:
        for fam in families:
            self.register(fam)

    def __len__(self) -> int:
        return len(self._families)

    def get(self, family_id: str) -> TaskFamily:
        return self._families[family_id]

    def all_families(self) -> tuple[TaskFamily, ...]:
        return tuple(self._families.values())

    def domains(self) -> tuple[str, ...]:
        return tuple(sorted({f.domain for f in self._families.values()}))

    def heldout_family_ids(self) -> frozenset[str]:
        return frozenset(f.family_id for f in self._families.values() if f.eval_only)

    def filter(
        self,
        *,
        split: Split,
        eval_mode: EvalMode = "all",
        domains: Sequence[str] | None = None,
        archetypes: Sequence[Archetype] | None = None,
        difficulties: Sequence[int] | None = None,
    ) -> tuple[TaskFamily, ...]:
        """Filters registered families by split, eval mode, domain, archetype, and difficulty."""
        if split not in ("train", "eval"):
            raise ValueError(f"unknown split {split!r}; expected 'train' or 'eval'")
        if eval_mode not in ("heldout_families", "ood_params", "all"):
            raise ValueError(f"unknown eval_mode {eval_mode!r}; expected 'heldout_families', 'ood_params', or 'all'")

        dom_set: set[str] | None = None
        if domains is not None:
            if isinstance(domains, (str, bytes)):
                raise TypeError("domains must be a sequence of domain names, not a bare string")
            dom_set = set(domains)
            known_domains = set(self.domains())
            unknown_doms = sorted(dom_set - known_domains)
            if unknown_doms:
                raise ValueError(f"unknown domain(s): {unknown_doms}; known={sorted(known_domains)}")

        arch_set: set[str] | None = None
        if archetypes is not None:
            if isinstance(archetypes, (str, bytes)):
                raise TypeError("archetypes must be a sequence of archetype names, not a bare string")
            arch_set = set(archetypes)
            unknown_arch = sorted(arch_set - set(ARCHETYPES))
            if unknown_arch:
                raise ValueError(f"unknown archetype(s): {unknown_arch}; expected subset of {ARCHETYPES}")

        diff_set: set[int] | None = None
        if difficulties is not None:
            if isinstance(difficulties, (str, bytes)):
                raise TypeError("difficulties must be a sequence of ints in 1..5, not a bare string")
            bad_diffs = [d for d in difficulties if not isinstance(d, int) or isinstance(d, bool) or not 1 <= d <= 5]
            if bad_diffs:
                raise ValueError(f"invalid difficulty value(s): {bad_diffs}; expected integers in 1..5")
            diff_set = set(difficulties)

        selected: list[TaskFamily] = []
        for fam in self._families.values():
            if split == "train" and fam.eval_only:
                continue
            if split == "eval":
                if eval_mode == "heldout_families" and not fam.eval_only:
                    continue
                if eval_mode == "ood_params" and fam.eval_only:
                    continue
            if dom_set is not None and fam.domain not in dom_set:
                continue
            if arch_set is not None and fam.archetype not in arch_set:
                continue
            if diff_set is not None and fam.difficulty not in diff_set:
                continue
            selected.append(fam)
        return tuple(selected)
