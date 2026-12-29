"""Train/eval split leakage verifier covering task IDs, prompts, specs, parameters, and numeric OOD ranges.
Inputs: train and eval `SpecTask` sequences, optional held-out family IDs; output: `SplitLeakageReport`."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche.env.task_types import SpecTask

__all__ = ["SplitLeakageReport", "check_split_leakage", "normalize_text"]

_NON_ALNUM = re.compile(r"[^a-z0-9\s]+")
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class SplitLeakageReport:
    """Audit report verifying zero prompt, task-id, spec, parameter, OOD-range, or held-out leakage."""

    train_count: int
    eval_count: int
    overlapping_task_ids: tuple[str, ...]
    overlapping_prompts: tuple[str, ...]
    leaked_heldout_families: tuple[str, ...]
    overlapping_family_params: tuple[str, ...]
    overlapping_specs: tuple[str, ...] = ()
    overlapping_ood_ranges: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return not (
            self.overlapping_task_ids
            or self.overlapping_prompts
            or self.leaked_heldout_families
            or self.overlapping_family_params
            or self.overlapping_specs
            or self.overlapping_ood_ranges
        )


def normalize_text(text: str) -> str:
    """Lowercases and normalizes punctuation/whitespace for deterministic overlap matching."""
    cleaned = _NON_ALNUM.sub(" ", text.lower())
    return _WHITESPACE.sub(" ", cleaned).strip()


def _norm_param_val(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        fval = float(val)
        return int(fval) if fval.is_integer() else fval
    if isinstance(val, Mapping):
        return {str(k): _norm_param_val(v) for k, v in sorted(val.items())}
    if isinstance(val, (list, tuple)):
        return [_norm_param_val(x) for x in val]
    return val


def _canonical_params(task: SpecTask) -> str | None:
    params = task.metadata.get("parameters")
    if not isinstance(params, Mapping) or not params:
        return None
    return json.dumps(_norm_param_val(params), sort_keys=True, default=str)


def _norm_source(src: str) -> str:
    return _WHITESPACE.sub(" ", src.strip())


def _find_overlapping_ood_ranges(
    train_tasks: Sequence[SpecTask],
    eval_tasks: Sequence[SpecTask],
) -> tuple[str, ...]:
    train_by_fam: dict[str, list[Mapping[str, Any]]] = {}
    eval_by_fam: dict[str, list[Mapping[str, Any]]] = {}
    for t in train_tasks:
        p = t.metadata.get("parameters")
        if isinstance(p, Mapping):
            train_by_fam.setdefault(t.family_id, []).append(p)
    for t in eval_tasks:
        p = t.metadata.get("parameters")
        if isinstance(p, Mapping):
            eval_by_fam.setdefault(t.family_id, []).append(p)

    overlapping: list[str] = []
    for fid in sorted(set(train_by_fam) & set(eval_by_fam)):
        tr_list, ev_list = train_by_fam[fid], eval_by_fam[fid]
        common_keys = set(tr_list[0]).intersection(*(d.keys() for d in tr_list), *(d.keys() for d in ev_list))
        has_disjoint = False
        for key in sorted(common_keys):
            tr_raw = [d[key] for d in tr_list]
            ev_raw = [d[key] for d in ev_list]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in tr_raw + ev_raw):
                tr_nums = [float(v) for v in tr_raw]
                ev_nums = [float(v) for v in ev_raw]
                if max(tr_nums) < min(ev_nums) or max(ev_nums) < min(tr_nums):
                    has_disjoint = True
                    break
        if not has_disjoint:
            overlapping.append(fid)
    return tuple(overlapping)


def check_split_leakage(
    train_tasks: Sequence[SpecTask],
    eval_tasks: Sequence[SpecTask],
    *,
    heldout_family_ids: Collection[str] = (),
) -> SplitLeakageReport:
    """Verifies zero task-id, prompt, spec, held-out family, parameter, or OOD range overlap between train and eval."""
    heldout = set(heldout_family_ids)
    train_ids = {t.task_id for t in train_tasks}
    eval_ids = {t.task_id for t in eval_tasks}
    train_prompts = {normalize_text(t.prompt) for t in train_tasks}
    eval_prompts = {normalize_text(t.prompt) for t in eval_tasks}
    leaked_heldout = sorted({t.family_id for t in train_tasks if t.family_id in heldout})
    train_fp = {f"{t.family_id}:{cp}" for t in train_tasks if (cp := _canonical_params(t)) is not None}
    eval_fp = {f"{t.family_id}:{cp}" for t in eval_tasks if (cp := _canonical_params(t)) is not None}
    train_specs = {f"{t.family_id}:{_norm_source(t.spec_source)}" for t in train_tasks}
    eval_specs = {f"{t.family_id}:{_norm_source(t.spec_source)}" for t in eval_tasks}
    ood_overlaps = _find_overlapping_ood_ranges(train_tasks, eval_tasks)

    return SplitLeakageReport(
        train_count=len(train_tasks),
        eval_count=len(eval_tasks),
        overlapping_task_ids=tuple(sorted(train_ids & eval_ids)),
        overlapping_prompts=tuple(sorted(train_prompts & eval_prompts)),
        leaked_heldout_families=tuple(leaked_heldout),
        overlapping_family_params=tuple(sorted(train_fp & eval_fp)),
        overlapping_specs=tuple(sorted(train_specs & eval_specs)),
        overlapping_ood_ranges=ood_overlaps,
    )
