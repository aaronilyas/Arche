"""Self-verification, runtime checking, and anti-dummy soundness gate for locked-spec STEM curriculum tasks.
Inputs: `SpecTask` or `MultiDomainCurriculum`, tier flags, timeout; outputs: `TaskValidationResult`, `CurriculumValidationReport`."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import arche
from arche.env.task_types import SpecTask, Split
from arche.env.value_match import matches_expected

if TYPE_CHECKING:
    from arche.env.stem_curriculum import MultiDomainCurriculum

__all__ = [
    "CurriculumValidationReport",
    "TaskValidationResult",
    "matches_expected",
    "validate_curriculum",
    "validate_task",
]


@dataclass(frozen=True)
class TaskValidationResult:
    """Outcome of verifying one `SpecTask` reference, runtime output, and anti-dummy candidates."""

    task_id: str
    family_id: str
    reference_passed: bool
    runtime_passed: bool
    dummies_checked: int
    dummies_passed: int
    errors: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.reference_passed and self.runtime_passed and self.dummies_passed == 0 and not self.errors


@dataclass(frozen=True)
class CurriculumValidationReport:
    """Aggregated soundness report across a curriculum validation sweep."""

    total_tasks: int
    families_checked: int
    reference_passed: int
    runtime_passed: int
    dummies_checked: int
    dummies_passed: int
    tier2_checked: int
    tier2_passed: int
    failures: tuple[TaskValidationResult, ...]

    @property
    def reference_pass_rate(self) -> float:
        return self.reference_passed / self.total_tasks if self.total_tasks else 0.0

    @property
    def dummy_pass_rate(self) -> float:
        return self.dummies_passed / self.dummies_checked if self.dummies_checked else 0.0

    @property
    def passed(self) -> bool:
        return (
            self.total_tasks > 0
            and self.reference_passed == self.total_tasks
            and self.runtime_passed == self.total_tasks
            and self.dummies_passed == 0
            and self.tier2_passed == self.tier2_checked
            and not self.failures
        )


def _run_reference(task: SpecTask) -> dict[str, Any]:
    assert task.entry_fn is not None
    out = arche.run(task.reference_source, task.entry_fn, task.sample_inputs)
    if out["diagnostics"] and out["value"] is None:
        combined = task.spec_source + "\n" + task.reference_source
        retry = arche.run(combined, task.entry_fn, task.sample_inputs)
        if not retry["diagnostics"] and retry["value"] is not None:
            return retry
    return out


def validate_task(
    task: SpecTask,
    *,
    certify_tier2: bool = False,
    timeout: float = 5.0,
) -> TaskValidationResult:
    """Validates reference verification, runtime execution, and 0%-pass anti-dummy gate for one `SpecTask`."""
    errors: list[str] = []

    if certify_tier2:
        cert = arche.certify_against_spec(task.spec_source, task.reference_source, timeout=timeout)
        rep = cert.report
        ref_ok = (
            cert.passed
            and not rep["diagnostics"]
            and rep["status"] in ("Verified", "Conditional")
        )
        if not ref_ok:
            msg = f"tier2 reference failed: status={rep['status']}, diags={rep['diagnostics'][:2]}"
            failed_certs = [c.message for c in cert.certificates if not c.passed][:2]
            if failed_certs:
                msg += f", certs={failed_certs}"
            errors.append(msg)
    else:
        rep = arche.verify_against_spec(task.spec_source, task.reference_source)
        ref_ok = not rep["diagnostics"] and rep["status"] in ("Verified", "Conditional")
        if not ref_ok:
            errors.append(f"tier1 reference failed: status={rep['status']}, diags={rep['diagnostics'][:2]}")

    runtime_ok = True
    if task.entry_fn is not None:
        out = _run_reference(task)
        if out["diagnostics"] or out["value"] is None:
            runtime_ok = False
            errors.append(f"runtime error for {task.entry_fn}: {out['diagnostics'][:2]}")
        elif task.expected_output is not None and not matches_expected(out["value"], task.expected_output):
            runtime_ok = False
            errors.append(f"runtime mismatch for {task.entry_fn}: got {out['value']!r}, expected {task.expected_output!r}")

    dummies: list[str] = list(task.dummy_candidates)
    if task.archetype == "bug_repair" and task.starter_source is not None:
        dummies.append(task.starter_source)

    dummies_passed = 0
    if not dummies:
        errors.append("no dummy candidates provided for anti-dummy gate")
    else:
        dummy_reps = arche.verify_against_spec_batch(task.spec_source, dummies)
        for idx, (cand, drep) in enumerate(zip(dummies, dummy_reps)):
            if drep["status"] == "Rejected" or bool(drep["diagnostics"]):
                continue
            # Also escalate when system_equations is non-empty: verify.rs returns Verified before Tier-2 algebraic consistency checks.
            if drep["status"] == "Conditional" or bool(drep.get("system_equations")):
                dcert = arche.certify_against_spec(task.spec_source, cand, timeout=timeout)
                if not dcert.passed:
                    continue
            dummies_passed += 1
            errors.append(f"dummy #{idx} unexpectedly passed (status={drep['status']})")

    return TaskValidationResult(
        task_id=task.task_id,
        family_id=task.family_id,
        reference_passed=ref_ok,
        runtime_passed=runtime_ok,
        dummies_checked=len(dummies),
        dummies_passed=dummies_passed,
        errors=tuple(errors),
    )


def _select_stratified(tasks: Sequence[SpecTask], k: int) -> list[SpecTask]:
    if k <= 0 or not tasks:
        return []
    if k >= len(tasks):
        return list(tasks)
    by_bucket: dict[tuple[str, str], list[SpecTask]] = {}
    for t in tasks:
        by_bucket.setdefault((t.domain, t.archetype), []).append(t)
    selected: list[SpecTask] = []
    buckets = [by_bucket[key] for key in sorted(by_bucket)]
    pos = 0
    while len(selected) < k:
        added = False
        for bucket in buckets:
            if pos < len(bucket) and len(selected) < k:
                selected.append(bucket[pos])
                added = True
        if not added:
            break
        pos += 1
    return selected


def validate_curriculum(
    curriculum: MultiDomainCurriculum,
    *,
    seed: int = 0,
    per_family: int = 1,
    certify_tier2: bool = False,
    tier2_sample: int = 0,
    timeout: float = 5.0,
) -> CurriculumValidationReport:
    """Validates every family in `curriculum` across reference, runtime, anti-dummy, and optional Tier-2 checks."""
    rng = random.Random(seed)
    tasks: list[SpecTask] = []
    families = curriculum.registry.all_families()
    for fam in families:
        splits: tuple[Split, ...] = ("eval",) if fam.eval_only else ("train", "eval")
        for sp in splits:
            for idx in range(per_family):
                tasks.append(fam.build(rng, sp, idx))

    results: list[TaskValidationResult] = []
    failures_by_id: dict[str, TaskValidationResult] = {}
    for task in tasks:
        res = validate_task(task, certify_tier2=certify_tier2, timeout=timeout)
        results.append(res)
        if not res.passed:
            failures_by_id[task.task_id] = res

    tier2_checked = len(tasks) if certify_tier2 else 0
    tier2_passed = sum(1 for r in results if r.passed) if certify_tier2 else 0

    if not certify_tier2 and tier2_sample > 0:
        sampled = _select_stratified(tasks, tier2_sample)
        tier2_checked = len(sampled)
        for task in sampled:
            t2_res = validate_task(task, certify_tier2=True, timeout=timeout)
            if t2_res.passed:
                tier2_passed += 1
            else:
                failures_by_id[task.task_id] = t2_res

    return CurriculumValidationReport(
        total_tasks=len(results),
        families_checked=len(families),
        reference_passed=sum(1 for r in results if r.reference_passed),
        runtime_passed=sum(1 for r in results if r.runtime_passed),
        dummies_checked=sum(r.dummies_checked for r in results),
        dummies_passed=sum(r.dummies_passed for r in results),
        tier2_checked=tier2_checked,
        tier2_passed=tier2_passed,
        failures=tuple(failures_by_id.values()),
    )
