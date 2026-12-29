"""Stateful RL and physics simulation environments plus procedural multi-domain STEM curricula for Arche.
Inputs: seeds, `.arc` programs, states, controls, actions; outputs: `Scenario`, `SpecTask`, `CodeStepResult`, `StateStepResult`."""

from __future__ import annotations

from arche.env.benchmarks import (
    BENCHMARK_DOMAINS,
    DomainBenchmarkResult,
    DomainBenchmarkSpec,
    build_code_repair_suite,
    build_multidomain_suite,
    run_multidomain_benchmark,
)
from arche.env.code_env import CodeObservation, CodeRepairEnv, CodeStepResult
from arche.env.contamination import (
    ContaminationMatch,
    ContaminationReport,
    SplitLeakageReport,
    check_benchmark_contamination,
    check_split_leakage,
    load_benchmark_prompts,
)
from arche.env.curriculum import FAULT_KINDS, CurriculumGenerator, Scenario
from arche.env.state_env import NextStateEnv, StateObservation, StateStepResult
from arche.env.stem_curriculum import MultiDomainCurriculum
from arche.env.task_types import (
    ARCHETYPES,
    Archetype,
    EvalMode,
    SpecTask,
    Split,
    TaskFamily,
    TaskFamilyRegistry,
)
from arche.env.validator import (
    CurriculumValidationReport,
    TaskValidationResult,
    validate_curriculum,
    validate_task,
)

__all__ = [
    "ARCHETYPES",
    "Archetype",
    "BENCHMARK_DOMAINS",
    "CodeObservation",
    "CodeRepairEnv",
    "CodeStepResult",
    "ContaminationMatch",
    "ContaminationReport",
    "CurriculumGenerator",
    "CurriculumValidationReport",
    "DomainBenchmarkResult",
    "DomainBenchmarkSpec",
    "EvalMode",
    "FAULT_KINDS",
    "MultiDomainCurriculum",
    "NextStateEnv",
    "Scenario",
    "SpecTask",
    "Split",
    "SplitLeakageReport",
    "StateObservation",
    "StateStepResult",
    "TaskFamily",
    "TaskFamilyRegistry",
    "TaskValidationResult",
    "build_code_repair_suite",
    "build_multidomain_suite",
    "check_benchmark_contamination",
    "check_split_leakage",
    "load_benchmark_prompts",
    "run_multidomain_benchmark",
    "validate_curriculum",
    "validate_task",
]
