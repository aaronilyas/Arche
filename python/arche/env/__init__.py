"""Stateful RL and physics simulation environments plus procedural curriculum generation for Arche.
Inputs: seeds, `.arc` programs, states, controls, actions; outputs: `Scenario`, `CodeStepResult`, `StateStepResult`."""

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
from arche.env.curriculum import FAULT_KINDS, CurriculumGenerator, Scenario
from arche.env.state_env import NextStateEnv, StateObservation, StateStepResult

__all__ = [
    "BENCHMARK_DOMAINS",
    "CodeObservation",
    "CodeRepairEnv",
    "CodeStepResult",
    "CurriculumGenerator",
    "DomainBenchmarkResult",
    "DomainBenchmarkSpec",
    "FAULT_KINDS",
    "NextStateEnv",
    "Scenario",
    "StateObservation",
    "StateStepResult",
    "build_code_repair_suite",
    "build_multidomain_suite",
    "run_multidomain_benchmark",
]
