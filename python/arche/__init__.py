"""Public Python API of Arche: verification, execution, certification, RL environments, simulation, and error-gated training.
Inputs: `.arc` sources, paths, scenarios, states; outputs: reports, run outcomes, `Certification`, `ErrorSignal`, `StepResult`, `UpdateRecord`."""

from typing import TYPE_CHECKING, Any

from arche._native import (
    run,
    verify,
    verify_against_spec,
    verify_against_spec_batch,
    verify_batch,
    version,
)
from arche.certification import (
    Certification,
    certify,
    certify_against_spec,
    certify_against_spec_batch,
    certify_batch,
)
from arche.env import (
    ARCHETYPES,
    CodeObservation,
    CodeRepairEnv,
    CodeStepResult,
    ContaminationReport,
    CurriculumGenerator,
    CurriculumValidationReport,
    MultiDomainCurriculum,
    NextStateEnv,
    Scenario,
    SpecTask,
    SplitLeakageReport,
    StateObservation,
    StateStepResult,
    TaskFamily,
    TaskFamilyRegistry,
    TaskValidationResult,
    check_benchmark_contamination,
    check_split_leakage,
    validate_curriculum,
    validate_task,
)
from arche.goals import extract_goals, format_goals_text
from arche.library import load
from arche.oracles.sympy_oracle import Certificate
from arche.repl import ArcheRpcServer, RpcConfig, dispatch_rpc_request
from arche.repl_client import ArcheRpcClient, ArcheRpcError, rpc_call
from arche.scoring import (
    ErrorSignal,
    SpanPenalty,
    byte_spans_to_char_spans,
    project_spans_to_tokens,
    score_verification,
)
from arche.sim import CompiledSystem, StepResult, SystemSimulator, compile_system
from arche.trainer import ReplayBuffer, Transition

if TYPE_CHECKING:
    from arche.sim import DifferentiableStep, DifferentiableSystem
    from arche.trainer import ErrorGatedTrainer, UpdateRecord

__version__: str = version()

__all__ = [
    "ARCHETYPES",
    "ArcheRpcClient",
    "ArcheRpcError",
    "ArcheRpcServer",
    "Certificate",
    "Certification",
    "CodeObservation",
    "CodeRepairEnv",
    "CodeStepResult",
    "CompiledSystem",
    "ContaminationReport",
    "CurriculumGenerator",
    "CurriculumValidationReport",
    "DifferentiableStep",
    "DifferentiableSystem",
    "ErrorGatedTrainer",
    "ErrorSignal",
    "MultiDomainCurriculum",
    "NextStateEnv",
    "ReplayBuffer",
    "RpcConfig",
    "Scenario",
    "SpanPenalty",
    "SpecTask",
    "SplitLeakageReport",
    "StateObservation",
    "StateStepResult",
    "StepResult",
    "SystemSimulator",
    "TaskFamily",
    "TaskFamilyRegistry",
    "TaskValidationResult",
    "Transition",
    "UpdateRecord",
    "__version__",
    "byte_spans_to_char_spans",
    "certify",
    "certify_against_spec",
    "certify_against_spec_batch",
    "certify_batch",
    "check_benchmark_contamination",
    "check_split_leakage",
    "compile_system",
    "dispatch_rpc_request",
    "extract_goals",
    "format_goals_text",
    "load",
    "project_spans_to_tokens",
    "rpc_call",
    "run",
    "score_verification",
    "validate_curriculum",
    "validate_task",
    "verify",
    "verify_against_spec",
    "verify_against_spec_batch",
    "verify_batch",
    "version",
]


def __getattr__(name: str) -> Any:
    # Defer PyTorch-dependent classes so `import arche` stays fast without loading torch.
    if name in ("DifferentiableStep", "DifferentiableSystem"):
        from arche import sim

        return getattr(sim, name)
    if name in ("ErrorGatedTrainer", "UpdateRecord"):
        from arche import trainer

        return getattr(trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
