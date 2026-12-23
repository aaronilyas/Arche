"""Stateful discrete `.arc` code-repair RL environment backed by Arche static verification and oracles.
Inputs: `Scenario`s and candidate `.arc` source `str`s; outputs: `CodeObservation`, `CodeStepResult`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche._native import verify, verify_batch
from arche.certification import Certification, SearchPaths, certify, certify_batch
from arche.env.code_contract import (
    TaskContract,
    apply_contract_penalty,
    check_task_contract,
    extract_task_contract,
)
from arche.env.curriculum import CurriculumGenerator, Scenario
from arche.scoring import ErrorSignal, score_verification

__all__ = ["CodeObservation", "CodeStepResult", "CodeRepairEnv", "TaskContract"]


@dataclass(frozen=True)
class CodeObservation:
    """Current `.arc` program state along with its static/oracle verification report and `ErrorSignal`."""

    source: str
    step_index: int
    scenario_name: str | None
    report: dict[str, Any]
    error_signal: ErrorSignal
    diagnostics: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CodeStepResult:
    """Result of applying a candidate `.arc` source edit in `CodeRepairEnv`."""

    observation: CodeObservation
    reward: float
    error_signal: ErrorSignal
    done: bool
    info: dict[str, Any]


class CodeRepairEnv:
    """Discrete `.arc` code/model-editing environment with single-step and batched verification rollouts."""

    def __init__(
        self,
        *,
        max_steps: int = 8,
        threshold: float = 0.1,
        weights: Mapping[str, float] | None = None,
        oracle_timeout: float = 5.0,
        curriculum: CurriculumGenerator | None = None,
        search_paths: SearchPaths = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        self.max_steps = int(max_steps)
        self.threshold = float(threshold)
        self.weights = dict(weights) if weights is not None else None
        self.oracle_timeout = float(oracle_timeout)
        self.search_paths = tuple(search_paths) if search_paths is not None else None
        self._curriculum = curriculum
        self._step_index = 0
        self._scenario_name: str | None = None
        self._current_obs: CodeObservation | None = None
        self._contract: TaskContract | None = None

    @property
    def observation(self) -> CodeObservation | None:
        """Most recent `CodeObservation` in the active episode, or `None` before `reset()`."""
        return self._current_obs

    @property
    def contract(self) -> TaskContract | None:
        """Structural `TaskContract` recorded at `reset()`, or `None` before `reset()`."""
        return self._contract

    def reset(
        self,
        scenario: Scenario | str | None = None,
        *,
        certify_oracles: bool = False,
        search_paths: SearchPaths = None,
    ) -> CodeObservation:
        """Starts a new repair episode from a `Scenario`, raw `.arc` source, or sampled curriculum case."""
        if scenario is None:
            if self._curriculum is None:
                self._curriculum = CurriculumGenerator(seed=0)
            scenario = self._curriculum.sample_train(1)[0]

        if isinstance(scenario, Scenario):
            source = scenario.source
            self._scenario_name = scenario.name
            target_system = scenario.system
        else:
            source = str(scenario)
            self._scenario_name = None
            target_system = None

        self._step_index = 0
        self._contract = extract_task_contract(source, target_system=target_system)
        paths = self.search_paths if search_paths is None else search_paths
        obs, _, _ = self._evaluate(
            source, step_index=0, certify_oracles=certify_oracles, search_paths=paths, enforce_contract=False
        )
        self._current_obs = obs
        return obs

    def step(
        self,
        source_action: str,
        *,
        certify_oracles: bool = False,
        search_paths: SearchPaths = None,
    ) -> CodeStepResult:
        """Evaluates `source_action`, advances the episode counter, and returns reward + span diagnostics."""
        prev_reward = self._current_obs.error_signal.reward if self._current_obs is not None else None
        self._step_index += 1
        paths = self.search_paths if search_paths is None else search_paths
        obs, certified, violations = self._evaluate(
            source_action,
            step_index=self._step_index,
            certify_oracles=certify_oracles,
            search_paths=paths,
            enforce_contract=True,
        )
        self._current_obs = obs
        return self._pack_result(obs, certified=certified, prev_reward=prev_reward, violations=violations)

    def step_batch(
        self,
        sources: Sequence[str],
        *,
        certify_oracles: bool = False,
        max_workers: int | None = None,
        search_paths: SearchPaths = None,
    ) -> list[CodeStepResult]:
        """Evaluates a batch of candidate `.arc` sources in parallel without mutating the episode cursor."""
        source_list = [str(src) for src in sources]
        if not source_list:
            return []
        next_step = self._step_index + 1
        prev_reward = self._current_obs.error_signal.reward if self._current_obs is not None else None
        paths = self.search_paths if search_paths is None else search_paths

        if certify_oracles:
            certs = certify_batch(
                source_list, timeout=self.oracle_timeout, max_workers=max_workers, search_paths=paths
            )
            return [
                self._result_from_certification(src, cert, next_step, prev_reward)
                for src, cert in zip(source_list, certs)
            ]

        reports = verify_batch(source_list, search_paths=paths)
        results: list[CodeStepResult] = []
        for src, report in zip(source_list, reports):
            violations = check_task_contract(self._contract, src)
            signal = apply_contract_penalty(
                score_verification(report, threshold=self.threshold, weights=self.weights),
                violations,
                threshold=self.threshold,
            )
            obs = CodeObservation(
                source=src,
                step_index=next_step,
                scenario_name=self._scenario_name,
                report=report,
                error_signal=signal,
                diagnostics=tuple(report.get("diagnostics", ())),
            )
            results.append(self._pack_result(obs, certified=None, prev_reward=prev_reward, violations=violations))
        return results

    def _evaluate(
        self,
        source: str,
        *,
        step_index: int,
        certify_oracles: bool,
        search_paths: SearchPaths = None,
        enforce_contract: bool = True,
    ) -> tuple[CodeObservation, bool | None, tuple[str, ...]]:
        violations = check_task_contract(self._contract, source) if enforce_contract else ()
        if certify_oracles:
            cert = certify(source, timeout=self.oracle_timeout, search_paths=search_paths)
            raw_signal = score_verification(
                cert.report,
                cert.certificates,
                conservation_certificates=cert.conservation_certificates,
                consistency_certificates=cert.consistency_certificates,
                threshold=self.threshold,
                weights=self.weights,
            )
            signal = apply_contract_penalty(raw_signal, violations, threshold=self.threshold)
            obs = CodeObservation(
                source=source,
                step_index=step_index,
                scenario_name=self._scenario_name,
                report=cert.report,
                error_signal=signal,
                diagnostics=tuple(cert.report.get("diagnostics", ())),
            )
            return obs, cert.passed, violations

        report = verify(source, search_paths=search_paths)
        raw_signal = score_verification(report, threshold=self.threshold, weights=self.weights)
        signal = apply_contract_penalty(raw_signal, violations, threshold=self.threshold)
        obs = CodeObservation(
            source=source,
            step_index=step_index,
            scenario_name=self._scenario_name,
            report=report,
            error_signal=signal,
            diagnostics=tuple(report.get("diagnostics", ())),
        )
        return obs, None, violations

    def _result_from_certification(
        self,
        source: str,
        cert: Certification,
        step_index: int,
        prev_reward: float | None,
    ) -> CodeStepResult:
        violations = check_task_contract(self._contract, source)
        raw_signal = score_verification(
            cert.report,
            cert.certificates,
            conservation_certificates=cert.conservation_certificates,
            consistency_certificates=cert.consistency_certificates,
            threshold=self.threshold,
            weights=self.weights,
        )
        signal = apply_contract_penalty(raw_signal, violations, threshold=self.threshold)
        obs = CodeObservation(
            source=source,
            step_index=step_index,
            scenario_name=self._scenario_name,
            report=cert.report,
            error_signal=signal,
            diagnostics=tuple(cert.report.get("diagnostics", ())),
        )
        return self._pack_result(obs, certified=cert.passed, prev_reward=prev_reward, violations=violations)

    def _pack_result(
        self,
        obs: CodeObservation,
        *,
        certified: bool | None,
        prev_reward: float | None,
        violations: tuple[str, ...] = (),
    ) -> CodeStepResult:
        signal = obs.error_signal
        solved = (not violations) and signal.total_error == 0.0 and (certified is not False)
        done = solved or obs.step_index >= self.max_steps
        info: dict[str, Any] = {
            "status": obs.report.get("status"),
            "diagnostics": obs.diagnostics,
            "span_penalties": signal.span_penalties,
            "breakdown": dict(signal.breakdown),
            "total_error": signal.total_error,
            "should_update": signal.should_update,
            "update_scale": signal.update_scale,
            "certified": certified,
            "solved": solved,
            "consequences": tuple(violations),
            "step_index": obs.step_index,
            "reward_delta": None if prev_reward is None else signal.reward - prev_reward,
        }
        return CodeStepResult(
            observation=obs,
            reward=signal.reward,
            error_signal=signal,
            done=done,
            info=info,
        )
