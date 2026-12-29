"""Stateful discrete `.arc` code-repair RL environment backed by Arche static verification, locked specs, and oracles.
Inputs: `Scenario`s, optional locked `spec_source`, and candidate `.arc` source `str`s; outputs: `CodeObservation`, `CodeStepResult`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from arche._native import verify, verify_against_spec, verify_against_spec_batch, verify_batch
from arche.certification import (
    Certification, SearchPaths, certify, certify_against_spec, certify_against_spec_batch, certify_batch,
)
from arche.env.code_contract import (
    TaskContract, apply_contract_penalty, check_task_contract_diagnostics, extract_task_contract,
    format_contract_violations,
)
from arche.env.curriculum import CurriculumGenerator, Scenario
from arche.goals import extract_goals
from arche.scoring import ErrorSignal, score_verification

__all__ = ["CodeObservation", "CodeStepResult", "CodeRepairEnv", "TaskContract"]


@dataclass(frozen=True)
class CodeObservation:
    """Current `.arc` program state along with its static/oracle verification report, goals, and `ErrorSignal`."""

    source: str
    step_index: int
    scenario_name: str | None
    report: dict[str, Any]
    error_signal: ErrorSignal
    diagnostics: tuple[dict[str, Any], ...]
    goals: dict[str, Any] | None = None
    counterexamples: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class CodeStepResult:
    """Result of applying a candidate `.arc` source edit in `CodeRepairEnv`."""

    observation: CodeObservation
    reward: float
    error_signal: ErrorSignal
    done: bool
    info: dict[str, Any]


def _merge_contract_diagnostics(
    report: dict[str, Any], contract_diags: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    if not contract_diags:
        return report
    merged = dict(report)
    merged["status"] = "Rejected"
    merged["diagnostics"] = [*report.get("diagnostics", ()), *contract_diags]
    return merged


class CodeRepairEnv:
    """Discrete `.arc` code/model-editing environment with single-step, batched, and locked-spec rollouts."""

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
        self._spec_source: str | None = None

    @property
    def observation(self) -> CodeObservation | None:
        """Most recent `CodeObservation` in the active episode, or `None` before `reset()`."""
        return self._current_obs

    @property
    def contract(self) -> TaskContract | None:
        """Structural or locked-spec `TaskContract` recorded at `reset()`, or `None` before `reset()`."""
        return self._contract

    @property
    def spec_source(self) -> str | None:
        """Locked `.arc` specification recorded at `reset()`, or `None` for single-file repair."""
        return self._spec_source

    def reset(
        self,
        scenario: Scenario | str | None = None,
        *,
        certify_oracles: bool = False,
        search_paths: SearchPaths = None,
        spec_source: str | None = None,
        strict_names: bool = False,
    ) -> CodeObservation:
        """Starts a new repair episode from a `Scenario`, raw `.arc` source, curriculum case, or locked `spec_source`."""
        if scenario is None and spec_source is None:
            if self._curriculum is None:
                self._curriculum = CurriculumGenerator(seed=0)
            scenario = self._curriculum.sample_train(1)[0]

        if isinstance(scenario, Scenario):
            source, self._scenario_name, target_system = scenario.source, scenario.name, scenario.system
        else:
            source = "" if scenario is None else str(scenario)
            self._scenario_name, target_system = None, None

        self._step_index = 0
        self._spec_source = spec_source
        self._contract = extract_task_contract(
            source, target_system=target_system, spec_source=spec_source, strict_names=strict_names
        )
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
            source_action, step_index=self._step_index, certify_oracles=certify_oracles, search_paths=paths, enforce_contract=True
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
            certs = (
                certify_against_spec_batch(
                    self._spec_source, source_list, timeout=self.oracle_timeout, max_workers=max_workers, search_paths=paths
                )
                if self._spec_source is not None
                else certify_batch(source_list, timeout=self.oracle_timeout, max_workers=max_workers, search_paths=paths)
            )
            pairs = [(src, cert.report, cert) for src, cert in zip(source_list, certs)]
        else:
            reports = (
                verify_against_spec_batch(self._spec_source, source_list, search_paths=paths)
                if self._spec_source is not None
                else verify_batch(source_list, search_paths=paths)
            )
            pairs = [(src, report, None) for src, report in zip(source_list, reports)]

        results: list[CodeStepResult] = []
        for src, report, cert in pairs:
            obs, certified, violations = self._build_observation(
                src, report, next_step, cert=cert, enforce_contract=True
            )
            results.append(self._pack_result(obs, certified=certified, prev_reward=prev_reward, violations=violations))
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
        if certify_oracles:
            cert = (
                certify_against_spec(self._spec_source, source, timeout=self.oracle_timeout, search_paths=search_paths)
                if self._spec_source is not None
                else certify(source, timeout=self.oracle_timeout, search_paths=search_paths)
            )
            return self._build_observation(source, cert.report, step_index, cert=cert, enforce_contract=enforce_contract)
        report = (
            verify_against_spec(self._spec_source, source, search_paths=search_paths)
            if self._spec_source is not None
            else verify(source, search_paths=search_paths)
        )
        return self._build_observation(source, report, step_index, cert=None, enforce_contract=enforce_contract)

    def _build_observation(
        self,
        source: str,
        report: dict[str, Any],
        step_index: int,
        *,
        cert: Certification | None,
        enforce_contract: bool,
    ) -> tuple[CodeObservation, bool | None, tuple[str, ...]]:
        if self._spec_source is not None:
            merged_report = report
            violations = format_contract_violations(report.get("diagnostics", ()))
        elif enforce_contract:
            contract_diags = check_task_contract_diagnostics(self._contract, source)
            merged_report = _merge_contract_diagnostics(report, contract_diags)
            violations = format_contract_violations(contract_diags)
        else:
            merged_report, violations = report, ()

        if cert is not None:
            raw_signal = score_verification(
                merged_report, cert.certificates,
                conservation_certificates=cert.conservation_certificates,
                consistency_certificates=cert.consistency_certificates,
                threshold=self.threshold, weights=self.weights,
            )
            certified: bool | None = cert.passed and not violations
        else:
            raw_signal = score_verification(merged_report, threshold=self.threshold, weights=self.weights)
            certified = None

        signal = apply_contract_penalty(raw_signal, violations, threshold=self.threshold)
        goals = extract_goals(merged_report, cert, threshold=self.threshold, weights=self.weights)
        obs = CodeObservation(
            source=source,
            step_index=step_index,
            scenario_name=self._scenario_name,
            report=merged_report,
            error_signal=signal,
            diagnostics=tuple(merged_report.get("diagnostics", ())),
            goals=goals,
            counterexamples=tuple(goals["counterexamples"]),
        )
        return obs, certified, violations

    def _pack_result(
        self,
        obs: CodeObservation,
        *,
        certified: bool | None,
        prev_reward: float | None,
        violations: tuple[str, ...] = (),
    ) -> CodeStepResult:
        signal, goals = obs.error_signal, obs.goals
        goals_solved = goals is None or (
            not goals["derive_goals"] and not goals["obligations"] and goals["status"] == "solved"
        )
        solved = (not violations) and signal.total_error == 0.0 and (certified is not False) and goals_solved
        done = solved or obs.step_index >= self.max_steps
        info: dict[str, Any] = {
            "status": obs.report.get("status"),
            "diagnostics": obs.diagnostics,
            "goals": goals,
            "counterexamples": obs.counterexamples,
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
        return CodeStepResult(observation=obs, reward=signal.reward, error_signal=signal, done=done, info=info)
