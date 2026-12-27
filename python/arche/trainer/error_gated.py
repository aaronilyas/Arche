"""Error-gated instant gradient descent trainer for next-state physics models and `.arc` code-token policies.
Inputs: PyTorch `nn.Module`, optimizer, `NextStateEnv` or token logits & `.arc` source; outputs: `UpdateRecord`s."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch import Tensor, nn

from arche._native import verify
from arche.env.state_env import NextStateEnv
from arche.oracles.sympy_oracle import Certificate
from arche.scoring import ErrorSignal, project_spans_to_tokens, score_verification
from arche.trainer.replay import ReplayBuffer, Transition

__all__ = ["UpdateRecord", "ErrorGatedTrainer"]

StateEncoder = Callable[[Mapping[str, float], Mapping[str, float], float], Any]
PredictionDecoder = Callable[[Any, Mapping[str, float], tuple[str, ...]], Mapping[str, Any]]


@dataclass(frozen=True)
class UpdateRecord:
    """Telemetry returned by every `ErrorGatedTrainer` step indicating whether an instant update fired."""

    step: int
    error_magnitude: float
    triggered: bool
    loss_value: float
    grad_norm: float
    update_scale: float
    consequences: tuple[str, ...]


class ErrorGatedTrainer:
    """Applies scaled, clipped gradient updates immediately whenever Arche reports error >= `threshold`."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        threshold: float = 0.05,
        max_grad_norm: float = 1.0,
        replay_ratio: float = 0.25,
        scale_by_error: bool = True,
        replay_buffer: ReplayBuffer | None = None,
        replay_batch_size: int = 4,
        prioritized_replay: bool = False,
        state_encoder: StateEncoder | None = None,
        prediction_decoder: PredictionDecoder | None = None,
    ) -> None:
        _require_torch()
        if not (math.isfinite(threshold) and threshold >= 0.0):
            raise ValueError(f"threshold must be finite and non-negative, got {threshold}")
        if not (math.isfinite(max_grad_norm) and max_grad_norm > 0.0):
            raise ValueError(f"max_grad_norm must be finite and positive, got {max_grad_norm}")
        if not (0.0 <= replay_ratio <= 1.0):
            raise ValueError(f"replay_ratio must lie in [0, 1], got {replay_ratio}")
        if replay_batch_size < 1:
            raise ValueError(f"replay_batch_size must be >= 1, got {replay_batch_size}")

        self.model = model
        self.optimizer = optimizer
        self.threshold = float(threshold)
        self.max_grad_norm = float(max_grad_norm)
        self.replay_ratio = float(replay_ratio)
        self.scale_by_error = bool(scale_by_error)
        self.replay_buffer = replay_buffer if replay_buffer is not None else ReplayBuffer()
        self.replay_batch_size = int(replay_batch_size)
        self.prioritized_replay = bool(prioritized_replay)
        self.state_encoder = state_encoder
        self.prediction_decoder = prediction_decoder
        self._step = 0
        self._accepts_triplet = _forward_accepts_triplet(model) if state_encoder is None else False

    def step_next_state(
        self,
        env: NextStateEnv,
        state: Mapping[str, Any] | None = None,
        controls: Mapping[str, Any] | None = None,
        dt: float | None = None,
    ) -> UpdateRecord:
        """Predicts next physical state, checks Arche consequences, and updates immediately if error >= threshold."""
        stateless = state is not None
        state_map = {k: float(v) for k, v in (state if stateless else env.state).items()}
        base_controls = env.base_controls if stateless else env.controls
        controls_map = {**base_controls, **({k: float(v) for k, v in controls.items()} if controls else {})}
        step_dt = (env.base_dt if stateless else env.dt) if dt is None else float(dt)

        pred_tensors = self._predict(env, state_map, controls_map, step_dt)
        pred_floats = {k: float(v.detach().item()) for k, v in pred_tensors.items()}
        result = env.step(
            pred_floats, controls=controls_map, dt=step_dt, state=state_map if stateless else None
        )

        replay_samples = (
            self.replay_buffer.sample(
                self.replay_batch_size, prioritized=self.prioritized_replay, env_id=env.env_id
            )
            if self.replay_ratio > 0.0 and len(self.replay_buffer) > 0
            else []
        )
        if all(math.isfinite(v) for v in result.ground_truth.next_state.values()):
            self.replay_buffer.add(
                state_map, controls_map, step_dt, result.ground_truth.next_state,
                result.error_magnitude, env_id=env.env_id,
            )

        self._step += 1
        error_mag = result.error_magnitude
        if error_mag < self.threshold:
            return UpdateRecord(self._step, error_mag, False, 0.0, 0.0, 0.0, result.consequences)

        current_loss = env.differentiable_loss(state_map, pred_tensors, controls=controls_map, dt=step_dt)
        total_loss = self._mix_replay(env, current_loss, replay_samples)
        update_scale = _smooth_update_scale(error_mag) if self.scale_by_error else 1.0
        scaled_loss = total_loss * update_scale
        grad_norm = self._apply_gradient_step(scaled_loss)
        return UpdateRecord(
            self._step, error_mag, True, float(scaled_loss.detach().item()), grad_norm, update_scale, result.consequences
        )

    @staticmethod
    def compute_rl_advantage(signal: ErrorSignal, *, baseline: float | None = None) -> float:
        """Signed policy-gradient advantage: `reward - baseline` when given, else `-total_error` on updates."""
        if baseline is not None:
            if not math.isfinite(baseline):
                raise ValueError(f"baseline must be finite, got {baseline}")
            return float(signal.reward - baseline)
        return -float(signal.total_error) if signal.should_update else float(max(0.0, signal.reward))

    def step_code_tokens(
        self,
        logits: Tensor,
        target_ids: Tensor,
        source: str,
        token_offsets: Sequence[tuple[int, int]],
        *,
        report: Mapping[str, Any] | None = None,
        certificates: Sequence[Certificate] = (),
        conservation_certificates: Sequence[Certificate] = (),
        consistency_certificates: Sequence[Certificate] = (),
        baseline_loss_weight: float = 0.1,
    ) -> UpdateRecord:
        """Applies span-weighted supervised cross-entropy GD on aligned `(logits, target_ids, token_offsets)`.

        `logits`, `target_ids`, and `token_offsets` must align to the candidate sequence; for on-policy RL
        without ground-truth `target_ids`, pair `compute_rl_advantage(signal)` with token log-probabilities."""
        if not (0.0 <= baseline_loss_weight <= 1.0):
            raise ValueError(f"baseline_loss_weight must lie in [0, 1], got {baseline_loss_weight}")

        verified = verify(source) if report is None else report
        signal = score_verification(
            verified,
            certificates,
            conservation_certificates=conservation_certificates,
            consistency_certificates=consistency_certificates,
            threshold=self.threshold,
        )
        consequences = _code_consequences(verified, certificates, conservation_certificates, consistency_certificates)
        self._step += 1
        if not signal.should_update:
            return UpdateRecord(self._step, signal.total_error, False, 0.0, 0.0, 0.0, consequences)

        flat_logits, flat_targets = _flatten_token_tensors(logits, target_ids, len(token_offsets))
        per_token_ce = _require_torch().nn.functional.cross_entropy(flat_logits, flat_targets, reduction="none")
        span_weights = project_spans_to_tokens(signal.span_penalties, token_offsets, source=source)
        token_weights = _build_token_weights(span_weights, baseline_loss_weight, flat_logits.dtype, flat_logits.device)

        update_scale = signal.update_scale if self.scale_by_error else 1.0
        scaled_loss = (per_token_ce * token_weights).mean() * update_scale
        grad_norm = self._apply_gradient_step(scaled_loss)
        return UpdateRecord(
            self._step, signal.total_error, True, float(scaled_loss.detach().item()), grad_norm, update_scale, consequences
        )

    def _predict(
        self, env: NextStateEnv, state: Mapping[str, float], controls: Mapping[str, float], dt: float
    ) -> dict[str, Tensor]:
        state_keys = env.system.states or tuple(state.keys())
        if self.state_encoder is not None:
            raw = self.model(self.state_encoder(state, controls, dt))
        elif self._accepts_triplet:
            raw = self.model(state, controls, dt)
        else:
            raw = self.model(_default_encode(state, controls, dt, state_keys, self.model))

        if isinstance(raw, Mapping):
            return dict(raw)
        if self.prediction_decoder is not None:
            return dict(self.prediction_decoder(raw, state, state_keys))
        flat = raw.reshape(-1)
        if flat.numel() < len(state_keys):
            raise ValueError(f"model produced {flat.numel()} outputs for {len(state_keys)} state(s) {state_keys}")
        return {name: flat[idx] for idx, name in enumerate(state_keys)}

    def _mix_replay(self, env: NextStateEnv, current_loss: Tensor, samples: Sequence[Transition]) -> Tensor:
        if not samples or self.replay_ratio <= 0.0:
            return current_loss
        replay_losses = [
            env.differentiable_loss(item.state, self._predict(env, item.state, item.controls, item.dt), controls=item.controls, dt=item.dt)
            for item in samples
        ]
        return (1.0 - self.replay_ratio) * current_loss + self.replay_ratio * _require_torch().stack(replay_losses).mean()

    def _apply_gradient_step(self, loss: Tensor) -> float:
        torch = _require_torch()
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()
        return float(grad_norm.item()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)


def _require_torch() -> Any:
    import torch
    return torch


def _smooth_update_scale(error_magnitude: float) -> float:
    if not math.isfinite(error_magnitude) or error_magnitude < 0.0:
        return 2.0
    return 0.25 + 1.75 * (error_magnitude / (1.0 + error_magnitude))


def _forward_accepts_triplet(model: nn.Module) -> bool:
    if isinstance(model, _require_torch().nn.Sequential):
        return False
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return sum(1 for p in sig.parameters.values() if p.kind in kinds) >= 3


def _default_encode(
    state: Mapping[str, float], controls: Mapping[str, float], dt: float, state_keys: tuple[str, ...], model: nn.Module
) -> Tensor:
    torch = _require_torch()
    first = next(model.parameters(), None)
    dtype = first.dtype if first is not None else torch.float32
    device = first.device if first is not None else torch.device("cpu")
    values = [float(state[k]) for k in state_keys] + [float(controls[k]) for k in sorted(controls)] + [float(dt)]
    return torch.tensor(values, dtype=dtype, device=device)


def _flatten_token_tensors(logits: Tensor, target_ids: Tensor, expected_len: int) -> tuple[Tensor, Tensor]:
    if logits.ndim == 3:
        if logits.shape[0] != 1:
            raise ValueError(f"step_code_tokens expects batch size 1 for 3D logits, got shape {tuple(logits.shape)}")
        flat_logits, flat_targets = logits.squeeze(0), target_ids.reshape(-1)
    elif logits.ndim == 2:
        flat_logits, flat_targets = logits, target_ids.reshape(-1)
    else:
        raise ValueError(f"logits must be 2D (seq, vocab) or 3D (1, seq, vocab), got shape {tuple(logits.shape)}")
    if flat_logits.shape[0] != expected_len or flat_targets.shape[0] != expected_len:
        raise ValueError(
            f"token length mismatch: logits={flat_logits.shape[0]}, targets={flat_targets.shape[0]}, offsets={expected_len}"
        )
    return flat_logits, flat_targets.long()


def _build_token_weights(
    span_weights: Sequence[float], baseline: float, dtype: torch.dtype, device: torch.device
) -> Tensor:
    torch = _require_torch()
    n = len(span_weights)
    span_t = torch.as_tensor(span_weights, dtype=dtype, device=device)
    total = float(span_t.sum().item())
    if total <= 0.0:
        return torch.ones(n, dtype=dtype, device=device)
    return baseline + (1.0 - baseline) * (span_t / total) * n


def _code_consequences(
    report: Mapping[str, Any],
    certificates: Sequence[Certificate],
    conservation_certificates: Sequence[Certificate],
    consistency_certificates: Sequence[Certificate],
) -> tuple[str, ...]:
    items = [
        f"{d.get('error', {}).get('code', 'ERR')}: {d.get('error', {}).get('message', '')}"
        for d in report.get("diagnostics", ())
    ]
    for cert in (*certificates, *conservation_certificates, *consistency_certificates):
        if not cert.passed:
            items.append(f"oracle_failed: {cert.message}")
    return tuple(items)
