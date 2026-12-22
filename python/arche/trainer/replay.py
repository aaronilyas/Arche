"""Fixed-capacity ring replay buffer storing physical next-state transitions for online error-gated training.
Inputs: transition dicts (`state`, `controls`, `dt`, `target_next_state`, `error_magnitude`); outputs: sampled `Transition` lists."""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["Transition", "ReplayBuffer"]


@dataclass(frozen=True)
class Transition:
    """Single physical next-state transition recorded during online interaction."""

    state: dict[str, float]
    controls: dict[str, float]
    dt: float
    target_next_state: dict[str, float]
    error_magnitude: float
    env_id: str | None = None


class ReplayBuffer:
    """Lightweight bounded ring buffer preventing catastrophic forgetting during online error-gated updates."""

    def __init__(self, capacity: int = 1024, *, seed: int = 0) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = int(capacity)
        self._buffer: deque[Transition] = deque(maxlen=self.capacity)
        self._rng = random.Random(int(seed))

    def __len__(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        """Removes all stored transitions."""
        self._buffer.clear()

    def add(
        self,
        state: Mapping[str, float],
        controls: Mapping[str, float],
        dt: float,
        target_next_state: Mapping[str, float],
        error_magnitude: float,
        *,
        env_id: str | None = None,
    ) -> Transition:
        """Appends a new transition to the ring buffer, evicting the oldest entry when full."""
        item = Transition(
            state={k: float(v) for k, v in state.items()},
            controls={k: float(v) for k, v in controls.items()},
            dt=float(dt),
            target_next_state={k: float(v) for k, v in target_next_state.items()},
            error_magnitude=float(error_magnitude),
            env_id=env_id,
        )
        self._buffer.append(item)
        return item

    def sample(
        self,
        batch_size: int,
        *,
        prioritized: bool = False,
        env_id: str | None = None,
    ) -> list[Transition]:
        """Samples up to `batch_size` transitions, optionally filtered by `env_id` or weighted by error."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        pool = list(self._buffer) if env_id is None else [t for t in self._buffer if t.env_id == env_id]
        if not pool:
            return []
        k = min(batch_size, len(pool))
        if not prioritized:
            return self._rng.sample(pool, k)
        weights = [
            1e-3 + (t.error_magnitude if math.isfinite(t.error_magnitude) and t.error_magnitude > 0.0 else 0.0)
            for t in pool
        ]
        return self._rng.choices(pool, weights=weights, k=k)
