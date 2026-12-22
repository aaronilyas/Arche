"""Online error-gated instant gradient descent trainer and replay buffer for Arche physics and `.arc` models.
Inputs: PyTorch models, optimizers, `NextStateEnv`s, token logits; outputs: `ReplayBuffer`, `UpdateRecord`, `ErrorGatedTrainer`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from arche.trainer.replay import ReplayBuffer, Transition

if TYPE_CHECKING:
    from arche.trainer.error_gated import ErrorGatedTrainer, UpdateRecord

__all__ = [
    "ErrorGatedTrainer",
    "ReplayBuffer",
    "Transition",
    "UpdateRecord",
]


def __getattr__(name: str) -> Any:
    # Keep PyTorch lazy so importing `arche` or `arche.trainer` stays fast until training is used.
    if name in ("ErrorGatedTrainer", "UpdateRecord"):
        from arche.trainer import error_gated

        return getattr(error_gated, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
