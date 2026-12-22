"""Public Python API of Arche: static verification of `.arc` sources, oracle certification, and RL scoring.
Inputs: source `str`, file paths, reports; outputs: version `str`, report `dict`s, `Certification`, `Certificate`, `ErrorSignal`."""

from arche._native import verify, verify_batch, version
from arche.certification import Certification, certify, certify_batch
from arche.library import load
from arche.oracles.sympy_oracle import Certificate
from arche.scoring import (
    ErrorSignal,
    SpanPenalty,
    project_spans_to_tokens,
    score_verification,
)

__version__: str = version()

__all__ = [
    "Certificate",
    "Certification",
    "ErrorSignal",
    "SpanPenalty",
    "__version__",
    "certify",
    "certify_batch",
    "load",
    "project_spans_to_tokens",
    "score_verification",
    "verify",
    "verify_batch",
    "version",
]
