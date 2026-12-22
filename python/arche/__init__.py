"""Public Python API of Arche: static verification of `.arc` sources and certification by oracles.
Inputs: source `str`, file paths; outputs: version `str`, report `dict`s, `Certification`, `Certificate`."""

from arche._native import verify, verify_batch, version
from arche.certification import Certification, certify
from arche.library import load
from arche.oracles.sympy_oracle import Certificate

__version__: str = version()

__all__ = [
    "Certificate",
    "Certification",
    "__version__",
    "certify",
    "load",
    "verify",
    "verify_batch",
    "version",
]
