"""Oracles that decide what the static checker leaves open: SymPy regimes, diagram conservation, and SciPy equations.
Inputs: verification report obligation/conservation/equation `dict`s; outputs: `Certificate`s."""

from arche.oracles.conservation_oracle import discharge_conservation
from arche.oracles.scipy_oracle import check_numerical_consistency
from arche.oracles.sympy_oracle import Certificate, discharge, discharge_batch
from arche.oracles.worker_pool import WorkerPool

__all__ = [
    "Certificate",
    "WorkerPool",
    "check_numerical_consistency",
    "discharge",
    "discharge_batch",
    "discharge_conservation",
]
