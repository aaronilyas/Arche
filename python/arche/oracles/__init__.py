"""Oracles that decide what the static checker leaves open.
Inputs: obligation `dict`s of a verification report; outputs: `Certificate`s."""

from arche.oracles.sympy_oracle import Certificate, discharge

__all__ = ["Certificate", "discharge"]
