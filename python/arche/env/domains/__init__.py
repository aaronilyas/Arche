"""Domain-pack task family registry aggregating all STEM curriculum modules under `arche.env.domains`.
Inputs: none; outputs: `all_domain_families()` returning `tuple[TaskFamily, ...]`."""

from __future__ import annotations

from arche.env.domains import (
    bio_biophysics,
    bio_epidemiology,
    bio_kinetics,
    bio_metabolism,
    bio_population,
    chem_kinetics,
    chem_networks,
    chem_stoich,
    chem_thermo,
    cs_algorithms,
    cs_combinatorics,
    cs_numerical_info,
    eng_circuits,
    eng_heat_control,
    eng_statics,
    math_algebra,
    math_calculus,
    math_discrete,
    math_linear,
    math_stats,
    physics_em,
    physics_mechanics,
    physics_thermo,
    physics_waves,
)
from arche.env.task_types import TaskFamily

__all__ = ["all_domain_families"]

_MODULES = (
    math_discrete,
    math_algebra,
    math_calculus,
    math_linear,
    math_stats,
    physics_mechanics,
    physics_waves,
    physics_em,
    physics_thermo,
    chem_stoich,
    chem_networks,
    chem_kinetics,
    chem_thermo,
    bio_kinetics,
    bio_biophysics,
    bio_metabolism,
    bio_population,
    bio_epidemiology,
    eng_circuits,
    eng_statics,
    eng_heat_control,
    cs_algorithms,
    cs_combinatorics,
    cs_numerical_info,
)


def all_domain_families() -> tuple[TaskFamily, ...]:
    """Returns all registered STEM `TaskFamily` instances across all domain packs."""
    return tuple(fam for mod in _MODULES for fam in mod.FAMILIES)
