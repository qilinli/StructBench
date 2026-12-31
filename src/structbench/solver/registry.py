"""Bound LS-DYNA and Abaqus solvers, looked up by name."""

from __future__ import annotations

from functools import cache

from .abaqus import abaqus_solver
from .lsdyna import lsdyna_solver
from .types import BoundSolver


@cache
def bound_solvers() -> tuple[BoundSolver, ...]:
    """The solvers this package binds."""
    return (lsdyna_solver(), abaqus_solver())


def solver_for(name: str | None) -> BoundSolver | None:
    """The bound solver ``name`` identifies, or ``None`` when none does.

    An unknown or empty name is not guessed.
    """
    if not name:
        return None
    for solver in bound_solvers():
        if name in {solver.name, solver.display_name}:
            return solver
    return None
