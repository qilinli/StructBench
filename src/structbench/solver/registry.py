"""Bound LS-DYNA and Abaqus solvers, looked up by normalised name."""

from __future__ import annotations

from functools import cache

from .abaqus import abaqus_solver
from .lsdyna import lsdyna_solver
from .types import BoundSolver


def normalise_solver_name(name: str | None) -> str:
    """``"LS-DYNA"``, ``"ls dyna"``, ``"LSDYNA"`` -> ``"lsdyna"``."""
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


@cache
def bound_solvers() -> tuple[BoundSolver, ...]:
    """The solvers this package binds. CalculiX is not among them."""
    return (lsdyna_solver(), abaqus_solver())


def solver_for(name: str | None) -> BoundSolver | None:
    """The bound solver ``name`` identifies, or ``None`` when none does.

    Matching folds case and drops punctuation, so ``"LS-DYNA"`` finds LS-DYNA.
    An unknown or empty name is not guessed.
    """
    key = normalise_solver_name(name)
    if not key:
        return None
    for solver in bound_solvers():
        names = {
            solver.name,
            normalise_solver_name(solver.display_name),
            *(normalise_solver_name(alias) for alias in solver.aliases),
        }
        if key in names:
            return solver
    return None
