"""Bound solvers (LS-DYNA, Abaqus, OpenCourant), looked up by name."""

from __future__ import annotations

from functools import cache

from .abaqus import abaqus_solver
from .lsdyna import lsdyna_solver
from .opencourant import opencourant_solver
from .types import BoundSolver


@cache
def bound_solvers() -> tuple[BoundSolver, ...]:
    """The solvers this package binds."""
    return (lsdyna_solver(), abaqus_solver(), opencourant_solver())


def _fold_solver_name(name: str) -> str:
    """``"LS-DYNA"``, ``"ls dyna"``, ``"LSDYNA"`` -> ``"lsdyna"``."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def solver_for(name: str | None) -> BoundSolver | None:
    """The bound solver ``name`` identifies, or ``None`` when none does.

    Matching folds punctuation and case, and accepts ``name``,
    ``display_name``, and declared aliases. An unknown or empty name is not
    guessed.
    """
    if not name:
        return None
    folded = _fold_solver_name(name)
    if not folded:
        return None
    for solver in bound_solvers():
        identifiers = (solver.name, solver.display_name, *solver.aliases)
        if folded in {_fold_solver_name(ident) for ident in identifiers}:
            return solver
    return None
