"""The FEM solvers StructBench ships, one subpackage each, and their registry.

Only the composition roots (``cli/datacheck.py`` and ``datagen/_wiring.py``)
import this package; everything else is handed a ``SolverRegistry`` or a
``Solver`` (ADR-0082).
"""

from __future__ import annotations

from functools import cache

from structbench.core import SolverRegistry

from .abaqus import abaqus_solver
from .calculix import calculix_solver
from .lsdyna import lsdyna_solver
from .opencourant import opencourant_solver

__all__ = ["default_registry"]


@cache
def default_registry() -> SolverRegistry:
    """The built-in solvers. A name none of them answers to resolves to ``None``."""
    return SolverRegistry(
        [abaqus_solver(), calculix_solver(), lsdyna_solver(), opencourant_solver()]
    )
