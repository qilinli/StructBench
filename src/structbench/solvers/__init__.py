"""The FEM solvers StructBench ships, one subpackage each, and their registry.

Only the composition roots (``cli/datacheck.py`` and ``datagen/_wiring.py``)
import this package; everything else is handed a ``SolverRegistry`` or a
``Solver`` (ADR-0082).
"""

from __future__ import annotations

from functools import cache

from structbench.core import SolverRegistry

__all__ = ["default_registry"]


@cache
def default_registry() -> SolverRegistry:
    """The built-in solvers. None is wrapped yet, so every lookup fails closed."""
    return SolverRegistry()
