"""Bound solver union and facts taken from a capability-typed solver."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import SolverStatus

from .direct_read import DirectReadSolver
from .exporting import ExportingSolver
from .read_only import ReadOnlySolver


@dataclass(frozen=True)
class DocumentFacts:
    """Solver name, status, version, and whether an export existed."""

    name: str
    status: SolverStatus
    version: str
    exported: bool


type BoundSolver = ReadOnlySolver | DirectReadSolver | ExportingSolver


def require_exporter(solver: BoundSolver) -> ExportingSolver:
    """Return ``solver`` when its type carries an exporter."""
    if isinstance(solver, ExportingSolver):
        return solver
    raise TypeError(f"solver {solver.name!r} has no exporter")


def document_facts(solver: BoundSolver, *, version: str) -> DocumentFacts:
    """Facts the data card needs from the solver."""
    return DocumentFacts(
        name=solver.name,
        status=solver.status,
        version=version,
        exported=isinstance(solver, ExportingSolver),
    )
