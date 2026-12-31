"""Workflow-derived solver ports and capability-typed solver objects.

A solver type carries only the ports it provides. Direct-read solvers have no
exporter field. Export consumers take ``ExportingSolver``.
"""

from __future__ import annotations

from .ports import (
    CaseArchiver,
    CaseConverter,
    ConformanceChecker,
    DeckWriter,
    InputReader,
    JobRunner,
    ResultExporter,
    RunEvidenceReader,
    RunOutcome,
    ScaffoldTemplate,
    SolverIdentity,
)
from .registry import bound_solvers, normalise_solver_name, solver_for
from .types import (
    BoundSolver,
    DirectReadSolver,
    DocumentFacts,
    ExportingSolver,
    ReadOnlySolver,
    document_facts,
    require_exporter,
)

__all__ = [
    "BoundSolver",
    "CaseArchiver",
    "CaseConverter",
    "ConformanceChecker",
    "DeckWriter",
    "DirectReadSolver",
    "DocumentFacts",
    "ExportingSolver",
    "InputReader",
    "JobRunner",
    "ReadOnlySolver",
    "ResultExporter",
    "RunEvidenceReader",
    "RunOutcome",
    "ScaffoldTemplate",
    "SolverIdentity",
    "bound_solvers",
    "document_facts",
    "normalise_solver_name",
    "require_exporter",
    "solver_for",
]
