"""Capability-typed solver objects and the type-to-port connection table.

A solver type carries only the ports it provides. ``PORTS_BY_TYPE`` is the
middle layer between those types and the workflow ports.
"""

from __future__ import annotations

from .direct_read import DirectReadSolver
from .exporting import ExportingSolver
from .facts import (
    BoundSolver,
    DocumentFacts,
    document_facts,
    require_exporter,
)
from .mapping import (
    IDENTITY_FIELDS,
    IDENTITY_PORT,
    PORT_BY_FIELD,
    PORTS_BY_TYPE,
)
from .read_only import ReadOnlySolver

__all__ = [
    "BoundSolver",
    "DirectReadSolver",
    "DocumentFacts",
    "ExportingSolver",
    "IDENTITY_FIELDS",
    "IDENTITY_PORT",
    "PORT_BY_FIELD",
    "PORTS_BY_TYPE",
    "ReadOnlySolver",
    "document_facts",
    "require_exporter",
]
