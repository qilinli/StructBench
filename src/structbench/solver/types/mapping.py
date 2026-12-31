"""Connection table: each capability type maps to the ports it carries.

Workflow collaborations live in ``ports``. A named solver picks one
capability type. This module is the middle layer: the type, not the solver
name, decides which ports are present.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from types import MappingProxyType
from typing import get_type_hints

from ..ports import (
    CaseArchiver,
    CaseConverter,
    ConformanceChecker,
    DeckWriter,
    InputReader,
    JobRunner,
    ResultExporter,
    RunEvidenceReader,
    ScaffoldTemplate,
    SolverIdentity,
)
from .direct_read import DirectReadSolver
from .exporting import ExportingSolver
from .identity import _SolverIdentity
from .read_only import ReadOnlySolver

# Every capability type carries SolverIdentity through these fields.
IDENTITY_PORT = SolverIdentity
IDENTITY_FIELDS: frozenset[str] = frozenset(
    field.name for field in fields(_SolverIdentity)
)

# Port field on a capability type -> workflow port that field carries.
PORT_BY_FIELD: Mapping[str, type] = MappingProxyType(
    {
        "template": ScaffoldTemplate,
        "deck_writer": DeckWriter,
        "input_reader": InputReader,
        "runner": JobRunner,
        "exporter": ResultExporter,
        "converter": CaseConverter,
        "evidence_reader": RunEvidenceReader,
        "conformance": ConformanceChecker,
        "archiver": CaseArchiver,
    }
)

# Connection table: capability type -> ports that type carries.
# Keys are port field names; values are the workflow port protocols.
PORTS_BY_TYPE: Mapping[type, Mapping[str, type]] = MappingProxyType(
    {
        ReadOnlySolver: MappingProxyType(
            {
                "input_reader": InputReader,
                "evidence_reader": RunEvidenceReader,
                "converter": CaseConverter,
            }
        ),
        DirectReadSolver: MappingProxyType(
            {
                "template": ScaffoldTemplate,
                "deck_writer": DeckWriter,
                "input_reader": InputReader,
                "runner": JobRunner,
                "converter": CaseConverter,
                "evidence_reader": RunEvidenceReader,
                "conformance": ConformanceChecker,
                "archiver": CaseArchiver,
            }
        ),
        ExportingSolver: MappingProxyType(
            {
                "template": ScaffoldTemplate,
                "deck_writer": DeckWriter,
                "input_reader": InputReader,
                "runner": JobRunner,
                "converter": CaseConverter,
                "evidence_reader": RunEvidenceReader,
                "conformance": ConformanceChecker,
                "archiver": CaseArchiver,
                "exporter": ResultExporter,
            }
        ),
    }
)


def _check_connection_table() -> None:
    """Refuse a table that has drifted from the capability dataclasses."""
    for solver_type, carried in PORTS_BY_TYPE.items():
        declared = (
            frozenset(field.name for field in fields(solver_type)) - IDENTITY_FIELDS
        )
        mapped = frozenset(carried)
        if declared != mapped:
            raise RuntimeError(
                f"{solver_type.__name__} port fields {sorted(declared)} "
                f"do not match the connection table {sorted(mapped)}"
            )
        hints = get_type_hints(solver_type)
        for field_name, port in carried.items():
            if PORT_BY_FIELD.get(field_name) is not port:
                raise RuntimeError(
                    f"{solver_type.__name__}.{field_name} maps to {port!r}, "
                    f"not {PORT_BY_FIELD.get(field_name)!r}"
                )
            annotation = hints.get(field_name)
            if annotation is not port:
                raise RuntimeError(
                    f"{solver_type.__name__}.{field_name} is annotated "
                    f"{annotation!r}, not {port!r}"
                )
    mapped_fields = frozenset().union(
        *(frozenset(carried) for carried in PORTS_BY_TYPE.values())
    )
    if mapped_fields != frozenset(PORT_BY_FIELD):
        raise RuntimeError(
            "PORT_BY_FIELD must name exactly the fields the connection table uses"
        )


_check_connection_table()
