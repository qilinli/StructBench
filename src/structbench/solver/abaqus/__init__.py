"""Abaqus: readers, converter, and the exporting data-generation ports."""

from __future__ import annotations

from structbench.solver.types import ExportingSolver

from .converter import AbaqusCaseConverter
from .evidence import AbaqusRunEvidenceReader
from .input import AbaqusInputReader
from .pipeline import (
    AbaqusCaseArchiver,
    AbaqusConformanceChecker,
    AbaqusDeckWriter,
    AbaqusJobRunner,
    AbaqusResultExporter,
    AbaqusScaffoldTemplate,
)

__all__ = ["abaqus_solver"]


def abaqus_solver() -> ExportingSolver:
    """Abaqus, bound as an exporting solver (ADR-0068, ADR-0079)."""
    return ExportingSolver(
        name="abaqus",
        display_name="Abaqus",
        status="admitted",
        deck_extension=".inp",
        template=AbaqusScaffoldTemplate(),
        deck_writer=AbaqusDeckWriter(),
        input_reader=AbaqusInputReader(),
        runner=AbaqusJobRunner(),
        converter=AbaqusCaseConverter(),
        evidence_reader=AbaqusRunEvidenceReader(),
        conformance=AbaqusConformanceChecker(),
        archiver=AbaqusCaseArchiver(),
        exporter=AbaqusResultExporter(),
    )
