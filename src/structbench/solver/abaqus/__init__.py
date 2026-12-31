"""Abaqus: an exporting solver. Native results need an export step."""

from __future__ import annotations

from structbench.solver.types import ExportingSolver

from .archiver import AbaqusCaseArchiver
from .conformance import AbaqusConformanceChecker
from .converter import AbaqusCaseConverter
from .deck_writer import AbaqusDeckWriter
from .evidence_reader import AbaqusRunEvidenceReader
from .exporter import AbaqusResultExporter
from .input import AbaqusInputReader
from .runner import AbaqusJobRunner
from .template import AbaqusScaffoldTemplate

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
