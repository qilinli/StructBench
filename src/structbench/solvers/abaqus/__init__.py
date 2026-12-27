"""Abaqus: every capability of the data-generation pipeline and the verifier."""

from __future__ import annotations

from structbench.core import ExampleScaffoldTemplate, Solver

from .archiver import AbaqusCaseArchiver
from .conformance import AbaqusConformanceChecker
from .converter import AbaqusCaseConverter
from .evidence import AbaqusRunEvidenceReader
from .exporter import AbaqusResultExporter
from .input import AbaqusInputReader
from .runner import AbaqusJobRunner

__all__ = ["abaqus_solver"]


def abaqus_solver() -> Solver:
    """Abaqus, admitted to data generation (ADR-0068, ADR-0079)."""
    return Solver(
        name="abaqus",
        display_name="Abaqus",
        status="admitted",
        deck_extension=".inp",
        input_reader=AbaqusInputReader(),
        evidence_reader=AbaqusRunEvidenceReader(),
        converter=AbaqusCaseConverter(),
        runner=AbaqusJobRunner(),
        exporter=AbaqusResultExporter(),
        conformance=AbaqusConformanceChecker(),
        archiver=AbaqusCaseArchiver(),
        template=ExampleScaffoldTemplate("abaqus_conformance"),
    )
