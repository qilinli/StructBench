"""Abaqus: every capability of the data-generation pipeline and the verifier.

``odb_export`` runs under Abaqus's own Python 3.10 and must not be imported by
anything here; the exporter hands its file path to ``abaqus python``.
"""

from __future__ import annotations

from structbench.core import ExampleScaffoldTemplate, Solver

from ._adapter import (
    ABAQUS_NPZ_FORMAT,
    abaqus_export_to_case,
    abaqus_ledger,
    read_abaqus_export,
)
from ._run import (
    abaqus_point_masses,
    read_abaqus_input_facts,
    read_abaqus_run_evidence,
)
from .archiver import AbaqusCaseArchiver
from .conformance import AbaqusConformanceChecker
from .converter import AbaqusCaseConverter
from .evidence import AbaqusRunEvidenceReader
from .exporter import AbaqusResultExporter
from .input import AbaqusInputReader
from .runner import AbaqusJobRunner

__all__ = [
    "ABAQUS_NPZ_FORMAT",
    "abaqus_export_to_case",
    "abaqus_ledger",
    "abaqus_point_masses",
    "abaqus_solver",
    "read_abaqus_export",
    "read_abaqus_input_facts",
    "read_abaqus_run_evidence",
]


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
