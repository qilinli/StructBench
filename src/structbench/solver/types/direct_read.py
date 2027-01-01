"""Direct-read solver type: native results are read without an export step."""

from __future__ import annotations

from dataclasses import dataclass

from ..ports import (
    CaseArchiver,
    CaseConverter,
    ConformanceChecker,
    DeckWriter,
    InputReader,
    JobRunner,
    RunEvidenceReader,
    ScaffoldTemplate,
)
from .identity import _SolverIdentity


@dataclass(frozen=True, kw_only=True)
class DirectReadSolver(_SolverIdentity):
    """Data-generation solver whose native results are read directly."""

    template: ScaffoldTemplate
    deck_writer: DeckWriter
    input_reader: InputReader
    runner: JobRunner
    converter: CaseConverter
    evidence_reader: RunEvidenceReader
    conformance: ConformanceChecker
    archiver: CaseArchiver
