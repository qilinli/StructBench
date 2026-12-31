"""Read-only solver type: readers and a converter, no runner or exporter."""

from __future__ import annotations

from dataclasses import dataclass

from ..ports import CaseConverter, InputReader, RunEvidenceReader
from .identity import _SolverIdentity


@dataclass(frozen=True, kw_only=True)
class ReadOnlySolver(_SolverIdentity):
    """Readers and a converter. No runner, deck writer, or exporter."""

    input_reader: InputReader
    evidence_reader: RunEvidenceReader
    converter: CaseConverter
