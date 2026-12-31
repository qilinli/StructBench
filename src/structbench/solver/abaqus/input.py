"""What an Abaqus input establishes about a run (E1)."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import EvidenceRequestAudit, InputFacts
from structbench.core.io.abaqus_run import read_abaqus_input_facts

from .audit import audit_abaqus_requests


@dataclass(frozen=True)
class AbaqusInputReader:
    """Reads an ``.inp`` with the existing Abaqus input reader."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_abaqus_input_facts(deck_text, source_units=source_units)

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit:
        facts = self.read_input_facts(deck_text, source_units=source_units)
        return audit_abaqus_requests(facts)
