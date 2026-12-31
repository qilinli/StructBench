"""What an LS-DYNA keyword input establishes about a run (E1)."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import EvidenceRequestAudit, InputFacts
from structbench.core.io.lsdyna_run import read_input_facts

from .audit import audit_lsdyna_requests


@dataclass(frozen=True)
class LsDynaInputReader:
    """Reads a ``.k`` deck with the existing LS-DYNA input reader."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_input_facts(deck_text, source_units=source_units)

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit:
        facts = self.read_input_facts(deck_text, source_units=source_units)
        return audit_lsdyna_requests(facts)
