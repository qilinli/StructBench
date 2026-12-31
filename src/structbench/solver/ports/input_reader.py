"""InputReader port."""

from __future__ import annotations

from typing import Protocol

from structbench.core import EvidenceRequestAudit, InputFacts


class InputReader(Protocol):
    """Reads stored input and audits the evidence the deck requested."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts: ...

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit: ...