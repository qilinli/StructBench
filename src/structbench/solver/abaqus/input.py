"""InputReader: what an Abaqus input establishes, and the evidence it asked for."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import EvidenceRequestAudit, InputFacts
from structbench.core.io.abaqus_run import (
    CONTACT_OUTPUTS,
    LEDGER_REQUIRED_OUTPUTS,
    read_abaqus_input_facts,
)

#: Abaqus outputs a run must name when it has the feature whose ledger term
#: they carry: the modes' energy, and contact, which is ALLFD - ALLPW.
_WITH_FEATURE: tuple[tuple[str, frozenset[str]], ...] = (
    ("under_integrated", frozenset({"ALLAE"})),
    ("contact", CONTACT_OUTPUTS),
)
#: Field frames at exactly ``kΔ``, and the ledger sampled at them.
_CLOCKS = frozenset({"TIME_MARKS", "HISTORY_ON_FIELD_CLOCK"})
_MESHED = frozenset({"solid", "shell", "beam"})


def _audit_requests(facts: InputFacts) -> EvidenceRequestAudit:
    if facts.time_integration != "explicit":
        return EvidenceRequestAudit.unsupported()
    if facts.databases_requested is None:
        return EvidenceRequestAudit.unassessed_input()
    requested = facts.databases_requested
    meshed = [p for p in facts.parts if p.discretisation in _MESHED]
    features = {
        "under_integrated": any(p.under_integrated is not False for p in meshed),
        "contact": facts.contact_defined is not False,
    }
    outputs = set(LEDGER_REQUIRED_OUTPUTS)
    for feature, needed in _WITH_FEATURE:
        if features[feature]:
            outputs |= needed
    energy = outputs - requested
    clocks = _CLOCKS - requested
    unconfirmed: set[str] = set()
    if energy and "SOLVER_CHOSEN_HISTORY" in requested:
        unconfirmed |= energy
        energy = set()
    if "HISTORY_ON_FIELD_CLOCK" in clocks and "CLOCK_UNESTABLISHED" in requested:
        unconfirmed.add("HISTORY_ON_FIELD_CLOCK")
        clocks = clocks - {"HISTORY_ON_FIELD_CLOCK"}
    missing = {f"energy_output:{o.lower()}" for o in energy}
    missing |= {f"output:{c.lower()}" for c in clocks}
    return EvidenceRequestAudit.checked(
        missing=missing,
        n_required=len(outputs) + len(_CLOCKS),
        n_unconfirmed=len(unconfirmed),
    )


@dataclass(frozen=True)
class AbaqusInputReader:
    """Reads an ``.inp`` with the existing Abaqus input reader."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_abaqus_input_facts(deck_text, source_units=source_units)

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit:
        facts = self.read_input_facts(deck_text, source_units=source_units)
        return _audit_requests(facts)
