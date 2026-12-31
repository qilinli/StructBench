"""Whether an Abaqus deck asks for the evidence the instrument needs."""

from __future__ import annotations

from structbench.core import EvidenceRequestAudit, InputFacts
from structbench.core.io.abaqus_run import CONTACT_OUTPUTS, LEDGER_REQUIRED_OUTPUTS

#: Abaqus outputs a run must name when it has the feature whose ledger term
#: they carry: the modes' energy, and contact, which is ALLFD - ALLPW.
_ABAQUS_WITH_FEATURE: tuple[tuple[str, frozenset[str]], ...] = (
    ("under_integrated", frozenset({"ALLAE"})),
    ("contact", CONTACT_OUTPUTS),
)
#: Field frames at exactly ``kΔ``, and the ledger sampled at them.
_ABAQUS_CLOCKS = frozenset({"TIME_MARKS", "HISTORY_ON_FIELD_CLOCK"})
_MESHED = frozenset({"solid", "shell", "beam"})


def audit_abaqus_requests(facts: InputFacts) -> EvidenceRequestAudit:
    """Audit the Abaqus output requests named on ``facts``."""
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
    for feature, needed in _ABAQUS_WITH_FEATURE:
        if features[feature]:
            outputs |= needed
    energy = outputs - requested
    clocks = _ABAQUS_CLOCKS - requested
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
        n_required=len(outputs) + len(_ABAQUS_CLOCKS),
        n_unconfirmed=len(unconfirmed),
    )
