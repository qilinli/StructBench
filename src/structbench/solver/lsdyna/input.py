"""InputReader: LS-DYNA keyword facts, and the evidence the deck asked for."""

from __future__ import annotations

from dataclasses import dataclass

from structbench.core import EvidenceRequestAudit, InputFacts
from structbench.core.io.lsdyna_run import read_input_facts

#: Databases every run must request, whatever it models: the energy ledger
#: and time-step history (E5, E4) and the per-part account (E6).
_REQUIRED_DATABASES = ("DATABASE_GLSTAT", "DATABASE_MATSUM")
#: Databases a run must request when it has the feature they record (E7).
_REQUIRED_WITH_FEATURE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("contact", ("DATABASE_RCFORC", "DATABASE_SLEOUT")),
    ("rigid_plane", ("DATABASE_RWFORC",)),
    ("prescribed_motion", ("DATABASE_BNDOUT",)),
)
#: A ledger term is required of the runs that can produce it.
_REQUIRED_ENERGY_TERMS: tuple[tuple[str, str], ...] = (
    ("zero_energy_mode", "under_integrated"),
    ("rigid_surface", "rigid_plane"),
    ("contact", "contact"),
    ("damping", "damping"),
)


def _audit_requests(facts: InputFacts) -> EvidenceRequestAudit:
    if facts.databases_requested is None:
        return EvidenceRequestAudit.unassessed_input()
    features = {
        "contact": bool(facts.contact_defined),
        "rigid_plane": bool(facts.rigid_planes),
        "prescribed_motion": bool(facts.prescribed_motion_defined),
        "damping": bool(facts.damping_defined),
        "under_integrated": any(p.under_integrated for p in facts.parts),
    }
    required = set(_REQUIRED_DATABASES)
    for feature, databases in _REQUIRED_WITH_FEATURE:
        if features[feature]:
            required.update(databases)
    terms = {term for term, feature in _REQUIRED_ENERGY_TERMS if features[feature]}
    missing = {d.lower() for d in required - facts.databases_requested}
    if facts.energy_terms_computed is None:
        missing.add("control_energy:stated")
        n_energy = 1
    else:
        missing |= {f"control_energy:{t}" for t in terms - facts.energy_terms_computed}
        n_energy = len(terms)
    return EvidenceRequestAudit.checked(
        missing=missing,
        n_required=len(required) + n_energy,
    )


@dataclass(frozen=True)
class LsDynaInputReader:
    """Reads a ``.k`` deck with the existing LS-DYNA input reader."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_input_facts(deck_text, source_units=source_units)

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit:
        facts = self.read_input_facts(deck_text, source_units=source_units)
        return _audit_requests(facts)
