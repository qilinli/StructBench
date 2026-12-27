"""Compares a reader's ``evidence_request_audit`` with the measure it replaces.

``integrity.py`` still derives ``input_requests_required_evidence`` from the
solver's own output names. The readers now state the same finding themselves,
so on every input the two must agree. This file goes when that code does.
"""

from __future__ import annotations

from structbench.core import InputFacts
from structbench.core.evidence import AbsenceReason, EvidenceItem
from structbench.verification.measures import measure_case


def assert_matches_the_measure(facts: InputFacts) -> None:
    audit = facts.evidence_request_audit
    assert audit is not None
    (row,) = (
        m
        for m in measure_case(None, facts, None, case_id="c").measurements
        if m.quantity == "input_requests_required_evidence"
    )
    if row.absence is not None:
        if row.absence.reason is AbsenceReason.UNSUPPORTED:
            assert audit.status == "unsupported"
        else:
            assert audit.status == "unassessed_input"
            assert row.absence.missing == {EvidenceItem.E1}
        return
    assert audit.status == "checked"
    assert len(audit.missing) == row.value
    assert audit.n_required == row.n_samples
    assert audit.n_unconfirmed == row.detail.get("unconfirmed", 0)
    assert min(audit.missing, default=None) == row.detail.get("first_missing")
