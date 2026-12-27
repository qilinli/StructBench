"""The output-request audit and the initial-state record (ADR-0082)."""

from __future__ import annotations

import pytest

from structbench.core import EvidenceRequestAudit, InitialStateFacts
from structbench.verification.results import Measurement


def _reportable(token: str) -> bool:
    try:
        Measurement("evidence_requested", 1.0, "1", detail={"first_missing": token})
    except ValueError:
        return False
    return True


@pytest.mark.parametrize(
    "token",
    ["etotal", "database_glstat", "control_energy:stated", "el_print:s", "a" * 64],
)
def test_a_missing_token_can_be_reported_as_a_measurement_detail(token: str) -> None:
    audit = EvidenceRequestAudit.checked(missing=[token], n_required=1)
    assert audit.missing == {token}
    assert _reportable(token)


@pytest.mark.parametrize(
    "token", ["ETOTAL", "", "two words", "/home/user/job.inp", "a" * 65]
)
def test_a_token_a_measurement_would_refuse_is_refused_here(token: str) -> None:
    assert not _reportable(token)
    with pytest.raises(ValueError):
        EvidenceRequestAudit.checked(missing=[token], n_required=1)


def test_missing_and_unconfirmed_requests_fit_in_the_required_ones() -> None:
    audit = EvidenceRequestAudit.checked(
        missing=["allke", "allie"], n_required=3, n_unconfirmed=1
    )
    assert (audit.status, len(audit.missing), audit.n_unconfirmed) == ("checked", 2, 1)
    with pytest.raises(ValueError):
        EvidenceRequestAudit.checked(
            missing=["allke", "allie"], n_required=2, n_unconfirmed=1
        )


@pytest.mark.parametrize(
    "counts", [{"n_required": -1}, {"n_required": 1, "n_unconfirmed": -1}]
)
def test_counts_are_not_negative(counts: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        EvidenceRequestAudit.checked(**counts)


@pytest.mark.parametrize("status", ["unassessed_input", "unsupported"])
@pytest.mark.parametrize(
    "extra",
    [{"missing": frozenset({"allke"})}, {"n_required": 1}, {"n_unconfirmed": 1}],
)
def test_an_audit_that_was_not_made_carries_no_result(status, extra) -> None:
    assert getattr(EvidenceRequestAudit, status)().status == status
    with pytest.raises(ValueError):
        EvidenceRequestAudit(status=status, **extra)


def test_an_initial_state_says_none_stated_apart_from_not_established() -> None:
    nothing_stated = InitialStateFacts()
    assert (nothing_stated.velocity, nothing_stated.hardening) == ((), ())
    hidden = InitialStateFacts(velocity=None, hardening=((7, 0.15),))
    assert hidden.velocity is None
    assert hidden.hardening == ((7, 0.15),)
