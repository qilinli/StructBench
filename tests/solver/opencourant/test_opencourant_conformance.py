"""Which OpenCourant runs conform, on the real runs and on spoiled copies of one.

The probe only measures. ``step_conformance`` of the preflight decides, so the
verdicts here are its own.
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.solver.opencourant.fixtures import UNITS, unpack_fixture

from structbench.core import ConformanceProbeResult
from structbench.solver.opencourant.conformance import OpenCourantConformanceChecker
from structbench.solver.opencourant.t01 import read_history


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return unpack_fixture("tied_wedge", tmp_path)


def _check(case_dir: Path) -> ConformanceProbeResult:
    return OpenCourantConformanceChecker().check_conformance(
        case_dir, source_units=UNITS
    )


def _verdict(probe: ConformanceProbeResult) -> tuple[str, str]:
    """The preflight verdict for a solver-checked probe (OpenCourant path)."""
    from structbench.datagen.preflight import IDENTITY_TOLERANCE

    if probe.status != "assessed" and not probe.extra_failures:
        return probe.status, probe.summary
    residual = probe.identity_residual
    problems: list[str] = []
    if probe.non_finite_terms:
        problems.append("non-finite values in " + ", ".join(probe.non_finite_terms))
    if probe.missing_terms:
        problems.append("missing " + ", ".join(probe.missing_terms))
    if probe.scale_zero:
        problems.append(
            "the solver total is zero throughout; the identity cannot be checked"
        )
    elif residual is not None and not residual <= IDENTITY_TOLERANCE:
        problems.append(
            f"the ledger identity misses by {residual:.3g} (> {IDENTITY_TOLERANCE:g})"
        )
    if probe.extra_nonzero_terms:
        problems.append(
            "non-zero outside the identity: " + ", ".join(probe.extra_nonzero_terms)
        )
    problems += list(probe.extra_failures)
    if residual is None and not problems:
        problems.append("the checker measured no ledger identity")
    if problems:
        return "fail", "; ".join(problems)
    return (
        "pass",
        f"the ledger identity closes to {residual:.2g} with the standard terms "
        "and no other term is non-zero",
    )


def _edit(name: str, old: str, new: str) -> Callable[[Path], None]:
    def edit(run: Path) -> None:
        text = (run / name).read_text()
        assert old in text
        (run / name).write_text(text.replace(old, new))

    return edit


def _shift_last(**shifts: float) -> Callable[[Path], None]:
    """Add to global variables of the last ``T01`` sample, in the deck's units."""

    def edit(run: Path) -> None:
        path = run / "tied_wedgeT01"
        last = {k: float(v[-1]) for k, v in read_history(path).globals.items()}
        new = {name: value + shifts.get(name, 0.0) for name, value in last.items()}
        old_bytes, new_bytes = (
            struct.pack(f">{len(sample)}f", *sample.values()) for sample in (last, new)
        )
        data = path.read_bytes()
        assert data.count(old_bytes) == 1
        path.write_bytes(data.replace(old_bytes, new_bytes))

    return edit


def _remove(name: str) -> Callable[[Path], None]:
    return lambda run: (run / name).unlink()


def _cut(name: str) -> Callable[[Path], None]:
    return lambda run: (run / name).write_bytes((run / name).read_bytes()[:-100])


# --- the deck -----------------------------------------------------------------


def test_the_production_deck_is_the_conformance_deck(run_dir: Path) -> None:
    checker = OpenCourantConformanceChecker()
    text = (run_dir / "tied_wedge_0000.rad").read_text()
    assert checker.needs_separate_deck is False
    assert checker.prepare_conformance_deck(text) == text


# --- a run that conforms ------------------------------------------------------


def test_a_clean_run_conforms(run_dir: Path) -> None:
    probe = _check(run_dir)
    assert (probe.status, probe.extra_failures) == ("assessed", ())
    assert (probe.missing_terms, probe.scale_zero) == ((), False)
    # The fourth sample: internal + kinetic - (net_total + external_work), over
    # the peak.
    gap = (
        77.92406463623047 + 1653.3621826171875 - (1758.9462890625 - 27.660120010375977)
    )
    assert probe.identity_residual == pytest.approx(abs(gap) / 1758.9347, rel=1e-3)
    assert dict(probe.detail) == {
        "net_energy_drift_max": pytest.approx(8.259e-6, rel=1e-3),
        # Round-off: the solver reports it from the first sample on.
        "added_mass_max": pytest.approx(1.11e-19, rel=1e-2),
        "added_mass_percent_max": pytest.approx(7.10e-14, rel=1e-3),
        "end_time": pytest.approx(4 * 2**-10 * 1e-3),
        "solver_revision": "cb760c206e34",
    }
    json.dumps(dict(probe.detail))  # the preflight stamp keeps it
    assert _verdict(probe)[0] == "pass"


# --- runs that do not ---------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("truncated_crash", "did not end normally"),
        ("error_termination", "did not end normally: 3 errors"),
        ("error_termination", "dangling_reference"),
    ],
)
def test_a_failed_run_does_not_conform(tmp_path: Path, name: str, said: str) -> None:
    probe = _check(unpack_fixture(name, tmp_path))
    assert probe.status == "not_assessable"
    assert f"{name}T01 holds no energy ledger that can be read" in probe.extra_failures
    verdict, summary = _verdict(probe)
    assert verdict == "fail"
    assert said in summary


def test_an_identity_that_does_not_close_does_not_conform(run_dir: Path) -> None:
    _shift_last(internal=1.0)(run_dir)
    probe = _check(run_dir)
    assert probe.extra_failures == ()
    assert probe.identity_residual == pytest.approx(1.0 / 1758.93, rel=1e-3)
    verdict, summary = _verdict(probe)
    assert verdict == "fail"
    assert "ledger identity misses by 0.000569" in summary


def test_the_energy_may_drift_by_one_percent(run_dir: Path) -> None:
    """The kinetic energy moves with the total, so that the identity still closes."""
    _shift_last(kinetic=-17.0, net_total=-17.0)(run_dir)
    assert _verdict(_check(run_dir))[0] == "pass"
    _shift_last(kinetic=-1.0, net_total=-1.0)(run_dir)
    probe = _check(run_dir)
    assert probe.identity_residual is not None and probe.identity_residual < 1e-5
    assert probe.detail["net_energy_drift_max"] == pytest.approx(0.0102, rel=1e-2)
    (failure,) = probe.extra_failures
    assert failure == "net_energy_drift_max is 0.0102 (> 0.01)"
    assert _verdict(probe)[0] == "fail"


@pytest.mark.parametrize(
    "shift",
    [{"added_mass": 1e-9}, {"added_mass": -1e-9}, {"added_mass_percent": 1e-6}],
)
def test_a_run_with_added_mass_does_not_conform(
    run_dir: Path, shift: dict[str, float]
) -> None:
    _shift_last(**shift)(run_dir)
    probe = _check(run_dir)
    (failure,) = probe.extra_failures
    assert "added mass" in failure
    assert _verdict(probe)[0] == "fail"


_BREAK = ("     TOTAL NUMBER", "     USER BREAK \n     TOTAL NUMBER")


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (_edit("runner.log", *_BREAK), "runner.log reports USER BREAK"),
        (_edit("tied_wedge_0001.out", *_BREAK), "_0001.out reports USER BREAK"),
        (_edit("runner.log", " 0 ERROR(S)", " 2 ERROR(S)"), "normally: 2 errors"),
        (_edit("tied_wedge_0000.rad", "/BRICK/1", "/PENTA6/1"), "supported wedge"),
        (_cut("tied_wedgeA003"), "does not convert"),
        (_remove("tied_wedgeA003"), "does not convert: ValueError.*not uniform"),
        (_remove("runner.log"), "does not convert: ValueError.*normal end"),
        (_cut("tied_wedgeT01"), "tied_wedgeT01 holds no energy ledger"),
        (_remove("tied_wedgeT01"), "tied_wedgeT01 holds no energy ledger"),
        (_remove("tied_wedge_0000.rad"), "holds no energy ledger"),
    ],
)
def test_a_run_that_does_not_conform_says_why(
    run_dir: Path, spoil: Callable[[Path], None], said: str
) -> None:
    spoil(run_dir)
    probe = _check(run_dir)
    assert any(re.search(said, why) for why in probe.extra_failures), probe
    assert not any(str(run_dir) in why for why in probe.extra_failures)
    assert _verdict(probe)[0] == "fail"


def test_a_folder_without_a_run_does_not_conform(tmp_path: Path) -> None:
    for case_dir in (tmp_path, tmp_path / "absent"):
        probe = _check(case_dir)
        assert probe.status == "not_assessable"
        assert "the run did not end normally" in probe.extra_failures
