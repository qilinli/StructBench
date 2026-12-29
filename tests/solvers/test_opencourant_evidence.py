"""Run evidence from the OpenCourant starter, engine and binary history."""

import math
import struct
from pathlib import Path

import pytest
from opencourant_fixtures import UNITS, unpack_fixture

from structbench.core import (
    Absence,
    AbsenceReason,
    EvidenceItem,
    RunEvidence,
    SolverIdentity,
    TerminationRecord,
)
from structbench.solvers.opencourant.archiver import OpenCourantArchiver
from structbench.solvers.opencourant.evidence import OpenCourantRunEvidenceReader
from structbench.solvers.opencourant.input import read_deck
from structbench.verification.measures import RUN_MEASURES

_IDENTITY = SolverIdentity(
    "opencourant",
    version=None,
    revision="cb760c206e34",
    precision="double",
    parallel_layout="omp:1",
)
_TIME = tuple(i * 2**-10 * 1e-3 for i in range(5))
_STEP = (2**-20 * 1e-3,) * 5


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return unpack_fixture("tied_wedge", tmp_path)


def _read(case_dir: Path, **options: bool) -> RunEvidence:
    return OpenCourantRunEvidenceReader().read_run_evidence(
        case_dir, source_units=UNITS, **options
    )


def test_starter_warning_and_normal_engine(run_dir: Path) -> None:
    run = _read(run_dir)
    assert run.identity == _IDENTITY
    assert run.termination == (
        TerminationRecord("normal", 3.910065e-6, 4101, "end_time"),
    )
    assert (run.n_errors, run.n_warnings) == (0, 1)
    assert run.timestep == (_TIME, _STEP)
    assert not run.unparsable


def test_full_revolution_ledger_in_joules(run_dir: Path) -> None:
    ledger = _read(run_dir).ledger
    assert ledger is not None and ledger.solver_total is not None
    assert ledger.origin == "solver"
    assert ledger.time == _TIME
    assert ledger.identity == {
        "internal": 1,
        "kinetic": 1,
        "discrete_element": 1,
        "contact": 1,
        "zero_energy_mode": 1,
    }
    assert ledger.terms.keys() == {*ledger.identity, "external_work"}
    joules = 1e-3 * math.tau / math.sin(math.radians(2))
    assert ledger.terms["kinetic"][0] == pytest.approx(1731.4512939453125 * joules)
    assert ledger.terms["internal"][-1] == pytest.approx(18.3591687951)
    assert ledger.terms["external_work"][-1] == pytest.approx(-0.1923355689)
    assert ledger.solver_total[-1] == pytest.approx(311.5345055642, abs=1e-9)
    peak = max(map(abs, ledger.solver_total))
    for i, total in enumerate(ledger.solver_total):
        stores = sum(sign * ledger.terms[k][i] for k, sign in ledger.identity.items())
        assert abs(stores - total) / peak < 1e-6


def test_nonzero_stores_and_work_without_a_wedge(run_dir: Path) -> None:
    # Use the same T01 with distinct values for globals 8 to 12 at t=0.
    path = run_dir / "tied_wedgeT01"
    data = bytearray(path.read_bytes())
    struct.pack_into(">5f", data, 860, 1, 2, 3, 4, 5)
    path.write_bytes(data)
    (run_dir / "tied_wedge_0000.rad").write_text("/END\n")
    ledger = _read(run_dir).ledger
    assert ledger is not None and ledger.solver_total is not None
    assert ledger.terms["kinetic"][0] == (1731.4512939453125 + 1) * 1e-3
    assert ledger.terms["external_work"][0] == 2e-3
    assert ledger.terms["discrete_element"][0] == 3e-3
    assert ledger.terms["contact"][0] == 4e-3
    assert ledger.terms["zero_energy_mode"][0] == 5e-3
    assert ledger.solver_total[0] == (1731.4512939453125 + 2) * 1e-3


def test_run_measures_keep_the_rigid_surface_gap(run_dir: Path) -> None:
    run = _read(run_dir)
    text = (run_dir / "tied_wedge_0000.rad").read_text()
    facts = read_deck(text, source_units=UNITS).facts
    rows = {name: measure(run, facts) for name, measure in RUN_MEASURES.items()}
    assert rows["terminated_normally"].value == 1
    assert rows["solver_error_count"].value == 0
    assert rows["solver_warning_count"].value == 1
    assert rows["solver_identity_complete"].value == 1  # missing version
    assert rows["timestep_min_ratio"].value == 1
    assert rows["timestep_min_ratio"].n_samples == 5
    assert rows["zero_energy_mode_final_over_internal_final"].value == 0
    assert rows["zero_energy_mode_peak_over_internal_peak"].value == 0
    for name in (
        "energy_gain_max",
        "energy_loss_max",
        "energy_residual_final",
        "total_energy_change_final",
        "zero_energy_mode_final_over_initial_total",
    ):
        assert rows[name].absence == Absence(
            AbsenceReason.SOURCE_MISSING, frozenset({EvidenceItem.E5})
        )


def test_fast_classification_never_opens_history(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = []
    original = Path.open

    def observe(path, *args, **kwargs):
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    run = _read(run_dir, include_ledger=False)
    assert run.identity == _IDENTITY
    assert run.termination and run.termination[0].status == "normal"
    assert run.ledger is run.timestep is None
    assert not run.unparsable
    assert run_dir / "tied_wedgeT01" not in opened
    assert _read(run_dir).ledger is not None
    assert run_dir / "tied_wedgeT01" in opened


def test_redacted_archive_without_animations(run_dir: Path) -> None:
    expected = _read(run_dir)
    archiver = OpenCourantArchiver()
    plan = archiver.archive_artifacts(run_dir, run_dir.name)
    for path in plan.retained_files:
        path.unlink()
    for path in plan.run_files:
        if redacted := archiver.redact_for_archive(path):
            path.write_bytes(redacted)
    assert "<path>" in (run_dir / "tied_wedge_0000.out").read_text()
    assert _read(run_dir, archived=True) == expected


@pytest.mark.parametrize(
    ("name", "end", "errors"),
    [
        ("truncated_crash", TerminationRecord("none"), 0),
        ("error_termination", TerminationRecord("error"), 3),
    ],
)
def test_unfinished_runs(
    tmp_path: Path, name: str, end: TerminationRecord, errors: int
) -> None:
    case = unpack_fixture(name, tmp_path)
    run = _read(case)
    assert run.identity == _IDENTITY
    assert run.termination == _read(case, include_ledger=False).termination == (end,)
    assert RUN_MEASURES["terminated_normally"](run, None).value == 0
    assert (run.n_errors, run.n_warnings) == (errors, 1)
    assert run.ledger is run.timestep is None
    assert run.unparsable == {"energy_ledger"}


def test_listings_alone_supply_status_and_identity(run_dir: Path) -> None:
    (run_dir / "runner.log").unlink()
    run = _read(run_dir)
    assert run.identity == _IDENTITY
    assert run.termination and run.termination[0].status == "normal"
    assert (run.n_errors, run.n_warnings) == (0, 1)


def test_error_overrides_normal_marker_in_log_only(run_dir: Path) -> None:
    for listing in run_dir.glob("*.out"):
        listing.unlink()
    log = run_dir / "runner.log"
    log.write_text(log.read_text().replace("Double Precision", "SINGLE PRECISION"))
    run = _read(run_dir)
    assert run.identity and run.identity.precision == "single"
    assert run.identity.parallel_layout == "omp:1"
    assert run.termination == (
        TerminationRecord("normal", n_steps=4101, criterion="end_time"),
    )
    log.write_text(log.read_text() + "\n** ERROR IN ENGINE\n")
    run = _read(run_dir)
    assert run.termination and run.termination[0].status == "error"
    assert run.n_errors == 1


def test_normal_starter_is_not_a_normal_run(tmp_path: Path) -> None:
    (tmp_path / "runner.log").write_text(
        "** OpenCourant Starter **\n NORMAL TERMINATION\n 0 ERROR(S)\n"
        "** OpenCourant Engine **\n NORMAL TERMINATION"
    )
    assert _read(tmp_path).termination == (TerminationRecord("none"),)


@pytest.mark.parametrize("missing", [True, False], ids=["missing", "corrupt"])
def test_bad_history_preserves_the_log(run_dir: Path, missing: bool) -> None:
    history = run_dir / "tied_wedgeT01"
    if missing:
        history.unlink()
    else:
        history.write_bytes(b"invalid T01")
    run = _read(run_dir)
    assert run.termination and run.termination[0].status == "normal"
    assert run.ledger is run.timestep is None
    assert run.unparsable == {"energy_ledger"}


def test_absent_or_corrupt_logs_do_not_invent_evidence(tmp_path: Path) -> None:
    assert _read(tmp_path) == RunEvidence()
    (tmp_path / "runner.log").write_bytes(b"\xff\ncorrupt\n")
    run = _read(tmp_path)
    assert run.identity is run.n_errors is run.n_warnings is None
    assert run.termination == (TerminationRecord("none"),)
