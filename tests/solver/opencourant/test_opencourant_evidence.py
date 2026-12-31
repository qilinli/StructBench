"""Run evidence from the OpenCourant starter, engine and binary history."""

import math
import struct
from pathlib import Path

import pytest
from tests.solver.opencourant.fixtures import UNITS, unpack_fixture

from structbench.core import (
    Absence,
    AbsenceReason,
    EvidenceItem,
    RunEvidence,
    SolverIdentity,
    TerminationRecord,
)
from structbench.solver.opencourant.archiver import OpenCourantArchiver
from structbench.solver.opencourant.evidence_reader import (
    OpenCourantRunEvidenceReader,
    engine_ended_normally,
)
from structbench.solver.opencourant.input import read_deck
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
        TerminationRecord("normal", _TIME[-1], 4101, "end_time"),
    )
    assert (run.n_errors, run.n_warnings) == (0, 1)
    assert run.timestep == (_TIME, _STEP)
    assert not run.unparsable
    assert engine_ended_normally(run_dir, run_dir.name) == (True, "cb760c206e34")


def test_full_revolution_ledger_in_joules(run_dir: Path) -> None:
    ledger = _read(run_dir).ledger
    assert ledger is not None and ledger.solver_total is not None
    assert ledger.origin == "solver"
    assert ledger.time == _TIME
    assert ledger.identity == {
        "internal": 1,
        "kinetic": 1,
        "contact": 1,
        "zero_energy_mode": 1,
    }
    assert ledger.terms.keys() == {
        *ledger.identity,
        "discrete_element",
        "external_work",
    }
    joules = 1e-3 * math.tau / math.sin(math.radians(2))
    assert ledger.terms["kinetic"][0] == pytest.approx(1758.9346923828125 * joules)
    assert ledger.terms["internal"][-1] == pytest.approx(18.3243268200)
    assert ledger.terms["external_work"][-1] == pytest.approx(-5.1490779432)
    assert ledger.solver_total[-1] == pytest.approx(311.5257577050, abs=1e-9)
    peak = max(map(abs, ledger.solver_total))
    residuals = []
    for i, total in enumerate(ledger.solver_total):
        stores = sum(sign * ledger.terms[k][i] for k, sign in ledger.identity.items())
        residuals.append(abs(stores - total) / peak)
    assert max(residuals) == pytest.approx(4.446e-8, rel=1e-3)


def test_spring_is_reported_but_not_added_to_the_total(run_dir: Path) -> None:
    # Use the same T01 with distinct values for globals 8 to 12 at t=0.
    path = run_dir / "tied_wedgeT01"
    data = bytearray(path.read_bytes())
    struct.pack_into(">5f", data, 860, 1, 2, 3, 4, 5)
    path.write_bytes(data)
    ledger = _read(run_dir).ledger
    assert ledger is not None and ledger.solver_total is not None
    joules = 1e-3 * math.tau / math.sin(math.radians(2))
    assert ledger.terms["kinetic"][0] == pytest.approx(
        (1758.9346923828125 + 1) * joules
    )
    assert ledger.terms["external_work"][0] == pytest.approx(2 * joules)
    assert ledger.terms["discrete_element"][0] == pytest.approx(3 * joules)
    assert "discrete_element" not in ledger.identity
    assert ledger.terms["contact"][0] == pytest.approx(4 * joules)
    assert ledger.terms["zero_energy_mode"][0] == pytest.approx(5 * joules)
    assert ledger.solver_total[0] == pytest.approx((1758.9346923828125 + 2) * joules)


@pytest.mark.parametrize(
    "defect", ["missing", "unreadable", "non-wedge", "unread-card"]
)
def test_bad_deck_preserves_only_the_history_clock(run_dir: Path, defect: str) -> None:
    deck = run_dir / "tied_wedge_0000.rad"
    if defect == "missing":
        deck.unlink()
    elif defect == "unreadable":
        deck.write_bytes(b"\xff")
    elif defect == "non-wedge":
        deck.write_text("/END\n")
    else:
        deck.write_text(deck.read_text().replace("/END", "/UNREAD\n/END"))
    run = _read(run_dir)
    assert run.ledger is None
    assert run.unparsable == {"energy_ledger"}
    assert run.timestep == (_TIME, _STEP)


@pytest.mark.parametrize(
    "defect", ["missing-last", "extra", "off-cadence", "late-start"]
)
def test_history_must_cover_the_decks_clock(run_dir: Path, defect: str) -> None:
    path = run_dir / "tied_wedgeT01"
    data = bytearray(path.read_bytes())
    # The fixture has an 816-byte header and five 192-byte samples.
    if defect == "missing-last":
        del data[-192:]
    elif defect == "extra":
        data.extend(data[-192:])
        struct.pack_into(">f", data, -192 + 4, 5 * 2**-10)
    elif defect == "off-cadence":
        struct.pack_into(">f", data, 816 + 2 * 192 + 4, 2.5 * 2**-10)
    else:
        struct.pack_into(">f", data, 816 + 4, 2**-11)
    path.write_bytes(data)
    run = _read(run_dir)
    assert run.ledger is None
    assert run.unparsable == {"energy_ledger"}
    if defect == "missing-last":
        assert run.timestep == (_TIME[:-1], _STEP[:-1])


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
        # Cycle 4000 is cut off mid-time. Cycle 3000 was the last observation.
        ("truncated_crash", TerminationRecord("none", 2.8610e-3 * 1e-3), 0),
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
    assert engine_ended_normally(case, name) == (False, "cb760c206e34")
    assert run.ledger is run.timestep is None
    assert run.unparsable == {"energy_ledger"}


def test_listings_alone_supply_status_and_identity(run_dir: Path) -> None:
    (run_dir / "runner.log").unlink()
    run = _read(run_dir)
    assert run.identity == _IDENTITY
    assert run.termination and run.termination[0].status == "normal"
    assert (run.n_errors, run.n_warnings) == (0, 1)
    assert engine_ended_normally(run_dir, run_dir.name) == (True, "cb760c206e34")


@pytest.mark.parametrize("path", ["runner.log", "tied_wedge_0001.out"])
@pytest.mark.parametrize(
    ("message", "errors"),
    [
        ("USER BREAK", 0),
        ("ERROR TERMINATION", 0),
        ("**ERROR : NODAL TIME STEP LESS OR EQUAL DTMIN", 1),
    ],
)
def test_engine_abort_overrides_other_streams_normal_end(
    run_dir: Path, path: str, message: str, errors: int
) -> None:
    stream = run_dir / path
    text = stream.read_text()
    if message == "USER BREAK":
        text = text.replace(
            "TOTAL NUMBER OF CYCLES", "USER BREAK\nTOTAL NUMBER OF CYCLES"
        )
    else:
        text = text.replace("NORMAL TERMINATION", f"{message}\nNORMAL TERMINATION")
    stream.write_text(text)
    run = _read(run_dir)
    assert run.termination and run.termination[0].status == "error"
    assert run.n_errors == errors
    assert engine_ended_normally(run_dir, run_dir.name) == (False, "cb760c206e34")


@pytest.mark.parametrize("abort", ["USER BREAK", "**ERROR : FAILED", "2 ERROR(S)"])
def test_abort_after_a_complete_footer_is_not_ignored(
    run_dir: Path, abort: str
) -> None:
    log = run_dir / "runner.log"
    log.write_text(log.read_text() + abort)
    assert engine_ended_normally(run_dir, run_dir.name) == (False, "cb760c206e34")


def test_revision_comes_from_the_engine_listing(run_dir: Path) -> None:
    listing = run_dir / "tied_wedge_0001.out"
    listing.write_text(listing.read_text().replace("cb760c206e34", "123456789abc"))
    assert engine_ended_normally(run_dir, run_dir.name) == (True, "123456789abc")
    run = _read(run_dir)
    assert run.identity and run.identity.revision == "123456789abc"


def test_unspaced_warning_is_counted(run_dir: Path) -> None:
    log = run_dir / "runner.log"
    log.write_text(log.read_text() + "**WARNING : CHECK TIME STEP\n")
    run = _read(run_dir)
    assert run.n_warnings == 2
    assert run.termination and run.termination[0].status == "normal"


def test_starter_title_cannot_start_the_engine(tmp_path: Path) -> None:
    (tmp_path / "runner.log").write_text(
        "** OpenCourant Starter **\n** OpenCourant Engine\n"
        "NORMAL TERMINATION\nTOTAL NUMBER OF CYCLES : 1\n"
    )
    assert _read(tmp_path).termination == (TerminationRecord("none"),)


@pytest.mark.parametrize(
    "footer",
    ["", "unexpected line\nTOTAL NUMBER OF CYCLES : 7\n", "TOTAL NUMBER OF CYCLES : 7"],
)
def test_engine_requires_a_complete_normal_end(tmp_path: Path, footer: str) -> None:
    (tmp_path / "runner.log").write_text(
        "** OpenCourant Engine **\nNORMAL TERMINATION\n" + footer
    )
    run = _read(tmp_path)
    assert run.termination and run.termination[0].status == "none"
    assert engine_ended_normally(tmp_path, tmp_path.name) == (False, "unknown")


@pytest.mark.parametrize("path", ["runner.log", "tied_wedge_0001.out"])
def test_conflicting_engine_footers_are_not_normal(run_dir: Path, path: str) -> None:
    stream = run_dir / path
    stream.write_text(stream.read_text().replace("NORMAL TERMINATION", ""))
    assert engine_ended_normally(run_dir, run_dir.name) == (False, "cb760c206e34")


@pytest.mark.parametrize(
    ("cycle", "observed"),
    [
        ("", None),
        (" 4100  .391E-02  .9537E-06 SOLID  1  0.0%\n", 0.391e-2 * 1e-3),
    ],
)
def test_final_time_is_observed_not_the_run_deadline(
    tmp_path: Path, cycle: str, observed: float | None
) -> None:
    (tmp_path / f"{tmp_path.name}_0001.out").write_text(
        " FINAL TIME . . . . . .  0.5000000E-02\n"
        f"{cycle} NORMAL TERMINATION\n TOTAL NUMBER OF CYCLES : 4101\n"
    )
    run = _read(tmp_path, include_ledger=False)
    assert run.termination == (TerminationRecord("normal", observed, 4101, "end_time"),)


@pytest.mark.parametrize(("domains", "layout"), [(1, "omp:3"), (4, "spmd:4")])
@pytest.mark.parametrize("path", ["runner.log", "tied_wedge_0001.out"])
def test_engine_parallel_layout(
    tmp_path: Path, path: str, domains: int, layout: str
) -> None:
    case = tmp_path / "tied_wedge"
    case.mkdir()
    (case / path).write_text(
        "** OpenCourant Engine **\n"
        f" NUMBER OF SPMD DOMAINS           {domains}\n"
        " NUMBER OF THREADS PER DOMAIN     3\n"
    )
    run = _read(case, include_ledger=False)
    assert run.identity and run.identity.parallel_layout == layout


def test_error_overrides_normal_marker_in_log_only(run_dir: Path) -> None:
    for listing in run_dir.glob("*.out"):
        listing.unlink()
    log = run_dir / "runner.log"
    log.write_text(log.read_text().replace("Double Precision", "SINGLE PRECISION"))
    run = _read(run_dir)
    assert run.identity and run.identity.precision == "single"
    assert run.identity.parallel_layout == "omp:1"
    assert run.termination == (
        TerminationRecord("normal", _TIME[-1], 4101, "end_time"),
    )
    fast = _read(run_dir, include_ledger=False)
    assert fast.termination == (
        TerminationRecord("normal", 3.8147e-3 * 1e-3, 4101, "end_time"),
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
