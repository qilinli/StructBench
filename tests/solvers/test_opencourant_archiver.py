"""What of an OpenCourant run is archived, redacted, and safe to delete."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from opencourant_fixtures import UNITS, unpack_fixture

from structbench.core import (
    Case,
    ElementBlock,
    Material,
    Metadata,
    Nodes,
    Response,
    write_case,
)
from structbench.solvers.opencourant.archiver import OpenCourantArchiver

CASE = "tied_wedge"
ARCHIVER = OpenCourantArchiver()


def _redacted(path: Path, text: str) -> str:
    path.write_bytes(text.encode())
    out = ARCHIVER.redact_for_archive(path)
    assert out is not None
    return out.decode()


# --- which files ---------------------------------------------------------------


def test_the_animation_files_are_the_heavy_ones(tmp_path: Path) -> None:
    case_dir = unpack_fixture(CASE, tmp_path)
    (case_dir / "run.json").write_text("{}")
    (case_dir / f"{CASE}_0001.rad").write_text("#RADIOSS ENGINE\n")
    (case_dir / f"{CASE}_0001_0001.rst").touch()
    plan = ARCHIVER.archive_artifacts(case_dir, CASE)
    assert [p.name for p in plan.run_files] == [
        "run.json",
        "runner.log",
        "tied_wedgeT01",
        "tied_wedge_0000.out",
        "tied_wedge_0000.rad",
        "tied_wedge_0001.out",
        "tied_wedge_0001.rad",
    ]
    assert [p.name for p in plan.retained_files] == [
        f"tied_wedgeA00{n}" for n in range(1, 6)
    ]
    assert plan.export_files == ()
    assert not set(plan.run_files) & set(plan.retained_files)
    assert ARCHIVER.retained_artifact_label == "Annn"


def test_animation_files_that_are_gone_are_still_expected(tmp_path: Path) -> None:
    case_dir = unpack_fixture("truncated_crash", tmp_path)
    plan = ARCHIVER.archive_artifacts(case_dir, "truncated_crash")
    assert [p.name for p in plan.run_files] == [
        "runner.log",
        "truncated_crashT01",
        "truncated_crash_0000.rad",
    ]
    assert plan.retained_files and not any(p.exists() for p in plan.retained_files)


# --- redaction -----------------------------------------------------------------


@pytest.mark.parametrize("listing", [f"{CASE}_0000.out", f"{CASE}_0001.out"])
def test_a_listing_loses_the_host_the_user_and_the_paths(
    tmp_path: Path, listing: str
) -> None:
    path = unpack_fixture(CASE, tmp_path) / listing
    original = path.read_bytes().decode()
    assert " <host>   " in original
    # the host's place in the real table, then the lines another build could print
    named = original.replace(" <host>   ", " alice-mac.lab   ")
    named += (
        " HOST NAME . . . . . : alice-mac.lab\n"
        " USER NAME . . . . . : alice\n"
        " HOST NAME    alice-mac.lab\n"
        " INCLUDE /Users/alice/work/rod.inc\n"
        " INCLUDE /home/alice/work/rod.inc\n"
    )
    redacted = _redacted(path, named)
    assert "alice" not in redacted
    assert redacted.endswith(
        " HOST NAME . . . . . : <host>\n"
        " USER NAME . . . . . : <user>\n"
        " HOST NAME    <host>\n"
        " INCLUDE <path>\n"
        " INCLUDE <path>\n"
    )
    # Every other line of the real listing survives, whole.
    expected = original.replace("/work/tied_wedge_0000.rad", "<path>")
    assert redacted.startswith(expected)
    for kept in (
        "CommitID: cb760c206e346eff12161a2268b134ef9d48a4ef",
        "Double Precision Version",
        "HOSTNAME     CPU TYPE, FREQUENCY AND MEMORY",
        "NUMBER OF THREADS PER DOMAIN",
        "ELAPSED TIME",
        "EXECUTION STARTED",
    ):
        assert kept in redacted
    if listing.endswith("_0001.out"):
        assert "NORMAL TERMINATION" in redacted
    else:
        assert "for /DT/NODA/CST" in redacted  # a deck keyword, not a path


def test_every_host_of_a_hardware_table_is_removed(tmp_path: Path) -> None:
    table = (
        " HOSTNAME     CPU TYPE, FREQUENCY AND MEMORY\n"
        " node-a   Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz, 2400 MHz, 9 MB RAM\n"
        " node-b   Unknown,   -1 MHz,   8034 MB RAM,   9031 MB swap\n"
    )
    redacted = _redacted(tmp_path / "T_0001.out", table)
    assert redacted == table.replace("node-a", "<host>").replace("node-b", "<host>")


def test_the_log_loses_its_mount_and_keeps_its_facts(tmp_path: Path) -> None:
    log = unpack_fixture(CASE, tmp_path) / "runner.log"
    original = log.read_bytes().decode()
    assert ARCHIVER.redact_for_archive(log) is None  # the real one names no path
    launch = "docker run --rm -v {}:/work -w /work ghcr.io/opencourant/opencourant\n"
    redacted = _redacted(log, launch.format("/Users/alice/runs/T-0") + original)
    assert redacted == launch.format("<path>") + original
    assert "CommitID: cb760c206e34" in redacted
    assert "STARTER RUNNING ON    1 THREAD" in redacted
    assert "NORMAL TERMINATION" in redacted


@pytest.mark.parametrize(
    "folder",
    [
        "/Users/alice/runs/T-0",
        "/home/alice/runs/T-0",
        "/Users/Alice Liddell/runs/T-0",
        "C:\\Users\\alice\\runs\\T-0",
        "/scratch/alice/T-0",
    ],
)
def test_the_run_record_loses_its_mount_and_stays_json(
    tmp_path: Path, folder: str
) -> None:
    command = ["docker", "run", "-v", f"{folder}:/work", "-w", "/work", "-nt", "1"]
    record = {"command": command, "status": "completed", "wall_s": 0.6}
    redacted = _redacted(tmp_path / "run.json", json.dumps(record, indent=2))
    command[3] = "<path>:/work"
    assert json.loads(redacted) == record


def test_the_deck_and_the_binary_files_are_archived_as_they_are(
    tmp_path: Path,
) -> None:
    case_dir = unpack_fixture(CASE, tmp_path)
    deck = case_dir / f"{CASE}_0000.rad"
    deck.write_text(deck.read_text() + "# /Users/alice/work/rod.rad\n")
    for name in (deck.name, f"{CASE}T01", f"{CASE}A001"):
        assert ARCHIVER.redact_for_archive(case_dir / name) is None


# --- pruning -------------------------------------------------------------------


def _case(frames: int | None = 2, case_id: str = CASE) -> Case:
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    return Case(
        metadata=Metadata(case_id=case_id, dimension=2, source_units=UNITS),
        nodes=Nodes(coords=square, node_id=np.arange(1, 5)),
        elements={
            "solid": ElementBlock(
                connectivity=np.array([[0, 1, 2, 3]]),
                element_id=np.array([1]),
                part_id=np.array([1]),
            )
        },
        materials=[Material(material_id=1, source_model="LAW2", source_params={})],
        response=None
        if frames is None
        else Response(
            time=np.arange(frames, dtype=float),
            node={"displacement": np.zeros((frames, 4, 2), np.float32)},
            element={},
            globals_={},
        ),
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_receipt(sweep: Path) -> None:
    receipt = {
        "source_hashes": {p.name: _sha256(p) for p in _heavy(sweep)},
        "canonical_h5_sha256": _sha256(_canonical(sweep)),
    }
    (sweep / CASE / "convert_receipt.json").write_text(json.dumps(receipt))


def _canonical(sweep: Path) -> Path:
    return sweep / "canonical" / f"{CASE}.h5"


def _heavy(sweep: Path) -> tuple[Path, ...]:
    return ARCHIVER.archive_artifacts(sweep / CASE, CASE).retained_files


@pytest.fixture
def sweep(tmp_path: Path) -> Path:
    """A sweep whose one case is converted, with its receipt."""
    unpack_fixture(CASE, tmp_path)
    _canonical(tmp_path).parent.mkdir()
    write_case(_case(), _canonical(tmp_path))
    _write_receipt(tmp_path)
    return tmp_path


def _vouch(sweep: Path, status="admitted", **options: bool) -> str | None:
    return ARCHIVER.vouch_for_prune(
        sweep, CASE, _heavy(sweep), solver_status=status, **options
    )


def test_an_experimental_solvers_files_are_kept_unless_asked(sweep: Path) -> None:
    refusal = _vouch(sweep, "experimental")
    assert refusal is not None and "ADR-0079" in refusal
    assert _vouch(sweep, "experimental", allow_experimental=True) is None
    assert _vouch(sweep) is None


@pytest.mark.parametrize("content", [None, b"", b"not an HDF5 file"])
def test_no_canonical_file_vouches_for_nothing(
    sweep: Path, content: bytes | None
) -> None:
    _canonical(sweep).unlink()
    if content is not None:
        _canonical(sweep).write_bytes(content)
        _write_receipt(sweep)  # so that only the file itself is at fault
    assert _vouch(sweep, "experimental", allow_experimental=True) is not None


@pytest.mark.parametrize("case", [_case(None), _case(case_id="other")])
def test_a_canonical_file_without_this_cases_response_vouches_for_nothing(
    sweep: Path, case: Case
) -> None:
    _canonical(sweep).unlink()
    write_case(case, _canonical(sweep))
    _write_receipt(sweep)
    assert _vouch(sweep) is not None


def test_only_the_files_that_were_converted_are_given_up(sweep: Path) -> None:
    changed = sweep / CASE / f"{CASE}A003"
    original = changed.read_bytes()
    changed.write_bytes(original + b"\0")
    refusal = _vouch(sweep)
    assert refusal is not None and changed.name in refusal
    changed.write_bytes(original)
    assert _vouch(sweep) is None
    extra = sweep / CASE / f"{CASE}A006"  # written after the conversion
    extra.write_bytes(original)
    refusal = _vouch(sweep)
    assert refusal is not None and extra.name in refusal


def test_another_canonical_file_vouches_for_nothing(sweep: Path) -> None:
    _canonical(sweep).unlink()
    write_case(_case(3), _canonical(sweep))
    assert _vouch(sweep) is not None


@pytest.mark.parametrize("text", [None, "{", "[]", "{}", '{"source_hashes": 1}'])
def test_a_receipt_that_cannot_be_read_vouches_for_nothing(
    sweep: Path, text: str | None
) -> None:
    receipt = sweep / CASE / "convert_receipt.json"
    receipt.unlink()
    if text is not None:
        receipt.write_text(text)
    assert _vouch(sweep) is not None
