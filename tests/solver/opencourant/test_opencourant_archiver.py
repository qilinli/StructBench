"""What of an OpenCourant run is archived, redacted, and safe to delete."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from tests.solver.opencourant.fixtures import UNITS, unpack_fixture

from structbench.core import (
    Case,
    ElementBlock,
    Material,
    Metadata,
    Nodes,
    Response,
    write_case,
)
from structbench.solver.opencourant import OpenCourantRunner
from structbench.solver.opencourant.archiver import OpenCourantArchiver

CASE = "tied_wedge"
ARCHIVER = OpenCourantArchiver()
_RECEIPT = "convert_receipt.json"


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
        "runner.log",
        "tied_wedgeT01",
        "tied_wedge_0000.out",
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
    ]
    assert plan.retained_files and not any(p.exists() for p in plan.retained_files)


@pytest.mark.skip(reason="datagen archive.plan is not solver-generic on this branch")
def test_the_pipeline_copies_each_file_once(sweep: Path) -> None:
    case_dir = sweep / CASE
    for name in ("run.json", "provenance.json"):
        (case_dir / name).write_text("{}")
    (case_dir / f"{CASE}_0001.rad").write_text("#RADIOSS ENGINE\n")
    solver = Solver(
        name="opencourant",
        display_name="OpenCourant",
        deck_extension=".rad",
        runner=OpenCourantRunner(),
        archiver=ARCHIVER,
    )
    copies = archive_plan(sweep, solver, "rod", sweep / "data", [CASE], {CASE})
    assert Counter(c.src.name for c in copies) == Counter(
        [
            "convert_receipt.json",
            "provenance.json",
            "run.json",
            "runner.log",
            f"{CASE}.h5",
            f"{CASE}T01",
            f"{CASE}_0000.out",
            f"{CASE}_0000.rad",
            f"{CASE}_0001.out",
            f"{CASE}_0001.rad",
            *(f"{CASE}A00{n}" for n in range(1, 6)),
        ]
    )


def test_a_converted_animation_file_that_is_gone_is_still_expected(
    sweep: Path,
) -> None:
    (sweep / CASE / f"{CASE}A003").unlink()
    assert [p.name for p in _heavy(sweep)] == [f"{CASE}A00{n}" for n in range(1, 6)]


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
        " HOST : alice-mac\n"
        " USER : alice\n"
        " INCLUDE /Users/alice/work/rod.inc\n"
        " INCLUDE /home/alice/work/rod.inc\n"
    )
    redacted = _redacted(path, named)
    assert "alice" not in redacted
    assert redacted.endswith(
        " HOST NAME . . . . . : <host>\n"
        " USER NAME . . . . . : <user>\n"
        " HOST NAME    <host>\n"
        " HOST : <host>\n"
        " USER : <user>\n"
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
        " node-c   Unknown,   -1 MHz   8034 MB RAM\n"
    )
    redacted = _redacted(tmp_path / "T_0001.out", table)
    for node in ("node-a", "node-b", "node-c"):
        table = table.replace(node, "<host>")
    assert redacted == table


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
    ("line", "expected"),
    [
        ("-v /Users/Alice Liddell:/work -w /work", "-v <path>:/work -w /work"),
        ("-v /Users/alice/My Projects/c01:/work -w", "-v <path>:/work -w"),
        ("-v /Volumes/Alice Disk/c01:/work -w", "-v <path>:/work -w"),
        ("-v /scratch/Alice Liddell/c01:/work -w", "-v <path>:/work -w"),
        ("open '/Volumes/Alice's Disk/c01' failed", "open '<path>' failed"),
        ('open "/scratch/Alice Liddell/c01" failed', 'open "<path>" failed'),
        ("ERROR: /Users/alice/My Projects/a.inc: missing", "ERROR: <path>: missing"),
        (" INCLUDE /home/alice/My Projects/a.inc", " INCLUDE <path>"),
        ("cc -I/Users/alice/include", "cc -I<path>"),
        ("in /mnt/c/Users/Alice Liddell/c01", "in <path>"),
    ],
)
def test_a_path_with_spaces_leaves_a_log_whole(
    tmp_path: Path, line: str, expected: str
) -> None:
    facts = "\n CommitID: cb760c206e34\n NORMAL TERMINATION\n"
    assert _redacted(tmp_path / "runner.log", line + facts) == expected + facts


@pytest.mark.parametrize(
    "folder",
    [
        "/Users/Alice Liddell",
        "/Users/alice/My Projects/c01",
        "/Volumes/Alice Disk/c01",
        "/scratch/Alice Liddell/c01",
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


def test_the_run_record_keeps_the_containers_own_script(tmp_path: Path) -> None:
    image = "docker:ghcr.io/opencourant/opencourant"
    folder = tmp_path / "alice" / CASE
    launch = OpenCourantRunner().build_run_command(image, folder, CASE)
    command = list(launch.command)
    assert any("/opt/OpenCourant" in word for word in command)
    path = tmp_path / "run.json"
    redacted = json.loads(_redacted(path, json.dumps({"command": command})))
    mount = command.index("-v") + 1
    assert "alice" in command[mount]
    command[mount] = "<path>:/work"
    assert redacted == {"command": command}


def test_a_run_record_is_searched_at_every_depth(tmp_path: Path) -> None:
    record = {
        "error": "OSError: [Errno 2] No such file: '/Users/alice/My Projects/a.out'",
        "notes": [{"seen": "in /home/Alice Liddell/c01"}],
        "wall_s": 0.6,
        "solver_version": None,
    }
    assert json.loads(_redacted(tmp_path / "run.json", json.dumps(record))) == {
        "error": "OSError: [Errno 2] No such file: '<path>'",
        "notes": [{"seen": "in <path>"}],
        "wall_s": 0.6,
        "solver_version": None,
    }


def test_a_run_record_that_names_no_path_is_archived_as_it_is(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text('{"command": ["starter", "-w", "/work"]}')
    assert ARCHIVER.redact_for_archive(path) is None


def test_a_damaged_run_record_is_still_cleared(tmp_path: Path) -> None:
    text = '{"command": ["-v", "/Users/Alice Liddell/c01:/work", "-w'
    assert _redacted(tmp_path / "run.json", text) == (
        '{"command": ["-v", "<path>:/work", "-w'
    )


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


def _write_receipt(sweep: Path, **changes: object) -> None:
    receipt = {
        "format": "structbench-convert-receipt/1",
        "source_hashes": {p.name: _sha256(p) for p in _heavy(sweep)},
        "canonical_h5_sha256": _sha256(_canonical(sweep)),
        **changes,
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


@pytest.mark.parametrize(
    "changes",
    [
        {"format": None},
        {"format": "structbench-convert-receipt/2"},
        {"source_hashes": [f"{CASE}A001"]},
        {"source_hashes": {f"{CASE}A00{n}": n for n in range(1, 6)}},
        {"source_hashes": {}},
        {"canonical_h5_sha256": None},
    ],
)
def test_a_receipt_of_another_form_vouches_for_nothing(
    sweep: Path, changes: dict[str, object]
) -> None:
    artifacts = _heavy(sweep)
    _write_receipt(sweep, **changes)
    assert ARCHIVER.vouch_for_prune(sweep, CASE, artifacts, solver_status="admitted")


def test_a_missing_frame_keeps_the_others(sweep: Path) -> None:
    lost = sweep / CASE / f"{CASE}A003"
    lost.unlink()
    present = [p for p in _heavy(sweep) if p.is_file()]
    assert len(present) == 4
    refusal = ARCHIVER.vouch_for_prune(sweep, CASE, present, solver_status="admitted")
    assert refusal is not None and lost.name in refusal


def test_no_animation_files_are_not_vouched_for(sweep: Path) -> None:
    _write_receipt(sweep, source_hashes={})  # so that the two sets are equal
    assert ARCHIVER.vouch_for_prune(sweep, CASE, (), solver_status="admitted")


def test_a_link_to_a_converted_file_is_refused(sweep: Path) -> None:
    frame = sweep / CASE / f"{CASE}A003"
    target = frame.rename(sweep / CASE / "moved")
    frame.symlink_to(target)
    assert _vouch(sweep) is not None


@pytest.mark.parametrize("folder", [CASE, "canonical"])
@pytest.mark.parametrize("inside", [False, True])
def test_a_folder_that_is_a_link_is_refused(
    sweep: Path, tmp_path_factory: pytest.TempPathFactory, inside: bool, folder: str
) -> None:
    parent = sweep if inside else tmp_path_factory.mktemp("elsewhere")
    target = (sweep / folder).rename(parent / "moved")
    (sweep / folder).symlink_to(target, target_is_directory=True)
    assert _vouch(sweep) is not None


def test_a_sweep_may_itself_be_reached_through_a_link(
    sweep: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    link = tmp_path_factory.mktemp("links") / "sweep"
    link.symlink_to(sweep, target_is_directory=True)
    assert _vouch(link) is None


@pytest.mark.parametrize("name", [f"canonical/{CASE}.h5", f"{CASE}/{_RECEIPT}"])
def test_evidence_that_is_a_link_is_refused(sweep: Path, name: str) -> None:
    target = (sweep / name).rename(sweep / "moved")
    (sweep / name).symlink_to(target)
    assert _vouch(sweep) is not None


@pytest.mark.parametrize(
    "name", ["extra.dat", "otherA001", f"{CASE}T01", f"{CASE}A001.bak", f"x/{CASE}A001"]
)
def test_a_receipt_that_names_another_file_is_refused(sweep: Path, name: str) -> None:
    frames = {path.name: _sha256(path) for path in _heavy(sweep)}
    _write_receipt(sweep, source_hashes={**frames, name: "0" * 64})
    refusal = _vouch(sweep)
    assert refusal is not None and name in refusal


def test_a_file_that_is_not_an_animation_is_not_given_up(sweep: Path) -> None:
    extra = sweep / CASE / "extra.dat"
    extra.write_bytes(b"notes")
    artifacts = (*_heavy(sweep), extra)
    _write_receipt(sweep, source_hashes={p.name: _sha256(p) for p in artifacts})
    assert ARCHIVER.vouch_for_prune(sweep, CASE, artifacts, solver_status="admitted")


def test_a_frame_listed_twice_is_refused(sweep: Path) -> None:
    frames = _heavy(sweep)
    assert ARCHIVER.vouch_for_prune(
        sweep, CASE, (*frames, frames[0]), solver_status="admitted"
    )


def test_a_copy_outside_the_case_folder_is_refused(sweep: Path) -> None:
    first, *rest = _heavy(sweep)
    outside = sweep / "elsewhere" / first.name
    outside.parent.mkdir()
    outside.write_bytes(first.read_bytes())
    assert ARCHIVER.vouch_for_prune(
        sweep, CASE, (outside, *rest), solver_status="admitted"
    )


@pytest.mark.parametrize("case_id", ["", ".", "..", f"../{CASE}", f"x\\{CASE}"])
def test_a_case_id_that_is_not_one_folder_is_refused(sweep: Path, case_id: str) -> None:
    refusal = ARCHIVER.vouch_for_prune(
        sweep, case_id, _heavy(sweep), solver_status="admitted"
    )
    assert refusal is not None and "case id" in refusal
