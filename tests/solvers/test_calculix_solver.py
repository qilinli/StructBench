"""What CalculiX needs to generate data: its deck, runs, checks and archive.

The runs are the fixtures of ``test_calculix_parsers``. ``tied_wedge`` was made with
an increment long enough for CalculiX to soften the contact by itself, so the clean
run here is that one without those lines. The live test needs CalculiX 2.24.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_calculix_parsers import _DECK, _FIXTURES, _UNITS, _edit, _unpack

from structbench.core import ConformanceProbeResult
from structbench.solvers import default_registry
from structbench.solvers.calculix import (
    CalculiXArchiver,
    CalculiXConformanceChecker,
    CalculiXInputReader,
    CalculiXRunEvidenceReader,
    CalculiXRunner,
)
from structbench.solvers.calculix.deck import RodImpact
from structbench.solvers.calculix.input import read_deck

_CCX = Path(os.environ.get("STRUCTBENCH_CCX", "/tmp/ccx_rod/ccxenv/bin/ccx"))
_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="runs a shell script")
_THREADS = {
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
}
#: The fixture's rod, in g, mm and ms.
_ROD = RodImpact(
    radius=5.0,
    length=40.0,
    n_r=4,
    n_z=32,
    youngs=124000.0,
    poisson=0.34,
    density=8.96e-3,
    plastic=((200.0, 0.0), (5200.0, 10.0)),
    v0=150.0,
    end_time=3e-3,
    output_interval=1e-3,
)


def _check(case_dir: Path) -> ConformanceProbeResult:
    return CalculiXConformanceChecker().check_conformance(case_dir, source_units=_UNITS)


# --- the registry -------------------------------------------------------------


def test_calculix_is_registered_as_experimental() -> None:
    registry = default_registry()
    solver = registry.require("calculix")
    assert registry.get("ccx") is registry.get("CalculiX") is solver
    assert registry.experimental_names() == ("calculix", "opencourant")
    assert solver.supports_datagen
    assert solver.exporter is None  # its results are read directly
    assert solver.deck_filename("T-0") == "T-0.inp"
    assert solver.template is not None
    assert solver.template.example_name == "calculix_copper_rod"


# --- the deck -----------------------------------------------------------------


def test_the_writer_reproduces_the_verified_deck() -> None:
    """The fixture's deck is the one the formulation was checked with."""
    written = read_deck(_ROD.input_deck(), source_units=_UNITS)
    verified = read_deck(_DECK, source_units=_UNITS)
    assert written.facts == verified.facts
    assert written.reaction == verified.reaction
    assert written.wedge is not None and verified.wedge is not None
    for name in ("front", "back", "element_id", "points", "quads"):
        np.testing.assert_array_equal(
            getattr(written.wedge, name), getattr(verified.wedge, name)
        )
    np.testing.assert_allclose(written.wedge.coords, verified.wedge.coords, atol=1e-8)


@pytest.mark.parametrize(
    ("changes", "units"),
    [
        ({"n_r": 2, "n_z": 5, "radius": 4.7 / 3.0, "length": 11.0 / 7.0}, _UNITS),
        ({"wedge_angle_deg": 5.0, "plastic": ((200.0, 0.0),)}, _UNITS),
        (
            {
                "density": 8.96e-9,
                "v0": 1.5e5,
                "end_time": 4e-4,
                "output_interval": 1e-6,
            },
            "t-mm-s",
        ),
    ],
)
def test_every_deck_is_read_whole_and_asks_for_its_evidence(
    changes: dict[str, object], units: str
) -> None:
    text = replace(_ROD, **changes).input_deck()  # type: ignore[arg-type]
    facts = CalculiXInputReader().read_input_facts(text, source_units=units)
    assert facts.unparsable == frozenset()
    audit = facts.evidence_request_audit
    assert audit is not None and (audit.status, audit.missing) == (
        "checked",
        frozenset(),
    )
    assert facts.other_termination_criteria == frozenset()
    # CalculiX reads 20 characters of a number and drops the rest.
    numbers = [w.strip() for w in re.split(r"[,\n]", text) if re.match(r" *-?\d", w)]
    assert max(map(len, numbers)) <= 20


def test_the_increment_divides_the_output_interval() -> None:
    # CalculiX prints a wave speed of 4615.3157 mm/ms for this material.
    longest = 0.25 * 2 * 1.25 * math.sin(math.radians(1.0)) / 4615.3157
    text = _ROD.input_deck()
    found = re.search(r"\*DYNAMIC, EXPLICIT, DIRECT\n(\S+), (\S+)\n", text)
    assert found is not None
    increment, end_time = map(float, found.groups())
    (per_output,) = {int(k) for k in re.findall(r"FREQUENCY=(\d+)", text)}
    assert increment * per_output == pytest.approx(1e-3, rel=1e-12)
    assert 1e-3 / per_output <= longest < 1e-3 / (per_output - 1)
    assert end_time == 3e-3
    assert replace(_ROD, dt_safety=0.125).increments_per_output == math.ceil(
        1e-3 / (longest / 2)
    )


def test_the_wall_is_fifty_times_as_stiff_as_the_rod() -> None:
    assert "PRESSURE-OVERCLOSURE=LINEAR\n6200000, 0.0\n" in _ROD.input_deck()


@pytest.mark.parametrize(
    "changes",
    [
        {"radius": 0.0},
        {"v0": -150.0},
        {"density": math.nan},
        {"youngs": math.inf},
        {"poisson": 0.5},
        {"wedge_angle_deg": 90.0},
        {"n_r": 1},
        {"plastic": ()},
        {"end_time": 2.5e-3},
        {"end_time": 1e-4},
    ],
)
def test_a_rod_that_has_no_deck_is_refused(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        replace(_ROD, **changes)  # type: ignore[arg-type]


# --- the runner ---------------------------------------------------------------


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def test_a_native_run_is_ccx_on_the_case_with_its_threads_pinned(
    tmp_path: Path,
) -> None:
    runner = CalculiXRunner()
    spec = runner.build_run_command("/opt/ccx", tmp_path, "T-0")
    assert spec.command == ("/opt/ccx", "-i", "T-0")
    assert spec.cwd == tmp_path
    assert dict(spec.env) == dict.fromkeys(_THREADS, "1")
    assert spec.cleanup_commands == ()
    # Nothing to ask of ``ccx``: ``run`` ends its processes with a signal.
    assert runner.build_terminate_command("/opt/ccx", tmp_path, "T-0") == ()
    assert set(
        dict(
            CalculiXRunner(threads=4).build_run_command("ccx", tmp_path, "T").env
        ).values()
    ) == {"4"}


def test_a_container_run_mounts_the_case_and_is_named_for_its_removal(
    tmp_path: Path,
) -> None:
    runner = CalculiXRunner()
    spec = runner.build_run_command("docker:lab/ccx:2.24", tmp_path, "T-0")
    command = list(spec.command)
    assert command[:4] == ["docker", "run", "--rm", "--init"]
    assert command[-4:] == ["lab/ccx:2.24", "ccx", "-i", "T-0"]
    name = command[command.index("--name") + 1]
    assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]+", name) and "T-0" in name
    assert command[command.index("-v") + 1] == f"{tmp_path.resolve()}:/work"
    assert command[command.index("-w") + 1] == "/work"
    if sys.platform != "win32":
        assert command[command.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    # The pins are docker's own environment; it hands on the ones it is told to.
    assert dict(spec.env) == dict.fromkeys(_THREADS, "1")
    handed_on = {b for a, b in zip(command, command[1:], strict=False) if a == "--env"}
    assert handed_on == _THREADS
    assert spec.cleanup_commands == (("docker", "rm", "-f", name),)
    (stop,) = runner.build_terminate_command(
        "docker:lab/ccx:2.24", tmp_path, "T-0", launched=spec
    )
    assert stop.command == ("docker", "stop", name)


def test_equal_case_ids_of_two_sweeps_get_two_containers(tmp_path: Path) -> None:
    runner = CalculiXRunner()
    one, two = (
        runner.build_run_command("docker:ccx", tmp_path / sweep / "T-0", "T-0")
        for sweep in ("a", "b")
    )
    assert one.cleanup_commands != two.cleanup_commands


@_POSIX
def test_an_executable_is_found_on_the_path_or_where_it_is_said_to_be(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CalculiXRunner()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.chdir(tmp_path)
    for asked in (None, "ccx", "bin/ccx", "docker:lab/ccx"):
        assert runner.resolve_executable(asked) is None
    (tmp_path / "bin").mkdir()
    ccx = str(_script(tmp_path / "bin" / "ccx", ":"))
    # A job runs in its own folder, so a relative path must not stay relative.
    for asked in (None, "ccx", "bin/ccx", ccx):
        assert runner.resolve_executable(asked) == ccx
    _script(tmp_path / "bin" / "docker", ":")
    assert runner.resolve_executable("docker:lab/ccx") == "docker:lab/ccx"
    assert runner.resolve_executable("docker:") is None


@_POSIX
def test_the_version_is_what_the_program_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CalculiXRunner()
    # 2.24 prints this and returns 201.
    said = "echo; echo 'This is Version 2.24'; echo; exit 201"
    ccx = _script(tmp_path / "ccx", said)
    assert runner.probe_version(str(ccx)) == "2.24"
    assert runner.probe_version(str(_script(tmp_path / "mute", ":"))) is None
    assert runner.probe_version(str(tmp_path / "absent")) is None
    _script(
        tmp_path / "docker", f'[ "$*" = "run --rm lab/ccx ccx -v" ] || exit 1\n{said}'
    )
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert runner.probe_version("docker:lab/ccx") == "2.24"


@pytest.mark.parametrize(
    ("command", "stand_in"),
    [
        (["ccx", "-i", "T-0"], False),
        (["/opt/bin/ccx_2.24", "-i", "T-0"], False),
        (["ccx.exe", "-i", "T-0"], False),
        (["docker", "run", "--rm", "lab/ccx", "ccx", "-i", "T-0"], False),
        (["python", "fake_ccx.py", "-i", "T-0"], True),
        (["/tmp/fake_ccx", "-i", "T-0"], True),
        (["ccxfake", "-i", "T-0"], True),
        ([], False),  # a record that kept no command
    ],
)
def test_a_script_in_the_solvers_place_is_told_apart(
    command: list[str], stand_in: bool
) -> None:
    assert CalculiXRunner().is_stand_in_command(command) is stand_in


@pytest.mark.parametrize(
    ("case_id", "valid"),
    [
        ("TCX-pilot-0000-L2", True),
        ("a" * 38, True),
        ("a" * 39, False),
        ("", False),
        ("-i", False),
        ("T 0", False),
        ("T.0", False),
        ("../T", False),
        ("T-0\n", False),
    ],
)
def test_a_case_id_is_a_file_and_a_container_name(case_id: str, valid: bool) -> None:
    assert (CalculiXRunner().validate_case_id(case_id) is None) is valid


@pytest.mark.parametrize(
    ("folder", "valid"),
    [("runs", True), ("my runs", False), ("a:b", False), ("a\x07b", False)],
)
def test_a_work_folder_has_a_plain_path(
    tmp_path: Path, folder: str, valid: bool
) -> None:
    refusal = CalculiXRunner().validate_work_dir(tmp_path / folder)
    assert (refusal is None) is valid
    assert refusal is None or str(tmp_path) not in refusal


# --- conformance --------------------------------------------------------------


@pytest.fixture
def clean_run(tmp_path: Path) -> Path:
    case_dir = _unpack("tied_wedge", tmp_path)
    log = case_dir / "runner.log"
    log.write_text(log.read_text().replace(" Selective Spring Scaling is active\n", ""))
    return case_dir


def test_a_clean_run_conforms(clean_run: Path) -> None:
    probe = _check(clean_run)
    assert (probe.status, probe.extra_failures) == ("assessed", ())
    assert (probe.missing_terms, probe.extra_nonzero_terms) == ((), ())
    assert probe.identity_residual is not None and probe.identity_residual < 1e-5
    assert probe.detail["energy_loss_max"] == pytest.approx(0.0112, abs=1e-3)
    assert probe.detail["solver_version"] == "2.24"
    json.dumps(dict(probe.detail))  # the preflight stamp keeps it


def _append(line: str) -> Callable[[Path], None]:
    def edit(run: Path) -> None:
        with (run / "runner.log").open("a") as log:
            log.write(f"{line}\n")

    return edit


def _scale_last(name: str, factor: float) -> Callable[[Path], None]:
    """Multiply the last value the log prints for ``name``."""

    def edit(run: Path) -> None:
        log = run / "runner.log"
        head, mark, tail = log.read_text().rpartition(f" {name}")
        assert mark
        log.write_text(
            head
            + mark
            + re.sub(
                r"= *(\S+)", lambda m: f"= {float(m[1]) * factor:e}", tail, count=1
            )
        )

    return edit


def _still_frame(run: Path) -> None:
    """Zero every acceleration of the last frame."""
    frd = run / "tied_wedge.frd"
    head, mark, tail = frd.read_text().rpartition(" -4  ACCE")
    assert mark
    rows, end, rest = tail.partition("\n -3")
    zero = " 0.00000E+00" * 3
    frd.write_text(
        head + mark + re.sub(r"(?m)^( -1.{10}).*$", rf"\g<1>{zero}", rows) + end + rest
    )


def _reprint_kinetic(run: Path) -> None:
    _edit(run / "tied_wedge.dat", "1.680914E+03", "1.681914E+03")


def _drop_kinetic(run: Path) -> None:
    _edit(run / "tied_wedge.dat", " total kinetic energy", " kinetic energy")


@pytest.mark.parametrize(
    ("spoil", "said"),
    [
        (_append(" Selective Mass Scaling is active"), "mass scaling"),
        (_append(" SMS factor 1.2"), "mass scaling"),
        (_append(" Selective Spring Scaling is active"), "spring scaling"),
        (_append(" *WARNING reading *FOO: card not known"), r"\*WARNING reading"),
        (_append(" *ERROR in nonlingeo"), "did not end normally"),
        (_scale_last("total energy", 1.05), "energy_gain_max"),
        (_scale_last("total energy", 0.95), "energy_loss_max"),
        (
            lambda run: _edit(run / "tied_wedge.inp", ", 0.003\n", ", 0.004\n"),
            "ends at",
        ),
        (_still_frame, "acceleration is zero"),
        (_reprint_kinetic, "disagree on the kinetic energy"),
        (_drop_kinetic, "does not print the kinetic energy"),
        (lambda run: (run / "tied_wedge.dat").unlink(), "does not convert"),
        (lambda run: (run / "tied_wedge.frd").unlink(), "did not end normally"),
        (lambda run: (run / "runner.log").unlink(), "has no runner.log"),
    ],
)
def test_a_run_that_does_not_conform_says_why(
    clean_run: Path, spoil: Callable[[Path], None], said: str
) -> None:
    spoil(clean_run)
    failures = _check(clean_run).extra_failures
    assert any(re.search(said, failure) for failure in failures), failures
    assert not any(str(clean_run) in failure for failure in failures)


def test_the_rod_must_have_touched_the_wall(clean_run: Path) -> None:
    log = clean_run / "runner.log"
    log.write_text(
        re.sub(r"(elastic contact energy *=) *\S+", r"\1 0.000000e+00", log.read_text())
    )
    assert _check(clean_run).missing_terms == ("contact",)


def test_the_run_calculix_softened_the_contact_of_does_not_conform(
    tmp_path: Path,
) -> None:
    (failure,) = _check(_unpack("tied_wedge", tmp_path)).extra_failures
    assert "spring scaling" in failure


def test_a_killed_run_does_not_conform(tmp_path: Path) -> None:
    probe = _check(_unpack("truncated_sigsegv", tmp_path))
    assert probe.status == "not_assessable"  # it has no deck to scale its energies by
    assert "the run did not end normally" in probe.extra_failures


# --- the archive --------------------------------------------------------------


def test_the_archive_keeps_the_record_and_names_the_heavy_files(tmp_path: Path) -> None:
    archiver = CalculiXArchiver()
    case_dir = _unpack("tied_wedge", tmp_path)
    (case_dir / "tied_wedge.cvg").write_text("SUMMARY\n")
    (case_dir / "tied_wedge.12d").touch()
    plan = archiver.archive_artifacts(case_dir, "tied_wedge")
    assert {p.name for p in plan.run_files} == {
        "tied_wedge.sta",
        "tied_wedge.cvg",
        "runner.log",
    }
    assert plan.export_files == ()
    heavy = {"tied_wedge.frd", "tied_wedge.dat"}
    assert {p.name for p in plan.retained_files} == heavy
    assert archiver.retained_artifact_label == "FRD/DAT"
    # A heavy file that is gone is still expected, so its absence is reported.
    (case_dir / "tied_wedge.frd").unlink()
    (case_dir / "tied_wedge.cvg").unlink()
    plan = archiver.archive_artifacts(case_dir, "tied_wedge")
    assert {p.name for p in plan.retained_files} == heavy
    assert {p.name for p in plan.run_files} == {"tied_wedge.sta", "runner.log"}


def test_local_paths_do_not_reach_the_archive(tmp_path: Path) -> None:
    archiver = CalculiXArchiver()
    spec = CalculiXRunner().build_run_command("docker:lab/ccx", tmp_path, "T-0")
    record = tmp_path / "run.json"
    record.write_text(json.dumps({"command": spec.command, "status": "completed"}))
    redacted = archiver.redact_for_archive(record)
    assert redacted is not None
    command = json.loads(redacted)["command"]
    assert command[command.index("-v") + 1] == "<path>:/work"
    assert command[command.index("-w") + 1] == "/work"
    assert str(tmp_path) not in redacted.decode()

    log = tmp_path / "runner.log"
    log.write_text(" cannot open /home/ada/runs/T-0.inp and C:\\Users\\ada\\T.inp\n")
    assert archiver.redact_for_archive(log) == b" cannot open <path> and <path>\n"


def test_what_names_no_local_path_is_archived_as_it_is(tmp_path: Path) -> None:
    archiver = CalculiXArchiver()
    case_dir = _unpack("tied_wedge", tmp_path)
    for name in ("runner.log", "tied_wedge.inp", "tied_wedge.sta", "tied_wedge.frd"):
        assert archiver.redact_for_archive(case_dir / name) is None


@pytest.mark.parametrize("allow", [False, True])
def test_no_raw_file_is_ever_given_up(tmp_path: Path, allow: bool) -> None:
    case_dir = _unpack("tied_wedge", tmp_path)
    archiver = CalculiXArchiver()
    refusal = archiver.vouch_for_prune(
        tmp_path,
        "tied_wedge",
        archiver.archive_artifacts(case_dir, "tied_wedge").retained_files,
        solver_status="experimental",
        allow_experimental=allow,
    )
    assert refusal is not None and "ADR-0079" in refusal


# --- a run through the stages --------------------------------------------------

_STAND_IN = """\
import gzip, os, pathlib, sys
flag, job = sys.argv[1:]
assert flag == "-i" and pathlib.Path(job + ".inp").is_file()
assert {os.environ[name] for name in %r} == {"1"}
for source in pathlib.Path(%r).iterdir():
    if source.suffix == ".gz":
        data = gzip.decompress(source.read_bytes())
        pathlib.Path(job + pathlib.Path(source.stem).suffix).write_bytes(data)
print(pathlib.Path(%r, "runner.log").read_text())
"""


def test_the_run_stage_runs_a_deck_and_records_it(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    from structbench.datagen.run import run_sweep

    source = str(_FIXTURES / "tied_wedge")
    script = tmp_path / "stand_in.py"
    script.write_text(_STAND_IN % (sorted(_THREADS), source, source))
    case_dir = tmp_path / "sweep" / "T-0"
    case_dir.mkdir(parents=True)
    (case_dir / "T-0.inp").write_text(_ROD.input_deck())
    (case_dir / "provenance.json").write_text(json.dumps({"units": _UNITS}))
    solver = default_registry().require("calculix")
    (result,) = run_sweep(
        tmp_path / "sweep", solver, sys.executable, solver_args=[str(script)]
    )
    assert result.status == "completed", (case_dir / "runner.log").read_text()
    record = json.loads((case_dir / "run.json").read_text())
    assert (record["solver"], record["solver_version"]) == ("calculix", "2.24")
    assert record["stand_in"] is True


# --- CalculiX itself -----------------------------------------------------------


@pytest.mark.skipif(not _CCX.is_file(), reason="needs CalculiX (STRUCTBENCH_CCX)")
def test_calculix_runs_the_written_deck_and_conforms(tmp_path: Path) -> None:
    runner = CalculiXRunner()
    executable = runner.resolve_executable(str(_CCX))
    assert executable is not None and runner.probe_version(executable) == "2.24"
    case_dir = tmp_path / "TCX-pilot-0000"
    case_dir.mkdir()
    rod = replace(_ROD, end_time=5e-3)
    (case_dir / runner.deck_filename(case_dir.name)).write_text(rod.input_deck())
    spec = runner.build_run_command(executable, case_dir, case_dir.name)
    with (case_dir / "runner.log").open("wb") as log:
        subprocess.run(
            spec.command,
            cwd=spec.cwd,
            env={**os.environ, **dict(spec.env)},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300,
        )
    run = CalculiXRunEvidenceReader().read_run_evidence(case_dir, source_units=_UNITS)
    assert run.identity is not None and run.identity.parallel_layout == "omp:1"
    probe = _check(case_dir)
    assert (probe.status, probe.extra_failures) == ("assessed", ())
    assert (probe.missing_terms, probe.extra_nonzero_terms) == ((), ())
    assert probe.identity_residual is not None and probe.identity_residual < 1e-5
