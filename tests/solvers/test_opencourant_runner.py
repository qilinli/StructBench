"""How an OpenCourant job is named, launched and stopped.

The launched script runs here with small programs in the solver's place.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from structbench.core import LaunchSpec
from structbench.solvers.opencourant import OpenCourantRunner
from structbench.solvers.opencourant._files import join_decks

_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="runs a shell script")
_IMAGE = "ghcr.io/opencourant/opencourant:latest"
_STARTER_DECK = "#RADIOSS STARTER\n/BEGIN\nSTRUCTBENCH\n/END\n"
_ENGINE_DECK = "#RADIOSS ENGINE\n/RUN/STRUCTBENCH/1\n0.005\n"
#: Notes its own name, its arguments and whether the engine deck is there yet.
_NOTE = 'echo "$(basename "$0") $* $(ls c01_0001.rad)" >> calls.txt'


def _script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def _case(tmp_path: Path, deck: str) -> Path:
    case_dir = tmp_path / "sweep" / "c01"
    case_dir.mkdir(parents=True)
    (case_dir / "c01_0000.rad").write_text(deck)
    return case_dir


def _launch(
    command: tuple[str, ...], cwd: Path, **env: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=30,
    )


# --- names --------------------------------------------------------------------


def test_the_deck_is_named_as_a_starter_file() -> None:
    assert OpenCourantRunner().deck_filename("c01") == "c01_0000.rad"


@pytest.mark.parametrize(
    ("case_id", "valid"),
    [
        ("OCR-pilot-0000-L2", True),
        ("c_01", True),
        ("a" * 38, True),
        ("a" * 39, False),
        ("", False),
        ("-i", False),
        ("c 1", False),
        ("c.1", False),
        ("../c", False),
        ("a/b", False),
        ("c;ls", False),
        ("$c", False),
        ("c\n", False),
    ],
)
def test_a_case_id_is_a_file_and_a_container_name(case_id: str, valid: bool) -> None:
    assert (OpenCourantRunner().validate_case_id(case_id) is None) is valid


@pytest.mark.parametrize(
    ("folder", "valid"),
    [("runs", True), ("my runs", False), ("a:b", False), ("a\x07b", False)],
)
def test_a_work_folder_has_a_plain_path(
    tmp_path: Path, folder: str, valid: bool
) -> None:
    refusal = OpenCourantRunner().validate_work_dir(tmp_path / folder)
    assert (refusal is None) is valid
    assert refusal is None or str(tmp_path) not in refusal


# --- the executable -----------------------------------------------------------


@_POSIX
def test_an_executable_is_found_on_the_path_or_where_it_is_said_to_be(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = OpenCourantRunner()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.chdir(tmp_path)
    build = "starter_linux64_gf"
    for engine in ("engine", "engine_linux64_gf"):
        _script(tmp_path / "bin" / engine, ":")
    for asked in (None, "starter", build, f"bin/{build}", f"docker:{_IMAGE}"):
        assert runner.resolve_executable(asked) is None
    starter = str(_script(tmp_path / "bin" / "starter", ":"))
    assert runner.resolve_executable() == starter
    assert runner.resolve_executable("starter") == starter
    # A job runs in its own folder, so a relative path must not stay relative.
    found = str(_script(tmp_path / "bin" / build, ":"))
    for asked in (build, f"bin/{build}", found):
        assert runner.resolve_executable(asked) == found
    _script(tmp_path / "bin" / "docker", ":")
    assert runner.resolve_executable(f"docker:{_IMAGE}") == f"docker:{_IMAGE}"


@_POSIX
def test_a_starter_without_the_engine_of_its_build_is_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = OpenCourantRunner()
    lone = tmp_path / "lone"
    monkeypatch.setenv("PATH", f"{lone}{os.pathsep}{tmp_path / 'other'}")
    starter = str(_script(lone / "starter_linux64_gf", ":"))
    _script(lone / "engine_linux64_gf_sp", ":")  # another build's
    _script(tmp_path / "other" / "engine_linux64_gf", ":")  # not beside it
    for asked in ("starter_linux64_gf", starter):
        assert runner.resolve_executable(asked) is None
    engine = lone / "engine_linux64_gf"
    engine.write_text("not a program")
    assert runner.resolve_executable(starter) is None
    _script(engine, ":")
    for asked in ("starter_linux64_gf", starter):
        assert runner.resolve_executable(asked) == starter


@_POSIX
@pytest.mark.parametrize("name", ["fake_solver.sh", "starter_fake.sh"])
def test_a_stand_in_needs_no_engine(tmp_path: Path, name: str) -> None:
    stand_in = str(_script(tmp_path / name, ":"))
    assert OpenCourantRunner().resolve_executable(stand_in) == stand_in


_DIGEST = "sha256:" + "0123456789abcdef" * 4


@_POSIX
@pytest.mark.parametrize(
    ("image", "valid"),
    [
        ("alpine", True),
        ("lab/open_courant:2026.1", True),
        ("localhost:5000/lab/oc", True),
        ("ghcr.io/opencourant/opencourant:latest", True),
        (f"alpine@{_DIGEST}", True),
        (f"registry.example.com:443/a/b__c-d:v1_x@{_DIGEST}", True),
        ("", False),
        (" ", False),
        ("--privileged", False),
        ("-v=/:/host", False),
        (" alpine", False),
        ("alpine ", False),
        ("alpine\n", False),
        ("alpine --privileged", False),
        ("al\tpine", False),
        ("al\x00pine", False),
        ("al\x7fpine", False),
        ("Alpine", False),
        ("alpine:", False),
        ("alpine:-x", False),
        ("alpine:" + "t" * 129, False),
        (f"alpine@sha512:{'0123456789abcdef' * 8}", True),
        ("alpine@sha256:abc", False),
        ("alpine@sha256:" + "a" * 32, False),
        ("alpine@sha256:" + "a" * 63, False),
        ("alpine@sha256:" + "a" * 65, False),
        ("alpine@sha256:" + "A" * 64, False),
        ("lab//oc", False),
        ("/oc", False),
        ("oc/", False),
        ("alpine;ls", False),
        ("$image", False),
    ],
)
def test_only_an_image_reference_reaches_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, image: str, valid: bool
) -> None:
    runner = OpenCourantRunner()
    _script(tmp_path / "bin" / "docker", ":")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    executable = f"docker:{image}"
    assert runner.resolve_executable(executable) == (executable if valid else None)
    if valid:
        assert image in runner.build_run_command(executable, tmp_path, "c01").command
    else:
        with pytest.raises(ValueError):
            runner.build_run_command(executable, tmp_path, "c01")


# --- the command --------------------------------------------------------------


@pytest.mark.parametrize("threads", [0, -1, True, 2.0, "4", None])
def test_the_threads_are_a_whole_number_from_one(threads: Any) -> None:
    with pytest.raises(ValueError):
        OpenCourantRunner(threads=threads)


@pytest.mark.parametrize(
    ("starter", "engine"),
    [
        ("starter", "engine"),
        ("./starter", "./engine"),
        ("/opt/oc/starter_linux64_gf", "/opt/oc/engine_linux64_gf"),
        ("/opt/oc/starter_linux64_gf_sp", "/opt/oc/engine_linux64_gf_sp"),
        ("/opt/starter/starter_linuxa64_gf", "/opt/starter/engine_linuxa64_gf"),
    ],
)
def test_a_native_run_pairs_the_starter_with_the_engine_of_its_build(
    tmp_path: Path, starter: str, engine: str
) -> None:
    runner = OpenCourantRunner()
    spec = runner.build_run_command(starter, tmp_path, "c01")
    assert spec.command[:2] == ("sh", "-c")
    job = ("opencourant", starter, engine, "c01", "-nt", "1")
    assert spec.command[3:] == job
    assert (spec.cwd, spec.cleanup_commands) == (tmp_path, ())
    # ``run`` ends a native job with a signal.
    for launched in (None, spec):
        assert (
            runner.build_terminate_command(starter, tmp_path, "c01", launched=launched)
            == ()
        )


@pytest.mark.parametrize("executable", ["starter", f"docker:{_IMAGE}"])
@pytest.mark.parametrize(
    ("solver_args", "options"),
    [
        ((), ("-nt", "4")),
        (("-notrap",), ("-notrap", "-nt", "4")),
        (("-nt", "2"), ("-nt", "2")),
        (("-nthread", "2"), ("-nthread", "2")),
        (("-NT", "8"), ("-NT", "8")),
        (("-NThread", "8"), ("-NThread", "8")),
        (("--nt", "2"), ("--nt", "2")),
        (("--NTHREAD", "2"), ("--NTHREAD", "2")),
        # The starter refuses this form, so it does not set the threads.
        (("-nt=2",), ("-nt=2", "-nt", "4")),
        (("-ntx", "2"), ("-ntx", "2", "-nt", "4")),
    ],
)
def test_the_solver_arguments_may_set_the_threads(
    tmp_path: Path,
    executable: str,
    solver_args: tuple[str, ...],
    options: tuple[str, ...],
) -> None:
    command = (
        OpenCourantRunner(threads=4)
        .build_run_command(executable, tmp_path, "c01", solver_args=solver_args)
        .command
    )
    assert command[command.index("c01") + 1 :] == options


def test_a_container_run_mounts_the_case_and_is_stopped_then_removed_by_name(
    tmp_path: Path,
) -> None:
    runner = OpenCourantRunner()
    executable = f"docker:{_IMAGE}"
    spec = runner.build_run_command(executable, tmp_path, "c01", attempt=2)
    command = list(spec.command)
    assert command[:4] == ["docker", "run", "--rm", "--init"]
    assert command[command.index("-v") + 1] == f"{tmp_path.resolve()}:/work"
    assert command[command.index("-w") + 1] == "/work"
    if sys.platform != "win32":
        assert command[command.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    inside = command[command.index(_IMAGE) + 1 :]
    assert inside[:2] == ["sh", "-c"]
    assert inside[3:] == ["opencourant", "starter", "engine", "c01", "-nt", "1"]
    name = command[command.index("--name") + 1]
    assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]+", name) and "c01" in name
    assert spec.cleanup_commands == (("docker", "rm", "-f", name),)
    stop = runner.build_terminate_command(executable, tmp_path, "c01", launched=spec)
    assert stop == (LaunchSpec(("docker", "stop", name), cwd=tmp_path),)


def test_a_container_that_is_not_handed_over_is_the_first_attempts(
    tmp_path: Path,
) -> None:
    runner = OpenCourantRunner()
    first = runner.build_run_command(f"docker:{_IMAGE}", tmp_path, "c01")
    (stop,) = runner.build_terminate_command(f"docker:{_IMAGE}", tmp_path, "c01")
    name = first.command[first.command.index("--name") + 1]
    assert stop.command == ("docker", "stop", name)


def test_every_sweep_and_attempt_gets_its_own_container(tmp_path: Path) -> None:
    runner = OpenCourantRunner()
    removals = {
        runner.build_run_command(
            f"docker:{_IMAGE}", tmp_path / sweep / "c01", "c01", attempt=attempt
        ).cleanup_commands
        for sweep in ("a", "b")
        for attempt in (1, 2)
    }
    assert len(removals) == 4


def test_a_stand_in_gets_the_deck_after_its_own_arguments(tmp_path: Path) -> None:
    runner = OpenCourantRunner()
    spec = runner.build_run_command(
        "/usr/bin/python", tmp_path, "c01", solver_args=("fake.py", "--fast")
    )
    assert spec == LaunchSpec(
        ("/usr/bin/python", "fake.py", "--fast", "-i", "c01_0000.rad"), cwd=tmp_path
    )


@pytest.mark.parametrize("executable", ["starter", f"docker:{_IMAGE}", "python"])
def test_building_a_command_touches_no_file(tmp_path: Path, executable: str) -> None:
    runner = OpenCourantRunner()
    runner.build_run_command(executable, tmp_path, "c01")
    runner.build_run_command(executable, tmp_path / "absent", "c01")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("executable", "stand_in"),
    [
        ("starter", False),
        ("/opt/oc/starter_linux64_gf_sp", False),
        (f"docker:{_IMAGE}", False),
        ("docker:opencourant", False),
        ("python", True),
        ("/tmp/fake_solver.sh", True),
        ("/tmp/fake_starter", True),
        ("/tmp/starter_fake.sh", True),
        ("/tmp/starterfake", True),
        ("sh", True),
    ],
)
def test_a_script_in_the_solvers_place_is_told_apart(
    tmp_path: Path, executable: str, stand_in: bool
) -> None:
    runner = OpenCourantRunner()
    command = runner.build_run_command(
        executable, tmp_path, "c01", solver_args=("fake.py",)
    ).command
    assert runner.is_stand_in_command(command) is stand_in
    # A run's record keeps a list, with the first word's folder left out.
    assert runner.is_stand_in_command([Path(command[0]).name, *command[1:]]) is stand_in


@pytest.mark.parametrize(
    ("command", "stand_in"),
    [
        ([], False),  # a record that kept no command
        (["starter_linux64_gf", "-i", "c01_0000.rad"], False),
        (["starter_win64.exe", "-i", "c01_0000.rad"], False),
        (["docker.exe", "run", "--rm", _IMAGE], False),
        (["Docker.EXE", "run", "--rm", _IMAGE], False),
        (["dockerfake", "run"], True),
        (["docker.sh", "run"], True),
        (["/tmp/starter_fake.sh"], True),
        (["sh", "-c", ":", "opencourant"], True),
        (["sh", "-c", ":", "opencourant", "/tmp/fake.sh", "engine"], True),
        (["sh", "-c", ":", "opencourant", "/tmp/starter_fake.sh", "engine"], True),
        (["sh", "-c", ":", "other", "starter", "engine"], True),
        (["sh", "fake.sh", ":", "opencourant", "starter", "engine"], True),
        (["sh", "-c", ":", "opencourant", "/opt/oc/starter", "engine"], False),
    ],
)
def test_a_recorded_command_is_told_apart(command: list[str], stand_in: bool) -> None:
    assert OpenCourantRunner().is_stand_in_command(command) is stand_in


# --- the launched script ------------------------------------------------------


@_POSIX
def test_a_run_cuts_the_engine_deck_then_starts_both_programs(tmp_path: Path) -> None:
    starter = _script(tmp_path / "bin" / "starter_test", _NOTE)
    _script(tmp_path / "bin" / "engine_test", _NOTE)
    case_dir = _case(tmp_path, join_decks(_STARTER_DECK, _ENGINE_DECK))
    spec = OpenCourantRunner(threads=3).build_run_command(str(starter), case_dir, "c01")
    done = _launch(spec.command, spec.cwd)
    assert done.returncode == 0, done.stderr
    assert (case_dir / "c01_0001.rad").read_text() == _ENGINE_DECK
    assert (case_dir / "c01_0000.rad").read_text() == _STARTER_DECK + _ENGINE_DECK
    assert (case_dir / "calls.txt").read_text().splitlines() == [
        "starter_test -i c01_0000.rad -nt 3 c01_0001.rad",
        "engine_test -i c01_0001.rad -nt 3 c01_0001.rad",
    ]


@_POSIX
@pytest.mark.parametrize("variable", ["OPENCOURANT_PATH", "OPENRADIOSS_PATH"])
def test_a_container_finds_the_programs_in_the_install_folder(
    tmp_path: Path, variable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("OPENCOURANT_PATH", "OPENRADIOSS_PATH"):
        monkeypatch.delenv(name, raising=False)
    for name in ("starter", "engine"):
        _script(tmp_path / "oc" / "exec" / name, _NOTE)
    case_dir = _case(tmp_path, join_decks(_STARTER_DECK, _ENGINE_DECK))
    command = (
        OpenCourantRunner()
        .build_run_command(f"docker:{_IMAGE}", case_dir, "c01")
        .command
    )
    inside = command[command.index(_IMAGE) + 1 :]
    environment = {variable: str(tmp_path / "oc"), "PATH": "/usr/bin:/bin"}
    done = _launch(inside, case_dir, **environment)
    assert done.returncode == 0, done.stderr
    calls = (case_dir / "calls.txt").read_text().splitlines()
    assert [call.split()[0] for call in calls] == ["starter", "engine"]


@_POSIX
def test_a_failed_starter_is_the_runs_result(tmp_path: Path) -> None:
    starter = _script(tmp_path / "bin" / "starter_test", f"{_NOTE}\nexit 7")
    _script(tmp_path / "bin" / "engine_test", _NOTE)
    case_dir = _case(tmp_path, join_decks(_STARTER_DECK, _ENGINE_DECK))
    spec = OpenCourantRunner().build_run_command(str(starter), case_dir, "c01")
    assert _launch(spec.command, spec.cwd).returncode == 7
    assert "engine_test" not in (case_dir / "calls.txt").read_text()


@_POSIX
@pytest.mark.parametrize(
    "deck",
    [
        _STARTER_DECK,
        _STARTER_DECK + _ENGINE_DECK + _ENGINE_DECK,
        _STARTER_DECK + " " + _ENGINE_DECK,  # the header does not start its line
    ],
)
def test_a_deck_without_exactly_one_engine_deck_starts_nothing(
    tmp_path: Path, deck: str
) -> None:
    starter = _script(tmp_path / "bin" / "starter_test", _NOTE)
    _script(tmp_path / "bin" / "engine_test", _NOTE)
    case_dir = _case(tmp_path, deck)
    spec = OpenCourantRunner().build_run_command(str(starter), case_dir, "c01")
    done = _launch(spec.command, spec.cwd)
    assert done.returncode == 2
    assert "c01_0000.rad holds no engine deck or more than one" in done.stderr
    # Neither program ran, and no engine deck, empty or not, was left behind.
    assert [path.name for path in case_dir.iterdir()] == ["c01_0000.rad"]


@_POSIX
def test_an_engine_deck_that_cannot_be_cut_is_not_left_behind(tmp_path: Path) -> None:
    starter = _script(tmp_path / "bin" / "starter_test", _NOTE)
    _script(tmp_path / "bin" / "engine_test", _NOTE)
    _script(tmp_path / "broken" / "sed", "exit 4")
    case_dir = _case(tmp_path, join_decks(_STARTER_DECK, _ENGINE_DECK))
    spec = OpenCourantRunner().build_run_command(str(starter), case_dir, "c01")
    path = f"{tmp_path / 'broken'}{os.pathsep}{os.environ['PATH']}"
    assert _launch(spec.command, spec.cwd, PATH=path).returncode == 2
    assert [path.name for path in case_dir.iterdir()] == ["c01_0000.rad"]


@_POSIX
def test_a_deck_name_is_never_read_as_an_option(tmp_path: Path) -> None:
    starter = _script(tmp_path / "bin" / "starter_test", ":")
    _script(tmp_path / "bin" / "engine_test", ":")
    (tmp_path / "-e_0000.rad").write_text(join_decks(_STARTER_DECK, _ENGINE_DECK))
    spec = OpenCourantRunner().build_run_command(str(starter), tmp_path, "-e")
    done = _launch(spec.command, spec.cwd)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "-e_0001.rad").read_text() == _ENGINE_DECK
