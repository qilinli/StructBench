"""The stages on a solver read directly: no exporter, no conformance run of its own.

The toy solver is a script that python runs, so the whole path from ``generate`` to
``archive`` is exercised with nothing of Abaqus in it.
"""

import hashlib
import json
import os
import sys
import time
from dataclasses import replace

import pytest
from _datagen_fixtures import (
    ABAQUS,
    PYTHON,
    TOY,
    TOY_ADMITTED,
    TOY_TOML,
    ToyChecker,
    ToyEvidenceReader,
    ToyRunner,
    commit_definition,
    write_definition,
    write_toy_case,
    write_toy_script,
)
from test_preflight_e2e import FAKE, _dataset

pytest.importorskip("scipy")

from structbench.core import ConformanceProbeResult, SolverRegistry  # noqa: E402
from structbench.core.io import load_run_evidence, read_case  # noqa: E402
from structbench.datagen import (  # noqa: E402
    archive,
    collect,
    convert,
    definition,
    export,
    follow,
    generate,
    preflight,
    verify,
)
from structbench.datagen import run as run_jobs  # noqa: E402

REGISTRY = SolverRegistry([TOY])
ADMITTED = SolverRegistry([TOY_ADMITTED])


@pytest.fixture
def script(tmp_path):
    return write_toy_script(tmp_path)


def _run(sweep, script, *, solver=TOY, **options):
    options.setdefault("echo", lambda line: None)
    return run_jobs.run_sweep(
        sweep, solver, PYTHON, solver_args=[script], workers=2, **options
    )


def _record(case):
    return json.loads((case / "run.json").read_text(encoding="utf-8"))


# --- run ------------------------------------------------------------------------


def test_the_run_record_names_the_solver_and_the_stand_in(tmp_path, script):
    case = write_toy_case(tmp_path / "sweep", "T-0")
    assert [r.status for r in _run(tmp_path / "sweep", script)] == ["completed"]
    record = _record(case)
    assert (record["solver"], record["solver_version"]) == ("toysolver", "1.0")
    assert record["stand_in"] is True and "abaqus_version" not in record
    # what the launch asked for reached the job
    assert "attempt 1" in (case / "runner.log").read_text(encoding="utf-8")


def test_a_failed_case_reruns_as_the_next_attempt(tmp_path, script):
    case = write_toy_case(tmp_path / "sweep", "T-fail")
    assert _run(tmp_path / "sweep", script)[0].status == "error"
    assert _run(tmp_path / "sweep", script, retry_failed=True)[0].status == "error"
    assert "attempt 2" in (case / "runner.log").read_text(encoding="utf-8")
    assert (case / "attempts" / "1" / "T-fail.raw").is_file()
    assert (case / "T-fail.toy").is_file()  # the deck stays


def _open_here(path):
    """Whether this process holds ``path`` open."""
    wanted = path.stat()
    for number in os.listdir("/dev/fd"):
        try:
            held = os.fstat(int(number))
        except OSError:  # the listing's own handle, already closed
            continue
        if (held.st_dev, held.st_ino) == (wanted.st_dev, wanted.st_ino):
            return True
    return False


@pytest.mark.skipif(sys.platform == "win32", reason="reads /dev/fd")
def test_the_log_is_closed_before_the_run_is_classified(tmp_path, script):
    """A solver may be judged on what it printed, so the log must be whole."""
    seen = {}

    class _Reader(ToyEvidenceReader):
        def read_run_evidence(self, case_dir, *, include_ledger=True, **options):
            log = case_dir / "runner.log"
            seen["open"] = _open_here(log)
            seen["ledger"] = include_ledger
            seen["text"] = log.read_text(encoding="utf-8")
            with log.open("rb"):
                seen["the check sees an open log"] = _open_here(log)
            return super().read_run_evidence(case_dir, **options)

    write_toy_case(tmp_path / "sweep", "T-0")
    solver = replace(TOY, evidence_reader=_Reader())
    assert _run(tmp_path / "sweep", script, solver=solver)[0].status == "completed"
    assert seen["the check sees an open log"] is True
    assert seen["open"] is False and seen["ledger"] is False
    assert seen["text"].endswith("TOY FINISHED\n")


#: Writes down whether the job is still there, then fails the first time.
_CLEANUP = """
import os, pathlib, sys
log = pathlib.Path("cleanup.log")
first = not log.exists()
with log.open("a") as out:
    try:
        os.kill(int(pathlib.Path("pid").read_text()), 0)
        out.write("alive\\n")
    except ProcessLookupError:
        out.write("gone\\n")
sys.exit(1 if first else 0)
"""
_HANG = """
import os, pathlib, time
pathlib.Path("pid").write_text(str(os.getpid()))
time.sleep(60)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process ids")
def test_a_timeout_ends_the_job_then_cleans_up_after_it(tmp_path):
    cleanup, hang = tmp_path / "cleanup.py", tmp_path / "hang.py"
    cleanup.write_text(_CLEANUP, encoding="utf-8")
    hang.write_text(_HANG, encoding="utf-8")
    case = write_toy_case(tmp_path / "sweep", "T-0")
    runner = ToyRunner(cleanup_commands=((PYTHON, str(cleanup)),))
    started = time.monotonic()
    (result,) = _run(
        tmp_path / "sweep", str(hang), solver=replace(TOY, runner=runner), timeout=3
    )
    assert result.status == _record(case)["status"] == "timeout"
    assert time.monotonic() - started < 30
    # after the job was gone, and once more because the first try failed
    assert (case / "cleanup.log").read_text().split() == ["gone", "gone"]


def test_a_job_that_ends_by_itself_is_not_cleaned_up(tmp_path, script):
    case = write_toy_case(tmp_path / "sweep", "T-0")
    runner = ToyRunner(cleanup_commands=((PYTHON, "-c", "open('cleaned', 'w')"),))
    _run(tmp_path / "sweep", script, solver=replace(TOY, runner=runner))
    assert _record(case)["status"] == "completed"
    assert not (case / "cleaned").exists()


# --- follow ---------------------------------------------------------------------


def test_follow_converts_without_an_executable(tmp_path, script, capsys):
    sweep = tmp_path / "sweep"
    write_toy_case(sweep, "T-0")
    _run(sweep, script)
    # "toysolver" is on no path: nothing is exported, so nothing looks for it
    assert follow.main(["--sweep", str(sweep), "--once"], registry=REGISTRY) == 0
    assert (sweep / "canonical" / "T-0.h5").is_file()
    assert "exported 0, converted 1" in capsys.readouterr().out


def test_a_case_that_ends_as_the_runner_leaves_is_converted(tmp_path, script):
    """The runner finishes its last case and goes after the round converted and
    before the round decides whether to stop: that case is still converted."""
    sweep = tmp_path / "sweep"
    write_toy_case(sweep, "T-0")
    _run(sweep, script)
    write_toy_case(sweep, "T-1")
    lock = sweep / run_jobs.LOCK_NAME
    lock.write_text("1")

    def the_runner_ends(line):
        if line.startswith("round 1:"):
            lock.unlink()
            _run(sweep, script)

    report = follow.follow(
        sweep, TOY, None, echo=the_runner_ends, sleep=lambda seconds: None
    )
    assert report.converted == ["T-0", "T-1"] and report.failed == {}
    assert report.rounds == 2


# --- the whole path, and pruning --------------------------------------------------


def _prepared(tmp_path, script, registry):
    """A sweep taken from ``generate`` to ``verify``, and its definition."""
    toml = f"{TOY_TOML}\n[retention]\ncases = []\n"
    dataset = write_definition(tmp_path / "ds", toml=toml)
    commit_definition(dataset)
    work, sweep = tmp_path / "work", tmp_path / "work" / "toy"
    argv = ["--dataset", str(dataset), "--work-root", str(work), "--split", "pilot"]
    assert generate.main(argv, registry=registry) == 0
    at = ["--sweep", str(sweep)]
    launch = ["--solver-exe", PYTHON, "--solver-args", script]
    assert run_jobs.main([*at, *launch], registry=registry) == 0
    assert export.main(at, registry=registry) == 0
    assert convert.main(at, registry=registry) == 0
    # the toy records no energy, so the instrument has findings: exit 1, not 2
    assert verify.main([*at, "--dataset", str(dataset)], registry=registry) == 1
    return dataset, sweep


def _archive(dataset, sweep, data, *extra, registry):
    argv = ["--sweep", str(sweep), "--dataset", str(dataset), "--data-root", str(data)]
    return archive.main([*argv, "--yes", "--prune-raw", *extra], registry=registry)


CASES = ("TOY-pilot-0000", "TOY-pilot-0001")


def test_every_stage_runs_on_the_toy_solver(tmp_path, script, capsys):
    dataset, sweep = _prepared(tmp_path, script, ADMITTED)
    case = read_case(sweep / "canonical" / f"{CASES[0]}.h5")
    assert case.metadata.dimension == 2 and case.metadata.dataset_id == "toy"
    record = sweep / CASES[0] / convert.RECEIPT_FILE
    receipt = json.loads(record.read_text(encoding="utf-8"))
    raw = (sweep / CASES[0] / f"{CASES[0]}.raw").read_bytes()
    h5 = (sweep / "canonical" / f"{CASES[0]}.h5").read_bytes()
    assert receipt == {
        "format": convert.RECEIPT_FORMAT,
        "source_hashes": {f"{CASES[0]}.raw": hashlib.sha256(raw).hexdigest()},
        "canonical_h5_sha256": hashlib.sha256(h5).hexdigest(),
    }
    out = tmp_path / "evidence.json"
    argv = ["--sweep", str(sweep), "--out", str(out)]
    assert collect.main(argv, registry=ADMITTED) == 0
    evidence = load_run_evidence(out.read_text(encoding="utf-8"))
    assert evidence[CASES[0]].identity.name == "toysolver"

    data = tmp_path / "data"
    assert _archive(dataset, sweep, data, registry=ADMITTED) == 0
    kept = data / "raw" / "toy" / "toysolver" / CASES[0]
    assert {p.name for p in kept.iterdir()} == {
        f"{CASES[0]}.toy",
        "provenance.json",
        "run.json",
        "runner.log",
        convert.RECEIPT_FILE,
    }
    assert not list(sweep.glob("*/*.raw"))  # vouched for, so given up
    assert (data / "canonical" / "toy" / f"{CASES[1]}.h5").is_file()


def test_an_experimental_solvers_raw_files_are_kept_unless_asked(
    tmp_path, script, capsys
):
    dataset, sweep = _prepared(tmp_path, script, REGISTRY)
    data = tmp_path / "data"
    assert _archive(dataset, sweep, data, registry=REGISTRY) == 1
    assert "ADR-0079" in capsys.readouterr().out
    assert len(list(sweep.glob("*/*.raw"))) == 2
    extra = "--allow-experimental-prune"
    assert _archive(dataset, sweep, data, extra, registry=REGISTRY) == 0
    assert not list(sweep.glob("*/*.raw"))


def test_a_raw_file_is_pruned_only_against_its_conversion_receipt(
    tmp_path, script, capsys
):
    dataset, sweep = _prepared(tmp_path, script, ADMITTED)
    # one raw file changed after it was converted; the other's receipt names
    # another canonical file than the one the archive holds
    (sweep / CASES[0] / f"{CASES[0]}.raw").write_text("{}", encoding="utf-8")
    path = sweep / CASES[1] / convert.RECEIPT_FILE
    receipt = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**receipt, "canonical_h5_sha256": "0" * 64}))
    assert _archive(dataset, sweep, tmp_path / "data", registry=ADMITTED) == 1
    out = capsys.readouterr().out
    assert f"refused {CASES[0]}: {CASES[0]}.raw: not the file" in out
    assert f"refused {CASES[1]}: {CASES[1]}.h5: its sha256 is not" in out
    assert len(list(sweep.glob("*/*.raw"))) == 2


# --- preflight ------------------------------------------------------------------


def test_the_preflight_plans_a_conformance_run_only_where_one_is_needed(tmp_path):
    ds = write_definition(tmp_path / "d", toml=TOY_TOML)
    defn = definition.load_definition(ds)
    assert not preflight.by_role(preflight.preflight_cases(defn, TOY), "conformance")
    apart = replace(TOY, conformance=ToyChecker(needs_separate_deck=True))
    (case,) = preflight.by_role(preflight.preflight_cases(defn, apart), "conformance")
    assert case.case_id == "TOY-pilot-0000-E"
    none = replace(TOY, conformance=None)
    assert not preflight.by_role(preflight.preflight_cases(defn, none), "conformance")


class _PilotChecker:
    """Abaqus's checker, on an ordinary run; keeps the folder it was given."""

    needs_separate_deck = False

    def __init__(self):
        self.given = []

    def check_conformance(self, case_dir, *, source_units):
        self.given.append(case_dir.name)
        return ABAQUS.conformance.check_conformance(case_dir, source_units=source_units)


def test_the_preflight_passes_with_no_exporter_and_no_run_of_its_own(tmp_path):
    """The fake Abaqus writes its export as it runs, so an Abaqus without an
    exporter is a solver whose results are read directly."""
    checker = _PilotChecker()
    direct = replace(ABAQUS, exporter=None, conformance=checker)
    ds, work = _dataset(tmp_path), tmp_path / "work"
    argv = ["--dataset", str(ds), "--work-root", str(work), "--solver-exe", PYTHON]
    argv += ["--workers", "2", "--solver-args", FAKE]
    assert preflight.main(argv, registry=SolverRegistry([direct])) == 0
    pre = work / "e2e" / "preflight"
    stamp = json.loads((pre / "stamp.json").read_text(encoding="utf-8"))
    assert stamp["passed"] is True and stamp["cases"]["conformance"] == []
    assert (stamp["solver"], stamp["solver_status"]) == ("abaqus", "admitted")
    assert stamp["steps"]["conformance"]["verdict"] == "pass"
    assert checker.given == ["ACX-pilot-0000-L2"]  # the first production pilot
    assert not (pre / "ACX-pilot-0000-E").exists()


def test_whatever_the_checker_found_wrong_fails_the_conformance_step():
    closed = ConformanceProbeResult("assessed", terms=("a",), identity_residual=0.0)
    assert preflight.step_conformance(closed, "t-mm-s").verdict == "pass"
    said = ("mass scaling is on", "the run did not end normally")
    for probe in (
        replace(closed, extra_failures=said),
        ConformanceProbeResult("not_assessable", "no ledger", extra_failures=said),
    ):
        step = preflight.step_conformance(probe, "t-mm-s")
        assert step.verdict == "fail" and said[0] in step.summary
        assert step.detail["extra_failures"] == list(said)
    silent = ConformanceProbeResult("assessed", terms=("a",))
    assert preflight.step_conformance(silent, "t-mm-s").verdict == "fail"
    nan = replace(closed, identity_residual=float("nan"))
    assert preflight.step_conformance(nan, "t-mm-s").verdict == "fail"


@pytest.mark.parametrize(
    "missing, said",
    [("conformance", "no conformance check"), ("input_reader", "cannot tell")],
)
def test_the_preflight_launches_nothing_it_could_not_judge(tmp_path, missing, said):
    """Such a solver's stamp could never pass, so no solver time is spent."""
    checked = replace(TOY, input_reader=ABAQUS.input_reader)
    ds = _dataset(tmp_path)
    toml = (ds / "dataset.toml").read_text(encoding="utf-8")
    assert 'solver = "abaqus"' in toml
    toml = toml.replace('solver = "abaqus"', 'solver = "toysolver"')
    (ds / "dataset.toml").write_bytes(toml.encode())
    commit_definition(ds, "on the toy solver")
    solver = replace(checked, **{missing: None})
    argv = ["--dataset", str(ds), "--work-root", str(tmp_path / "w")]
    argv += ["--solver-exe", PYTHON]
    assert preflight.main(argv, registry=SolverRegistry([solver])) == 1
    pre = tmp_path / "w" / "e2e" / "preflight"
    stamp = json.loads((pre / "stamp.json").read_text(encoding="utf-8"))
    step = stamp["steps"]["conformance"]
    assert step["verdict"] == "not_assessable" and said in step["summary"]
    assert stamp["solver_status"] == "experimental"
    assert not list(pre.glob("*/run.json"))


def test_the_preflight_takes_abaquss_flag_for_abaqus_only(tmp_path, capsys):
    ds = write_definition(tmp_path / "d", toml=TOY_TOML)
    argv = ["--dataset", str(ds), "--work-root", str(tmp_path / "w")]
    assert preflight.main([*argv, "--abaqus", PYTHON], registry=REGISTRY) == 2
    assert "use --solver-exe" in capsys.readouterr().err


def test_a_folder_another_solver_ran_is_refused(tmp_path, capsys):
    """A sweep has one solver, whichever stage is asked to add to it."""
    sweep = tmp_path / "sweep"
    write_toy_case(sweep, "T-0")
    argv = ["--sweep", str(sweep), "--abaqus", PYTHON]
    both = SolverRegistry([TOY, ABAQUS])
    assert run_jobs.main(argv, registry=both) == 2
    err = capsys.readouterr().err
    assert "more than one solver" in err and "'toysolver'" in err and "'abaqus'" in err
