"""Run a sweep's decks, N at a time, and record each run.

    structbench-datagen run --sweep <work-root>/<name>
        [--split NAME ...] [--cases ID ...] [--limit N] [--workers 6]
        [--timeout S] [--retry-failed] [--solver ID] [--solver-exe EXE]
        [--dry-run] [--min-free-gb GB] [--solver-args ARG ...]

Solver-generic: it knows only the case-folder layout the generator writes. The
solver the sweep's records name supplies the command lines, and this module owns
the processes: it starts them, times them out and stops them (ADR-0082). A case
is done once its ``run.json`` exists; nothing is deleted -- an interrupted or
retried attempt moves to ``attempts/<n>/``. Status comes from the solver's own
run-evidence reader, the one ``verify`` uses, so "did it finish" has one answer
everywhere (ADR-0069).

The budget (ADR-0071): before each launch the free space is compared with the
margin (``--min-free-gb``, or the preflight stamp's); below it nothing more is
launched, running jobs finish and are recorded, held cases stay pending, and
the exit code is 3. When a stamp exists, its estimate of the chosen cases'
time and disk is printed before the first launch. Exit codes: 0 clean, 1 a
job did not complete, 2 refused, 3 stopped by the environment.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from structbench.core import LaunchSpec, Solver, SolverRegistry
from structbench.core.io import unit_factors
from structbench.core.solver import JobRunner, RunEvidenceReader
from structbench.datagen._options import (
    StageStop,
    add_executable_options,
    add_solver_option,
    solver_executable,
    sweep_solver,
)
from structbench.datagen._wiring import default_registry
from structbench.datagen.generate import read_stamp

LOCK_NAME = ".runner.lock"
_KEEP = {"provenance.json", "attempts"}
#: A job held back because the free space fell below the margin: no
#: ``run.json``, no log row; the case stays pending.
NOT_LAUNCHED = "not_launched"
#: How long the solver's own terminate command may take, and how long a job that
#: was asked to end has before it is killed [s].
_TERMINATE_TIMEOUT_S = 60.0
_GRACE_S = 5.0
#: How long to wait before a cleanup command that failed is tried once more [s].
_CLEANUP_RETRY_S = 0.5


@dataclass(frozen=True)
class JobResult:
    case_id: str
    status: str
    wall_s: float
    return_code: int | None


@dataclass(frozen=True)
class _Job:
    """A launched process, and what it was launched with."""

    process: subprocess.Popen[bytes]
    spec: LaunchSpec


@dataclass
class _Control:
    """Shared between the result loop and the workers, so a stop reaches both.

    ``guard`` makes "is the sweep stopping?" and "register my process" one step,
    so no job can launch after the loop has decided to stop.
    """

    running: dict[str, _Job] = field(default_factory=dict)
    stopping: threading.Event = field(default_factory=threading.Event)
    #: Set when the disk margin is breached: no more launches, running jobs
    #: finish normally (unlike ``stopping``, which kills them).
    halted: threading.Event = field(default_factory=threading.Event)
    guard: threading.Lock = field(default_factory=threading.Lock)


def free_gb(path: Path) -> float:
    """Free space on the volume holding ``path``, in GB (1e9 bytes)."""
    return shutil.disk_usage(path).free / 1e9


def estimate_line(
    stamp: dict[str, Any], n_cases: int, workers: int, free: float
) -> str:
    """One line: what the preflight's pilots say the chosen cases will cost."""
    budget = stamp.get("budget") or {}
    wall, per_case = budget.get("wall_s_median"), budget.get("bytes_per_case")
    margin = budget.get("min_free_gb")
    hours = (
        "?" if wall is None else f"{n_cases * float(wall) / max(workers, 1) / 3600:.1f}"
    )
    disk = "?" if per_case is None else f"{n_cases * float(per_case) / 1e9:.1f}"
    margin_text = "no margin" if margin is None else f"margin {float(margin):g} GB"
    return (
        f"estimate from the preflight: {n_cases} cases ~ {hours} h at {workers} "
        f"workers, ~ {disk} GB; free {free:.1f} GB ({margin_text})"
    )


def _cases(sweep: Path, solver: Solver) -> list[Path]:
    return sorted(
        p
        for p in sweep.iterdir()
        if p.is_dir() and (p / solver.deck_filename(p.name)).is_file()
    )


def case_state(case_dir: Path, solver: Solver) -> str:
    """``pending``, ``done``, ``failed`` or ``interrupted``, read from the folder."""
    run = case_dir / "run.json"
    if run.is_file():
        status = json.loads(run.read_text(encoding="utf-8"))["status"]
        if status == "stopped":  # the runner stopped it; not the job's failure
            return "interrupted"
        return "done" if status == "completed" else "failed"
    keep = _KEEP | {solver.deck_filename(case_dir.name)}
    launched = any(p.name not in keep for p in case_dir.iterdir())
    return "interrupted" if launched else "pending"


def _attempt(case_dir: Path) -> int:
    """The number of the attempt now in the folder, counting the ones moved away."""
    root = case_dir / "attempts"
    return 1 + (sum(1 for p in root.iterdir() if p.is_dir()) if root.is_dir() else 0)


def _move_attempt(case_dir: Path, solver: Solver) -> None:
    target = case_dir / "attempts" / str(_attempt(case_dir))
    target.mkdir(parents=True)
    keep = _KEEP | {solver.deck_filename(case_dir.name)}
    for item in list(case_dir.iterdir()):
        if item.name not in keep:
            shutil.move(str(item), str(target / item.name))


def _classify(
    case_dir: Path, units: str, reader: RunEvidenceReader
) -> tuple[str, dict[str, Any]]:
    evidence = reader.read_run_evidence(
        case_dir, source_units=units, include_ledger=False
    )
    records = evidence.termination or ()
    if any(r.status == "error" for r in records):
        status = "error"
    elif records and all(r.status == "normal" for r in records):
        status = "completed"
    else:
        status = "unrecognised"
    return status, {
        "solver_version": evidence.identity.version if evidence.identity else None,
        "n_errors": evidence.n_errors,
        "n_warnings": evidence.n_warnings,
        "termination": [r.status for r in records],
        "unparsable": sorted(evidence.unparsable),
    }


def _environment(spec: LaunchSpec) -> dict[str, str]:
    return {**os.environ, **dict(spec.env)}


def _quiet_run(command: Sequence[str], cwd: Path, env: Mapping[str, str]) -> bool:
    """Whether a terminate or cleanup command ended cleanly; it never raises."""
    try:
        done = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            timeout=_TERMINATE_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def _end_process(process: subprocess.Popen[bytes]) -> None:
    """End the launched process and everything it started, then reap it."""
    if sys.platform == "win32":
        if process.poll() is None:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True
            )
        process.wait()
        return

    def signal_group(number: int) -> None:
        # The job leads its own session, so its process id names the group. A
        # group with nobody left raises, as PermissionError on macOS.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, number)

    signal_group(signal.SIGTERM)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=_GRACE_S)
    signal_group(signal.SIGKILL)
    process.wait()


def _stop(job: _Job, runner: JobRunner, executable: str, case_dir: Path) -> None:
    """Stop one job: the solver's own command, then its processes, then cleanup.

    The cleanup commands come last because they remove what the launch left (a
    container, say), which must not be in use. One may run before the thing it
    removes exists, so a command that fails is tried once more.
    """
    try:
        for spec in runner.build_terminate_command(
            executable, case_dir, case_dir.name, launched=job.spec
        ):
            _quiet_run(spec.command, spec.cwd, _environment(spec))
    finally:
        _end_process(job.process)
    env = _environment(job.spec)
    failed = [
        command
        for command in job.spec.cleanup_commands
        if not _quiet_run(command, job.spec.cwd, env)
    ]
    if failed:
        time.sleep(_CLEANUP_RETRY_S)
        for command in failed:
            _quiet_run(command, job.spec.cwd, env)


def _run_one(
    case_dir: Path,
    solver: Solver,
    executable: str,
    solver_args: Sequence[str],
    timeout: float | None,
    control: _Control,
    min_free_gb: float | None = None,
) -> JobResult:
    runner, reader = solver.runner, solver.evidence_reader
    assert runner is not None and reader is not None  # run_sweep checked the solver
    case_id = case_dir.name
    provenance = json.loads((case_dir / "provenance.json").read_text(encoding="utf-8"))
    spec = runner.build_run_command(
        executable,
        case_dir,
        case_id,
        solver_args=solver_args,
        attempt=_attempt(case_dir),
    )
    start, t0 = datetime.now(UTC), time.monotonic()
    return_code: int | None = None
    facts: dict[str, Any] = {}
    try:
        with control.guard:
            if control.stopping.is_set():  # the sweep stopped before this job
                return JobResult(case_id, "stopped", 0.0, None)
            if (
                not control.halted.is_set()
                and min_free_gb is not None
                and free_gb(case_dir) < min_free_gb
            ):
                control.halted.set()
            if control.halted.is_set():
                return JobResult(case_id, NOT_LAUNCHED, 0.0, None)
            # The job holds its own copy of the log's handle. This one closes
            # here, so the log is complete on disk before anything reads it.
            with (case_dir / "runner.log").open("wb") as log:
                process = subprocess.Popen(
                    spec.command,
                    cwd=spec.cwd,
                    env=_environment(spec),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=sys.platform != "win32",
                )
            job = _Job(process, spec)
            control.running[case_id] = job
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop(job, runner, executable, case_dir)
            status = "timeout"
        else:
            if control.stopping.is_set():
                status = "stopped"
            else:
                try:
                    status, facts = _classify(case_dir, provenance["units"], reader)
                except Exception as exc:  # never lose the record of a real run
                    status = "unrecognised"
                    facts = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            control.running.pop(case_id, None)
    except OSError as exc:
        status, facts = "launch_error", {"error": type(exc).__name__}
    wall = time.monotonic() - t0
    record: dict[str, Any] = {
        "case_id": case_id,
        "command": [Path(spec.command[0]).name, *spec.command[1:]],
        "stand_in": runner.is_stand_in_command(spec.command),
        "start_utc": start.isoformat(timespec="seconds"),
        "end_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "wall_s": round(wall, 1),
        "return_code": return_code,
        "status": status,
        "solver": solver.name,
        "solver_version": None,
        **facts,
    }
    if solver.name == "abaqus":  # its name before 0.6, for older readers
        record["abaqus_version"] = record["solver_version"]
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    (case_dir / "run.json").write_bytes(text.encode("utf-8"))  # LF everywhere
    return JobResult(case_id, status, wall, return_code)


def _append_log(sweep: Path, result: JobResult) -> None:
    path = sweep / "run_log.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(
                ["case_id", "status", "wall_s", "return_code", "logged_utc"]
            )
        writer.writerow(
            [
                result.case_id,
                result.status,
                round(result.wall_s, 1),
                result.return_code,
                datetime.now(UTC).isoformat(timespec="seconds"),
            ]
        )


def run_sweep(
    sweep: Path,
    solver: Solver,
    executable: str,
    *,
    solver_args: Sequence[str] = (),
    cases: list[str] | None = None,
    splits: list[str] | None = None,
    limit: int | None = None,
    workers: int = 6,
    timeout: float | None = None,
    retry_failed: bool = False,
    dry_run: bool = False,
    min_free_gb: float | None = None,
    stamp: dict[str, Any] | None = None,
    echo: Callable[[str], None] = print,
) -> list[JobResult]:
    """Run the sweep's pending (and, on request, failed) cases with ``solver``.

    ``solver_args`` go between ``executable`` and what the solver puts after it.
    ``min_free_gb`` is the disk margin checked before each launch; below it
    the remaining jobs come back ``not_launched`` and stay pending. ``stamp``
    is the preflight stamp whose budget is printed as an estimate.
    """
    runner = solver.runner
    if runner is None or solver.evidence_reader is None:
        raise ValueError(f"solver {solver.name!r} cannot be run and read back")
    refusal = runner.validate_work_dir(sweep)
    if refusal is not None:
        raise ValueError(refusal)
    chosen: list[tuple[Path, str]] = []
    for case_dir in _cases(sweep, solver):
        if cases and case_dir.name not in cases:
            continue
        if splits:
            prov = json.loads(
                (case_dir / "provenance.json").read_text(encoding="utf-8")
            )
            if prov["split"] not in splits:
                continue
        state = case_state(case_dir, solver)
        if state == "done" or (state == "failed" and not retry_failed):
            continue
        chosen.append((case_dir, state))
    chosen = chosen[:limit] if limit else chosen
    for case_dir, _ in chosen:  # a bad unit label must fail here, not after a solve
        prov = json.loads((case_dir / "provenance.json").read_text(encoding="utf-8"))
        try:
            unit_factors(prov["units"])
        except ValueError as exc:
            raise ValueError(f"{case_dir.name}: {exc}") from None
    if stamp is not None:
        echo(estimate_line(stamp, len(chosen), workers, free_gb(sweep)))
    if dry_run:
        for case_dir, state in chosen:
            echo(f"{case_dir.name} {state}")
        return []
    lock = sweep / LOCK_NAME
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            f"{LOCK_NAME} exists: another runner holds this sweep, or one crashed. "
            "Check, then delete it."
        ) from None
    with os.fdopen(fd, "w") as fh:
        fh.write(str(os.getpid()))
    results: list[JobResult] = []
    control = _Control()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for case_dir, state in chosen:
            if state in ("interrupted", "failed"):
                _move_attempt(case_dir, solver)
        futures = [
            pool.submit(
                _run_one,
                case_dir,
                solver,
                executable,
                solver_args,
                timeout,
                control,
                min_free_gb,
            )
            for case_dir, _ in chosen
        ]
        announced = False
        for k, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            if result.status == NOT_LAUNCHED:
                if not announced:
                    echo(
                        f"free space below {min_free_gb} GB: launching nothing "
                        "more; running jobs finish"
                    )
                    announced = True
                continue
            _append_log(sweep, result)  # only this thread writes the log
            progress = f"[{k}/{len(chosen)}] {result.case_id}"
            echo(f"{progress} {result.status} {result.wall_s:.0f} s")
    except BaseException:
        # Ctrl+C or any failure here: launch nothing more, stop what runs.
        with control.guard:
            control.stopping.set()
            running = list(control.running.items())
        pool.shutdown(wait=False, cancel_futures=True)
        # Together: a solver's terminate command may take its whole minute.
        with ThreadPoolExecutor(max_workers=max(1, len(running))) as stoppers:
            for case_id, job in running:
                stoppers.submit(_stop, job, runner, executable, sweep / case_id)
        raise
    finally:
        pool.shutdown(wait=True)  # the lock outlives every worker
        lock.unlink(missing_ok=True)
    return results


def _summarise(results: list[JobResult]) -> None:
    counts = Counter(r.status for r in results)
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    ran = [r for r in results if r.status != NOT_LAUNCHED]
    for r in sorted(ran, key=lambda r: -r.wall_s)[:3]:
        print(f"slowest: {r.case_id} {r.wall_s:.0f} s")
    for r in ran:
        if r.status != "completed":
            print(f"FAILED: {r.case_id} {r.status}")
    held = counts.get(NOT_LAUNCHED, 0)
    if held:
        print(
            f"not launched: {held} case{'s' if held != 1 else ''} stay pending "
            "(free space below the margin)"
        )


def main(
    argv: list[str] | None = None, *, registry: SolverRegistry | None = None
) -> int:
    parser = argparse.ArgumentParser(
        prog="structbench-datagen run", description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--split", action="append")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--retry-failed", action="store_true")
    add_solver_option(parser)
    add_executable_options(parser)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--min-free-gb",
        type=float,
        help="launch nothing more below this free space (default: the preflight "
        "stamp's margin, when the sweep has one)",
    )
    parser.add_argument(
        "--solver-args",
        nargs="*",
        default=None,
        help="arguments placed after the executable on the solver's command "
        "line, so that a stand-in script can take the solver's place "
        "(--solver-exe python --solver-args <script>): the tests, and the guide's "
        "walkthrough without a licence. Its output is synthetic.",
    )
    args = parser.parse_args(argv)
    try:
        solver = sweep_solver(
            args, default_registry() if registry is None else registry, "run"
        )
        exe = solver_executable(args, solver)
    except StageStop as stop:
        print(stop, file=sys.stderr)
        return stop.code
    stamp = read_stamp(args.sweep)
    min_free = args.min_free_gb
    if min_free is None and stamp is not None:
        margin = (stamp.get("budget") or {}).get("min_free_gb")
        min_free = None if margin is None else float(margin)
    try:
        results = run_sweep(
            args.sweep,
            solver,
            exe,
            solver_args=args.solver_args or (),
            cases=args.cases,
            splits=args.split,
            limit=args.limit,
            workers=args.workers,
            timeout=args.timeout,
            retry_failed=args.retry_failed,
            dry_run=args.dry_run,
            min_free_gb=min_free,
            stamp=stamp,
        )
    except (RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    _summarise(results)
    if any(r.status == NOT_LAUNCHED for r in results):
        return 3
    return 1 if any(r.status != "completed" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
