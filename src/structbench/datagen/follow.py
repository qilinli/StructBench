"""Follow a running sweep: export and convert finished cases while it proceeds.

    structbench-datagen follow --sweep <work-root>/<name>
        [--solver ID] [--solver-exe EXE] [--interval 60] [--once]
        [--split NAME ...]

Each round hands the cases whose run completed and that have no export to the
solver's exporter (one call), then converts every case that can be converted
and has no canonical file. A solver without an exporter is converted directly.
It stops after one round with ``--once``, and otherwise when the runner's lock
was already gone as the round began and nothing is left to export or convert --
or when the runner is gone and the exporter made no progress, so a broken
exporter cannot keep it spinning. Exit codes: 0 clean, 1 an export or a
conversion failed, 2 the sweep's solver is not established, 3 no solver
executable (ADR-0071).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from structbench.core import Solver, SolverRegistry
from structbench.datagen._options import (
    StageStop,
    add_executable_options,
    add_solver_option,
    solver_executable,
    sweep_solver,
)
from structbench.datagen._wiring import default_registry
from structbench.datagen.convert import convert_sweep, to_convert
from structbench.datagen.run import LOCK_NAME


@dataclass
class FollowReport:
    rounds: int = 0
    exported: list[str] = field(default_factory=list)  # ids handed to the exporter
    converted: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # case id, or "export"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def to_export(
    sweep: Path, solver: Solver, splits: Sequence[str] | None = None
) -> list[str]:
    """Cases whose run completed and that ``solver``'s exporter has yet to export."""
    if solver.exporter is None:
        return []
    out = []
    for case_dir in sorted(p for p in sweep.iterdir() if (p / "run.json").is_file()):
        if solver.exporter.is_exported(case_dir):
            continue
        if _load(case_dir / "run.json").get("status") != "completed":
            continue
        if splits and _load(case_dir / "provenance.json").get("split") not in splits:
            continue
        out.append(case_dir.name)
    return out


def follow(
    sweep: Path,
    solver: Solver,
    executable: str | None,
    *,
    interval: float = 60.0,
    once: bool = False,
    splits: Sequence[str] | None = None,
    exporter_args: Sequence[str] | None = None,
    echo: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> FollowReport:
    """Export and convert in rounds until the runner is gone; see the module.

    ``executable`` runs the exporter; ``None`` only for a solver without one.
    """
    report = FollowReport()
    lock = sweep / LOCK_NAME
    exporter = solver.exporter
    if exporter is not None and executable is None:
        raise ValueError(f"solver {solver.name!r} needs an executable to export")
    while True:
        # Before the round's work: a case that completes after this is left to
        # the next round, never dropped because the lock went meanwhile.
        runner_gone = not lock.exists()
        report.rounds += 1
        pending = to_export(sweep, solver, splits)
        exported_ok = True
        if exporter is not None and executable is not None and pending:
            rc = exporter.export_cases(
                sweep, executable, cases=pending, exporter_args=exporter_args
            )
            if rc == 0:
                report.exported += pending
            else:
                exported_ok = False
                report.failed["export"] = (
                    f"round {report.rounds}: the exporter returned {rc}"
                )
        conversion = convert_sweep(sweep, solver, splits=splits)
        report.converted += conversion.written
        report.failed.update(conversion.failed)
        echo(
            f"round {report.rounds}: exported {len(pending) if exported_ok else 0}, "
            f"converted {len(conversion.written)}, failed {len(conversion.failed)}"
        )
        if once:
            return report
        if runner_gone:
            unexported = to_export(sweep, solver, splits)
            unconverted = [
                case_dir.name
                for case_dir in to_convert(sweep, solver, splits=splits)
                if case_dir.name not in report.failed
            ]
            if not unexported and not unconverted:
                return report
            if not unconverted and (not exported_ok or unexported == pending):
                echo(
                    f"the runner is gone and {len(unexported)} case(s) stay "
                    "unexported; stopping"
                )
                return report
        sleep(interval)


def main(
    argv: list[str] | None = None, *, registry: SolverRegistry | None = None
) -> int:
    parser = argparse.ArgumentParser(
        prog="structbench-datagen follow", description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("--sweep", type=Path, required=True)
    add_solver_option(parser)
    add_executable_options(parser)
    parser.add_argument("--interval", type=float, default=60.0, help="seconds")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--split", action="append")
    parser.add_argument(
        "--exporter-args",
        nargs="*",
        default=None,
        help="arguments that replace the exporter's own on its command line, so "
        "that a stand-in script can take its place (the tests, and the guide's "
        "walkthrough)",
    )
    args = parser.parse_args(argv)
    try:
        solver = sweep_solver(
            args, default_registry() if registry is None else registry, "follow"
        )
        exe = None if solver.exporter is None else solver_executable(args, solver)
    except StageStop as stop:
        print(stop, file=sys.stderr)
        return stop.code
    report = follow(
        args.sweep,
        solver,
        exe,
        interval=args.interval,
        once=args.once,
        splits=args.split,
        exporter_args=args.exporter_args,
    )
    for name, reason in sorted(report.failed.items()):
        print(f"  {name}: {reason}")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())
