"""Export a sweep's results from its solver's own database.

    structbench-datagen export --sweep <work-root>/<name>
        [--cases ID ...] [--solver ID] [--solver-exe EXE]

Only for a solver whose results StructBench cannot read as they are: Abaqus's
``.odb`` opens only under Abaqus's own Python, so its exporter runs there and
writes ``<id>.npz`` (ADR-0069). A solver without an exporter is read directly,
and this stage says so and does nothing. ``preflight`` and ``follow`` call the
solver's exporter themselves.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from structbench.core import SolverRegistry
from structbench.datagen._options import (
    StageStop,
    add_executable_options,
    add_solver_option,
    solver_executable,
    sweep_solver,
)
from structbench.datagen._wiring import default_registry


def main(
    argv: list[str] | None = None, *, registry: SolverRegistry | None = None
) -> int:
    parser = argparse.ArgumentParser(
        prog="structbench-datagen export", description=(__doc__ or "").splitlines()[0]
    )
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--cases", nargs="+")
    add_solver_option(parser)
    add_executable_options(parser)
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
            args, default_registry() if registry is None else registry, "export"
        )
        if solver.exporter is None:
            print(f"{solver.display_name} results are read directly; nothing to export")
            return 0
        exe = solver_executable(args, solver)
    except StageStop as stop:
        print(stop, file=sys.stderr)
        return stop.code
    return solver.exporter.export_cases(
        args.sweep, exe, cases=args.cases, exporter_args=args.exporter_args
    )


if __name__ == "__main__":
    sys.exit(main())
