"""The options that name a sweep's solver and its executable (ADR-0082).

The stages that are given only a sweep share them: the solver is the one the
sweep's records name, and ``--solver`` names it for a sweep that has none.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from structbench.core import Solver, SolverRegistry
from structbench.datagen.definition import require_datagen_solver
from structbench.datagen.provenance import SWEEP_FILE, resolve_sweep_solver


class StageStop(Exception):
    """A stage cannot start: the exit code, and the message to print."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def add_executable_options(parser: argparse.ArgumentParser) -> None:
    either = parser.add_mutually_exclusive_group()
    either.add_argument(
        "--solver-exe",
        metavar="EXE",
        help="the solver's executable (default: the solver's usual command)",
    )
    either.add_argument(
        "--abaqus",
        metavar="EXE",
        help="older name of --solver-exe, for Abaqus only",
    )


def add_solver_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--solver",
        metavar="ID",
        help="the solver that runs the sweep (default: the one its records name)",
    )


def refuse_abaqus_option(args: argparse.Namespace, solver: Solver) -> None:
    """Stop when ``--abaqus`` is given for another solver."""
    if args.abaqus is not None and solver.name != "abaqus":
        raise StageStop(2, f"--abaqus given for {solver.name!r}; use --solver-exe")


def solver_executable(args: argparse.Namespace, solver: Solver) -> str:
    """The executable to launch, resolved; stops with 3 when there is none."""
    assert solver.runner is not None  # every solver the stages take has one
    asked = args.solver_exe or args.abaqus or solver.runner.default_executable
    found = solver.runner.resolve_executable(asked)
    if found is None:
        raise StageStop(3, f"{solver.name} executable {asked!r} not found")
    return found


def _has_records(sweep: Path) -> bool:
    return any(sweep.glob(SWEEP_FILE)) or any(sweep.glob("*/provenance.json"))


def sweep_solver(
    args: argparse.Namespace, registry: SolverRegistry, stage: str
) -> Solver:
    """The solver of ``args.sweep``, which must be able to run the stages.

    A sweep with no records and an executable no solver finds stops with 3: the
    machine lacks the solver, whichever it is. Any other doubt stops with 2.
    """
    asked = args.solver
    if getattr(args, "abaqus", None) is not None:
        if asked not in (None, "abaqus"):
            raise StageStop(2, f"--abaqus contradicts --solver {asked}")
        asked = "abaqus"
    try:
        solver = resolve_sweep_solver(
            args.sweep, registry=registry, solver_override=asked
        )
        return require_datagen_solver(solver, stage)
    except ValueError as exc:  # DefinitionError is a ValueError
        exe = getattr(args, "solver_exe", None)
        runners = [s.runner for s in registry if s.runner is not None]
        if (
            exe is not None
            and not _has_records(args.sweep)
            and not any(runner.resolve_executable(exe) for runner in runners)
        ):
            raise StageStop(3, f"solver executable {exe!r} not found") from exc
        raise StageStop(2, str(exc)) from exc
