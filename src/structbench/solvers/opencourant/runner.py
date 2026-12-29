"""The OpenCourant command lines, native and in a container."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import LaunchSpec


@dataclass(frozen=True)
class OpenCourantRunner:
    """Runs the starter, then the engine beside it, on one joined deck.

    An executable is a starter program or ``docker:<image>``. ``threads`` is what
    both programs get unless the solver arguments hold ``-nt``.
    """

    threads: int = 1

    default_executable = "starter"

    def deck_filename(self, case_id: str) -> str:
        raise NotImplementedError

    def validate_case_id(self, case_id: str) -> str | None:
        raise NotImplementedError

    def validate_work_dir(self, path: Path) -> str | None:
        raise NotImplementedError

    def resolve_executable(self, executable: str | None = None) -> str | None:
        raise NotImplementedError

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec:
        raise NotImplementedError

    def build_terminate_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        launched: LaunchSpec | None = None,
    ) -> tuple[LaunchSpec, ...]:
        raise NotImplementedError

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        raise NotImplementedError
