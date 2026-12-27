"""The Abaqus command lines, and the names and folders its jobs accept."""

from __future__ import annotations

import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path

from structbench.core import LaunchSpec

#: A conservative job-name rule, not the solver's documented limit.
_JOB_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,37}")


def _names_a_job(argument: str) -> bool:
    return argument.startswith("job=")


@dataclass(frozen=True)
class AbaqusJobRunner:
    """Builds ``abaqus job=<id> ...`` and its ``terminate`` counterpart."""

    default_executable = "abaqus"

    def deck_filename(self, case_id: str) -> str:
        return f"{case_id}.inp"

    def validate_case_id(self, case_id: str) -> str | None:
        if _JOB_NAME.fullmatch(case_id):
            return None
        return f"case id {case_id!r} is not a safe Abaqus job name"

    def validate_work_dir(self, path: Path) -> str | None:
        if any(ch.isspace() for ch in str(path.resolve())):
            return (
                "the path contains whitespace, which Abaqus job folders must not: "
                f"{path.name}"
            )
        return None

    def resolve_executable(self, executable: str) -> str | None:
        return shutil.which(executable)

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec:
        return LaunchSpec(
            command=(
                executable,
                *solver_args,
                f"job={case_id}",
                f"input={self.deck_filename(case_id)}",
                "double=both",
                "cpus=1",
                "interactive",
            ),
            cwd=case_dir,
        )

    def build_terminate_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        launched: LaunchSpec | None = None,
    ) -> tuple[LaunchSpec, ...]:
        # What stood before the job when it was launched stands there again, so
        # a stand-in script (``solver_args``) receives the call too.
        solver: tuple[str, ...] = (executable,)
        if launched is not None:
            solver = tuple(takewhile(lambda a: not _names_a_job(a), launched.command))
        command = (*solver, "terminate", f"job={case_id}")
        return (LaunchSpec(command=command, cwd=case_dir),)

    def is_stand_in_command(self, command: Sequence[str]) -> bool:
        return len(command) > 1 and not _names_a_job(command[1])
