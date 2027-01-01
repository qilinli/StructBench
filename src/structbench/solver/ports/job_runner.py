"""JobRunner port."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from structbench.core import LaunchSpec

from .run_outcome import RunOutcome


class JobRunner(Protocol):
    """Resolves the executable, launches, terminates, and classifies from files."""

    @property
    def default_executable(self) -> str: ...

    def resolve_executable(self, executable: str) -> str | None: ...

    def build_run_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        solver_args: Sequence[str] = (),
        attempt: int = 1,
    ) -> LaunchSpec: ...

    def build_terminate_command(
        self,
        executable: str,
        case_dir: Path,
        case_id: str,
        *,
        launched: LaunchSpec | None = None,
    ) -> tuple[LaunchSpec, ...]: ...

    def classify_completion(self, case_dir: Path, case_id: str) -> RunOutcome: ...

    def is_stand_in_command(self, command: Sequence[str]) -> bool: ...