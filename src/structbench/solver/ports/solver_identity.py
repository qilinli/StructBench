"""SolverIdentity port."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from structbench.core import SolverStatus


class SolverIdentity(Protocol):
    """Name, admission, deck naming, and illegal case-id or path refusal."""

    @property
    def name(self) -> str: ...

    @property
    def display_name(self) -> str: ...

    @property
    def aliases(self) -> tuple[str, ...]: ...

    @property
    def status(self) -> SolverStatus: ...

    @property
    def deck_extension(self) -> str: ...

    def deck_filename(self, case_id: str) -> str: ...

    def validate_case_id(self, case_id: str) -> str | None: ...

    def validate_work_dir(self, path: Path) -> str | None: ...