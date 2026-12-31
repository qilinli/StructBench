"""Shared solver identity carried by every capability type."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from structbench.core import SolverStatus, is_canonical_solver_id

_CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}")


@dataclass(frozen=True, kw_only=True)
class _SolverIdentity:
    name: str
    display_name: str
    aliases: tuple[str, ...] = ()
    status: SolverStatus = "experimental"
    deck_extension: str = ".inp"

    def __post_init__(self) -> None:
        if not is_canonical_solver_id(self.name):
            raise ValueError(
                f"solver name must be lowercase alphanumeric, got {self.name!r}"
            )
        if self.status not in ("admitted", "experimental"):
            raise ValueError(f"invalid admission status {self.status!r}")
        if not self.deck_extension.startswith(".") or len(self.deck_extension) < 2:
            raise ValueError(
                f"deck_extension must start with '.', got {self.deck_extension!r}"
            )

    def deck_filename(self, case_id: str) -> str:
        return f"{case_id}{self.deck_extension}"

    def validate_case_id(self, case_id: str) -> str | None:
        if _CASE_ID.fullmatch(case_id):
            return None
        return f"case id {case_id!r} is not a legal case id"

    def validate_work_dir(self, path: Path) -> str | None:
        if ".." in path.parts:
            return f"work directory {path} must not contain '..'"
        return None
