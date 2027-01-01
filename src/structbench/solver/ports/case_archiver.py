"""CaseArchiver port."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from structbench.core import ArchivePlan, SolverStatus


class CaseArchiver(Protocol):
    """Plans archive buckets, redacts, and vouches for prune."""

    @property
    def retained_artifact_label(self) -> str: ...

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan: ...

    def redact_for_archive(self, path: Path) -> bytes | None: ...

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None: ...