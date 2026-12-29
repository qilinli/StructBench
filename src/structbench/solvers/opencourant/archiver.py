"""Which files of an OpenCourant run are kept, and which are cleared of local paths."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import ArchivePlan, SolverStatus


@dataclass(frozen=True)
class OpenCourantArchiver:
    """Keeps the run record and ``T01``; the animation files are the heavy ones."""

    retained_artifact_label = "Annn"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        raise NotImplementedError

    def redact_for_archive(self, path: Path) -> bytes | None:
        raise NotImplementedError

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None:
        raise NotImplementedError
