"""Which files of a CalculiX run are kept, and which are cleared of local paths."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import ArchivePlan, SolverStatus

from .evidence import LOG_NAME

#: What records a command line or a program's output. The deck stays verbatim.
_REDACTED = frozenset({"run.json", LOG_NAME})
#: An absolute path of two or more folders, so a container's ``/work`` stays. In
#: JSON a Windows separator is two characters.
_LOCAL_PATH = re.compile(r"(?<![\w.)/\\])(?:[A-Za-z]:)?(?:[/\\]+[\w.@+~-]+){2,}")


@dataclass(frozen=True)
class CalculiXArchiver:
    """Keeps the run record; the field and print files are the heavy ones."""

    retained_artifact_label = "FRD/DAT"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        record = (f"{case_id}.sta", f"{case_id}.cvg", LOG_NAME)
        return ArchivePlan(
            run_files=tuple(
                path for name in record if (path := case_dir / name).is_file()
            ),
            retained_files=(case_dir / f"{case_id}.frd", case_dir / f"{case_id}.dat"),
        )

    def redact_for_archive(self, path: Path) -> bytes | None:
        if path.name not in _REDACTED:
            return None
        text = path.read_bytes().decode("utf-8", errors="replace")
        redacted = _LOCAL_PATH.sub("<path>", text)
        return None if redacted == text else redacted.encode()

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None:
        """Always a refusal: nothing yet vouches for a CalculiX raw file."""
        return (
            "CalculiX is experimental (ADR-0079) and its raw files are always kept, "
            "--allow-experimental-prune or not"
        )
