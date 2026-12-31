"""CaseArchiver: plans Abaqus archive buckets and redacts licence-bearing files."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import ArchivePlan, SolverStatus

from .._files import read_text

_RUN_FILES = (
    "{id}.inp",
    "provenance.json",
    "run.json",
    "{id}.sta",
    "{id}.msg",
    "{id}.dat",
)
_REDACTED = frozenset({".dat", ".msg"})
_LICENCE_LINE = re.compile(
    r"licen[cs]|flexnet|\bseat\b|site id|for use by|on machine|"
    r"authori[sz]ed to run|\btokens?\b|\buntil \d",
    re.IGNORECASE,
)
_VERSION_LINE = re.compile(r"^\s*Abaqus(?:/\w+)?\s+\d{4}\b")
_BANNER = re.compile(r"^\s*\*(\s|$)")
_MARK = "   [licence header removed by archive.py]\n"


def _redact(text: str) -> str:
    lines = text.splitlines(keepends=True)
    banner = next((i for i, ln in enumerate(lines[:200]) if _BANNER.match(ln)), 0)
    kept = [
        ln
        for i, ln in enumerate(lines)
        if not _LICENCE_LINE.search(ln)
        and (i >= banner or not ln.strip() or _VERSION_LINE.match(ln))
    ]
    return _MARK + "".join(kept)


@dataclass(frozen=True)
class AbaqusCaseArchiver:
    retained_artifact_label = "odb"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        run_files = tuple(
            path
            for name in _RUN_FILES
            if (path := case_dir / name.format(id=case_id)).is_file()
        )
        export = case_dir / f"{case_id}.npz"
        odb = case_dir / f"{case_id}.odb"
        return ArchivePlan(
            run_files=run_files,
            export_files=(export,) if export.is_file() else (),
            retained_files=(odb,) if odb.is_file() else (),
        )

    def redact_for_archive(self, path: Path) -> bytes | None:
        if path.suffix not in _REDACTED:
            return None
        text = read_text(path)
        if text is None:
            return None
        return _redact(text).encode("utf-8")

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None:
        del sweep, artifacts
        if solver_status == "experimental" and not allow_experimental:
            return f"{case_id}: experimental solver ODBs are not pruned"
        return None
