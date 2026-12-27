"""Which files of an Abaqus run are kept, redacted, or safe to delete."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from structbench.core import ArchivePlan, SolverStatus

#: Files whose header names the licensee, host, seat or site.
_REDACTED = frozenset({".dat", ".msg"})
#: A line that says something about the licence, wherever it stands.
_LICENCE_LINE = re.compile(
    r"licen[cs]|flexnet|\bseat\b|site id|for use by|on machine|"
    r"authori[sz]ed to run|\btokens?\b|\buntil \d",
    re.IGNORECASE,
)
#: The version line the run-record reader keys on (``Abaqus 2025``).
_VERSION_LINE = re.compile(r"^\s*Abaqus(?:/\w+)?\s+\d{4}\b")
#: The asterisk box that ends the printed file's header.
_BANNER = re.compile(r"^\s*\*(\s|$)")
#: The first line of every redacted file. A re-run compares archived copies byte
#: for byte, so changing it makes every earlier archive a mismatch.
_MARK = "   [licence header removed by archive.py]\n"


def _redact(text: str) -> str:
    """``text`` without its licence header or any licence line.

    Before the first asterisk banner only version lines are kept; after it,
    only lines that do not match ``_LICENCE_LINE``. What the run-record reader
    needs (the version, the banners, the counts, the markers) survives.
    """
    lines = text.splitlines(keepends=True)
    banner = next((i for i, ln in enumerate(lines[:200]) if _BANNER.match(ln)), 0)
    kept = [
        ln
        for i, ln in enumerate(lines)
        if not _LICENCE_LINE.search(ln)
        and (i >= banner or not ln.strip() or _VERSION_LINE.match(ln))
    ]
    return _MARK + "".join(kept)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class AbaqusCaseArchiver:
    """Keeps the run record and the export; the ``.odb`` is the heavy file."""

    retained_artifact_label = "ODB"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        def present(*extensions: str) -> tuple[Path, ...]:
            paths = (case_dir / f"{case_id}{ext}" for ext in extensions)
            return tuple(path for path in paths if path.is_file())

        return ArchivePlan(
            run_files=present(".sta", ".msg", ".dat"),
            export_files=present(".npz"),
            retained_files=(case_dir / f"{case_id}.odb",),
        )

    def redact_for_archive(self, path: Path) -> bytes | None:
        if path.suffix not in _REDACTED:
            return None
        return _redact(path.read_text(encoding="utf-8", errors="replace")).encode()

    def vouch_for_prune(
        self,
        sweep: Path,
        case_id: str,
        artifacts: Sequence[Path],
        *,
        solver_status: SolverStatus,
        allow_experimental: bool = False,
    ) -> str | None:
        """``None`` iff the case's export was made from every one of ``artifacts``."""
        if solver_status != "admitted" and not allow_experimental:
            return "an experimental solver's raw files are kept"
        export = sweep / case_id / f"{case_id}.npz"
        try:
            with np.load(export, allow_pickle=False) as arrays:
                exported = json.loads(str(arrays["manifest"][()]))["odb_sha256"]
        except Exception as exc:  # an export that cannot be read vouches for nothing
            return f"{export.name}: no ODB sha256 to read ({type(exc).__name__})"
        for path in artifacts:
            if not path.is_file():
                return f"{path.name} is not a file"
            if _sha256(path) != exported:
                return f"{path.name}: its sha256 is not the export manifest's"
        return None
