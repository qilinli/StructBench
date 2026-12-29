"""Which files of an OpenCourant run are kept, and which are cleared of local paths."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from structbench.core import ArchivePlan, SolverStatus, read_case

from ._files import (
    ENGINE_SUFFIX,
    LOG_NAME,
    STARTER_SUFFIX,
    animation_paths,
    engine_out_path,
    history_path,
    starter_out_path,
)

_RUN_RECORD = "run.json"
#: An absolute path of two or more folders, as for CalculiX. A home folder's name
#: may hold spaces. The deck's own keywords (``/DT/NODA/CST``) are not paths.
_LOCAL_PATH = re.compile(
    r"(?<![\w.)/\\])"
    r"(?!/(?:ANIM|BCS|DT|EOS|FAIL|FUNCT|GRNOD|INIVEL|INTER|MAT|PART|PROP|RUN|RWALL"
    r"|SURF|TFILE|TH|VERS)/)"
    r"(?:[A-Za-z]:)?"
    r"(?:[/\\]+(?:Users|home)[/\\]+[^/\\:\"'\r\n]+(?:[/\\]+[\w.@+~-]+)+"
    r"|(?:[/\\]+[\w.@+~-]+){2,})"
)
#: The host's row in a listing's hardware table: ``<host> <CPU>, <n> MHz, <n> MB RAM``.
_HOST_ROW = re.compile(
    r"^([ \t]*)\S+(?=[ \t][^\r\n]*\bMHz,[^\r\n]*\bRAM\b)", re.MULTILINE
)
#: A line that labels the host or the user, with or without a separator.
_NAME_LINE = re.compile(
    r"^([ \t]*(HOST|USER)(?: NAME\b[ .]*[:=]?|NAME[ .]*[:=])[ \t]*)[^\s:=][^\r\n]*",
    re.MULTILINE | re.IGNORECASE,
)


def _redact(text: str) -> str:
    text = _HOST_ROW.sub(r"\1<host>", text)
    text = _NAME_LINE.sub(lambda m: f"{m[1]}<{m[2].lower()}>", text)
    return _LOCAL_PATH.sub("<path>", text)


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class OpenCourantArchiver:
    """Keeps the run record and ``T01``; the animation files are the heavy ones."""

    retained_artifact_label = "Annn"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        """The case's files. With no animation file, the first is still expected."""
        record = (
            case_dir / f"{case_id}{STARTER_SUFFIX}",
            case_dir / f"{case_id}{ENGINE_SUFFIX}",
            starter_out_path(case_dir, case_id),
            engine_out_path(case_dir, case_id),
            history_path(case_dir, case_id),
            case_dir / LOG_NAME,
            case_dir / _RUN_RECORD,
        )
        return ArchivePlan(
            run_files=tuple(sorted(path for path in record if path.is_file())),
            retained_files=animation_paths(case_dir, case_id)
            or (case_dir / f"{case_id}A001",),
        )

    def redact_for_archive(self, path: Path) -> bytes | None:
        if path.name not in (LOG_NAME, _RUN_RECORD) and path.suffix != ".out":
            return None
        text = path.read_bytes().decode("utf-8", errors="replace")
        redacted = _redact(text)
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
        """``None`` iff the canonical file reads and was made from ``artifacts``."""
        if solver_status != "admitted" and not allow_experimental:
            return "OpenCourant is experimental (ADR-0079) and its raw files are kept"
        canonical = sweep / "canonical" / f"{case_id}.h5"
        try:
            case = read_case(canonical)
        except Exception as exc:  # a file that cannot be read vouches for nothing
            return f"{canonical.name}: no canonical case to read ({type(exc).__name__})"
        if case.metadata.case_id != case_id:
            return f"{canonical.name}: holds case {case.metadata.case_id!r}"
        if case.response is None:
            return f"{canonical.name}: holds no response"
        receipt = sweep / case_id / "convert_receipt.json"
        try:
            record = json.loads(receipt.read_text(encoding="utf-8"))
            sources = dict(record["source_hashes"])
            converted = record["canonical_h5_sha256"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return f"{receipt.name}: no sha256 to read ({type(exc).__name__})"
        if _sha256(canonical) != converted:
            return f"{canonical.name}: its sha256 is not the conversion receipt's"
        for path in artifacts:
            if not path.is_file():
                return f"{path.name} is not a file"
            if sources.get(path.name) != _sha256(path):
                return f"{path.name}: its sha256 is not the conversion receipt's"
        return None
