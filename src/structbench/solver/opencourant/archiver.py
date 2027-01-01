"""Which files of an OpenCourant run are kept, and which are cleared of local paths."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from structbench.core import ArchivePlan, SolverStatus, read_case

from ._files import (
    ENGINE_SUFFIX,
    LOG_NAME,
    animation_paths,
    engine_out_path,
    history_path,
    starter_out_path,
)
from .runner import OpenCourantJobRunner

_RUN_RECORD = "run.json"
_RECEIPT = "convert_receipt.json"
_RECEIPT_FORMAT = "structbench-convert-receipt/1"

_FOLDER = r"[/\\]+[\w.@+~-]+"
#: A path below a folder that names a person or a disk. What follows may hold spaces.
_PERSONAL = (
    r"(?:(?<![A-Za-z])[A-Za-z]:)?"
    rf"(?:{_FOLDER})*[/\\]+(?:[Uu]sers|home|Volumes|media|mnt)[/\\]+[^/\\\s\"']"
)
#: Any other absolute path of two or more folders, as for CalculiX. The deck's own
#: keywords (``/DT/NODA/CST``) and the image's install folder are not local paths.
_ABSOLUTE = (
    r"(?<![\w.)/\\])"
    r"(?!/(?:ANIM|BCS|DT|EOS|FAIL|FUNCT|GRNOD|INIVEL|INTER|MAT|PART|PROP|RUN|RWALL"
    r"|SURF|TFILE|TH|VERS)/)"
    r"(?!/opt/OpenCourant(?![\w.@+~-]))"
    rf"(?:[A-Za-z]:)?{_FOLDER}"
)
#: A quoted path ends at its quote and a mount's at ``:/``. An unquoted path that may
#: hold spaces has no other end than those or the line's, so it takes all up to there.
_LOCAL_PATH = re.compile(
    rf"(?P<quote>[\"'])(?:{_PERSONAL}|{_ABSOLUTE}[/\\])[^\r\n]*?"
    r"(?=:[/\\]|(?P=quote)(?!\w))"
    rf"|(?:(?<=-v )|(?<=--volume[ =])){_ABSOLUTE}[/\\][^\r\n]*?(?=:[/\\])"
    rf"|{_PERSONAL}[^\r\n]*?(?=:(?:[/\\\s]|$)|[\r\n]|$)"
    rf"|{_ABSOLUTE}(?:{_FOLDER})+"
)
#: A record's string that is a path, or a mount, from its first character on.
_WHOLE_PATH = re.compile(rf"\A{_ABSOLUTE}[/\\][^\r\n]*?(?=:[/\\]|\Z)")
#: The host's row in a listing's hardware table: ``<host> <CPU>, <n> MHz, <n> MB RAM``.
_HOST_ROW = re.compile(
    r"^([ \t]*)\S+(?=[ \t][^\r\n]*\bMHz\b[^\r\n]*\bRAM\b)", re.MULTILINE
)
#: A line that labels the host or the user. Only ``HOST NAME`` needs no separator.
_NAME_LINE = re.compile(
    r"^([ \t]*(HOST|USER)(?: NAME\b[ \t.]*[:=]?|(?:NAME)?[ \t.]*[:=])[ \t]*)"
    r"[^\s:=][^\r\n]*",
    re.MULTILINE | re.IGNORECASE,
)


def _redact(text: str) -> str:
    text = _HOST_ROW.sub(r"\1<host>", text)
    text = _NAME_LINE.sub(lambda m: f"{m[1]}<{m[2].lower()}>", text)
    return _LOCAL_PATH.sub(lambda m: f"{m['quote'] or ''}<path>", text)


def _redact_json(value: Any) -> Any:
    """``value`` with each of its strings redacted; the keys are the record's own."""
    if isinstance(value, dict):
        return {key: _redact_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact_json(item) for item in value]
    if isinstance(value, str):
        return _redact(_WHOLE_PATH.sub("<path>", value))
    return value


def _is_animation(name: str, case_id: str) -> bool:
    return re.fullmatch(rf"{re.escape(case_id)}A[0-9]+", name) is not None


def _read_receipt(case_dir: Path) -> tuple[dict[str, str], str]:
    """The sha256 of each raw file, by name, and of the canonical file made of them."""
    record = json.loads((case_dir / _RECEIPT).read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") != _RECEIPT_FORMAT:
        raise ValueError(f"not a {_RECEIPT_FORMAT} record")
    sources, converted = record.get("source_hashes"), record.get("canonical_h5_sha256")
    if not isinstance(sources, dict) or not isinstance(converted, str):
        raise ValueError("no sha256 to read")
    if not all(isinstance(digest, str) for digest in sources.values()):
        raise ValueError("a sha256 that is not text")
    return sources, converted


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class OpenCourantArchiver:
    """Keeps the run record and ``T01``; the animation files are the heavy ones."""

    retained_artifact_label = "Annn"

    def archive_artifacts(self, case_dir: Path, case_id: str) -> ArchivePlan:
        """The case's files, but for the deck and ``run.json``, which are always kept.

        The animation files are those present and those the conversion receipt names,
        so a lost one is reported. With neither, the first is still expected.
        """
        record = (
            case_dir / f"{case_id}{ENGINE_SUFFIX}",
            starter_out_path(case_dir, case_id),
            engine_out_path(case_dir, case_id),
            history_path(case_dir, case_id),
            case_dir / LOG_NAME,
        )
        try:
            converted, _ = _read_receipt(case_dir)
        except (OSError, ValueError):  # not converted; pruning asks for the reason
            converted = {}
        frames = {path.name for path in animation_paths(case_dir, case_id)}
        frames |= {name for name in converted if _is_animation(name, case_id)}
        stem = f"{case_id}A"
        ordered = sorted(frames, key=lambda n: (int(n.removeprefix(stem)), n))
        return ArchivePlan(
            run_files=tuple(sorted(path for path in record if path.is_file())),
            retained_files=tuple(case_dir / name for name in ordered or [f"{stem}001"]),
        )

    def redact_for_archive(self, path: Path) -> bytes | None:
        if path.name not in (LOG_NAME, _RUN_RECORD) and path.suffix != ".out":
            return None
        text = path.read_bytes().decode("utf-8", errors="replace")
        if path.name == _RUN_RECORD:
            try:
                record = json.loads(text)
            except ValueError:
                pass  # a damaged record is cleared as plain text
            else:
                cleared = _redact_json(record)
                if cleared == record:
                    return None
                return (json.dumps(cleared, indent=2) + "\n").encode()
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
        """``None`` iff the canonical file reads and was made from ``artifacts``.

        ``artifacts`` must be every file the receipt names, each a real animation file
        in the case's own folder: a frame that is missing keeps the rest. That
        folder, ``canonical/`` and the two files read in them must not be links either.
        """
        if solver_status != "admitted" and not allow_experimental:
            return "OpenCourant is experimental (ADR-0079) and its raw files are kept"
        unsafe = OpenCourantJobRunner().validate_case_id(case_id)
        if unsafe is not None:
            return unsafe
        if not artifacts:
            return "no animation files to prune"
        case_dir, canonical_dir = sweep / case_id, sweep / "canonical"
        for folder in (case_dir, canonical_dir):
            if folder.is_symlink() or folder.resolve().parent != sweep.resolve():
                return f"the folder {folder.name} is not in the sweep itself"
        for path in artifacts:
            if path.is_symlink() or not path.is_file():
                return f"{path.name} is not a regular file"
            if path.parent.resolve() != case_dir.resolve():
                return f"{path.name} is not in the folder of case {case_id}"
        names = {path.name for path in artifacts}
        if len(names) != len(artifacts):
            return "an animation file is listed more than once"
        canonical, receipt_path = canonical_dir / f"{case_id}.h5", case_dir / _RECEIPT
        for path in (canonical, receipt_path):
            if path.is_symlink() or not path.is_file():
                return f"{path.name} is not a regular file"
        try:
            case = read_case(canonical)
        except Exception as exc:  # a file that cannot be read vouches for nothing
            return f"{canonical.name}: no canonical case to read ({type(exc).__name__})"
        if case.metadata.case_id != case_id:
            return f"{canonical.name}: holds case {case.metadata.case_id!r}"
        if case.response is None:
            return f"{canonical.name}: holds no response"
        try:
            sources, converted = _read_receipt(case_dir)
        except (OSError, ValueError) as exc:
            return f"{_RECEIPT}: cannot be used ({type(exc).__name__}: {exc})"
        foreign = sorted(name for name in sources if not _is_animation(name, case_id))
        if foreign:
            return f"{_RECEIPT}: not animation files of {case_id}: {', '.join(foreign)}"
        unmatched = sorted(sources.keys() ^ names)
        if unmatched:
            return f"not both present and converted: {', '.join(unmatched)}"
        if _sha256(canonical) != converted:
            return f"{canonical.name}: its sha256 is not the conversion receipt's"
        for path in artifacts:
            if sources[path.name] != _sha256(path):
                return f"{path.name}: its sha256 is not the conversion receipt's"
        return None
