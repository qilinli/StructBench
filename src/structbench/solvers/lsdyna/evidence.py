"""What an LS-DYNA run's own files establish (E2-E5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.core import RunEvidence

from ._run import read_run_evidence


def _text(path: Path) -> str | None:
    return (
        path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
    )


@dataclass(frozen=True)
class LsDynaRunEvidenceReader:
    """Reads ``mes0000`` (the message file of rank 0) and ``glstat``.

    ``glstat`` holds the ledger and the time-step history, so without
    ``include_ledger`` the record has neither. ``archived`` changes nothing:
    the ``d3plot`` files are never read here.
    """

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence:
        return read_run_evidence(
            messages_text=_text(case_dir / "mes0000"),
            global_statistics_text=(
                _text(case_dir / "glstat") if include_ledger else None
            ),
            source_units=source_units,
        )
