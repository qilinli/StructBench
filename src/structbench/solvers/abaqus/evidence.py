"""What an Abaqus run's own files establish (E2-E5)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from structbench.core import RunEvidence
from structbench.core.io.abaqus import abaqus_ledger
from structbench.core.io.abaqus_run import read_abaqus_run_evidence


def _text(path: Path) -> str | None:
    return (
        path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
    )


@dataclass(frozen=True)
class AbaqusRunEvidenceReader:
    """Reads ``<id>.sta``, ``.msg`` and ``.dat``, and the ledger from ``<id>.npz``.

    ``archived`` changes nothing here: an archived case keeps all four files,
    and the ``.odb`` it may lack is never read.
    """

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence:
        name = case_dir.name
        evidence = read_abaqus_run_evidence(
            status_text=_text(case_dir / f"{name}.sta"),
            messages_text=_text(case_dir / f"{name}.msg"),
            printed_text=_text(case_dir / f"{name}.dat"),
            source_units=source_units,
        )
        export = case_dir / f"{name}.npz"
        if not include_ledger or not export.is_file():
            return evidence
        try:
            ledger = abaqus_ledger(export, source_units=source_units)
        except (ValueError, NotImplementedError):
            # The record says an export the adapter refuses has no ledger; the
            # reason is the conversion's to report.
            unparsable = evidence.unparsable | {"energy_ledger"}
            return dataclasses.replace(evidence, unparsable=unparsable)
        return dataclasses.replace(evidence, ledger=ledger)
