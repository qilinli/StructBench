"""RunEvidenceReader: what an LS-DYNA run's own files establish."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.core import RunEvidence
from structbench.core.io.lsdyna_run import read_run_evidence

from .._files import read_text


@dataclass(frozen=True)
class LsDynaRunEvidenceReader:
    """Reads ``mes0000`` (rank 0) and ``glstat``.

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
        del archived
        return read_run_evidence(
            messages_text=read_text(case_dir / "mes0000"),
            global_statistics_text=(
                read_text(case_dir / "glstat") if include_ledger else None
            ),
            source_units=source_units,
        )
