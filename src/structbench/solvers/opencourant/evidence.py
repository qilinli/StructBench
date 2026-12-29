"""What an OpenCourant run's files establish about how it went (E2 to E5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.core import RunEvidence


@dataclass(frozen=True)
class OpenCourantRunEvidenceReader:
    """Reads ``runner.log``, and ``T01`` with the deck for the energy ledger.

    Never raises on run content. ``include_ledger=False`` does not open ``T01``.
    """

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence:
        raise NotImplementedError
