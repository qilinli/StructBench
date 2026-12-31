"""RunEvidenceReader port."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from structbench.core import RunEvidence


class RunEvidenceReader(Protocol):
    """Reads identity, termination, diagnostics, timestep, and ledger."""

    def read_run_evidence(
        self,
        case_dir: Path,
        *,
        source_units: str,
        include_ledger: bool = True,
        archived: bool = False,
    ) -> RunEvidence: ...