"""Whether a finished OpenCourant run can be trusted as its normal behaviour."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.core import ConformanceProbeResult


@dataclass(frozen=True)
class OpenCourantConformanceChecker:
    """Checks an ordinary run: every deck already asks for the energies."""

    needs_separate_deck = False

    def prepare_conformance_deck(self, deck_text: str) -> str:
        raise NotImplementedError

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult:
        raise NotImplementedError
