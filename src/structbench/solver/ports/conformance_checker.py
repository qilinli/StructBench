"""ConformanceChecker port."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from structbench.core import ConformanceProbeResult


class ConformanceChecker(Protocol):
    """Widens a conformance deck when needed and probes the run."""

    @property
    def needs_separate_deck(self) -> bool: ...

    def prepare_conformance_deck(self, deck_text: str) -> str: ...

    def check_conformance(
        self, case_dir: Path, *, source_units: str
    ) -> ConformanceProbeResult: ...