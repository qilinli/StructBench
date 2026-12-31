"""CaseConverter port."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from structbench.core import Case


class CaseConverter(Protocol):
    """Converts a completed case directory into a validated SI ``Case``."""

    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool: ...

    def convert_to_case(
        self,
        case_dir: Path,
        *,
        source_units: str,
        dimension: int,
        case_id: str,
        dataset_id: str | None = None,
        generation_date: str = "unknown",
    ) -> Case: ...