"""ResultExporter port."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class ResultExporter(Protocol):
    """Writes a neutral intermediate when native results cannot be read."""

    def is_exported(self, case_dir: Path, case_id: str | None = None) -> bool: ...

    def export_cases(
        self,
        sweep: Path,
        executable: str,
        *,
        cases: Sequence[str] | None = None,
        exporter_args: Sequence[str] | None = None,
    ) -> int: ...