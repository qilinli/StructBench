"""CaseConverter: a completed Abaqus run's export and input -> a canonical case."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.core import Case
from structbench.core.io.abaqus import abaqus_export_to_case


@dataclass(frozen=True)
class AbaqusCaseConverter:
    """Converts ``<id>.npz`` and ``<id>.inp`` with ``abaqus_export_to_case``."""

    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool:
        name = case_id or case_dir.name
        return all((case_dir / f"{name}{ext}").is_file() for ext in (".npz", ".inp"))

    def convert_to_case(
        self,
        case_dir: Path,
        *,
        source_units: str,
        dimension: int,
        case_id: str,
        dataset_id: str | None = None,
        generation_date: str = "unknown",
    ) -> Case:
        return abaqus_export_to_case(
            case_dir / f"{case_id}.npz",
            (case_dir / f"{case_id}.inp").read_text(encoding="utf-8"),
            source_units=source_units,
            dimension=dimension,
            case_id=case_id,
            dataset_id=dataset_id,
            generation_date=generation_date,
        )
