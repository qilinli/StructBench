"""An LS-DYNA run's d3plot and keyword input -> a canonical case."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.core import Case

from ._adapter import lsdyna_to_case


def _deck(case_dir: Path, case_id: str) -> Path | None:
    """``<case_id>.k``, or the folder's only ``.k`` file.

    LS-DYNA fixes the name of its output, not of its input, so a run folder may
    hold its deck under any name. Of several, none is guessed.
    """
    named = case_dir / f"{case_id}.k"
    if named.is_file():
        return named
    decks = [path for path in case_dir.glob("*.k") if path.is_file()]
    return decks[0] if len(decks) == 1 else None


@dataclass(frozen=True)
class LsDynaCaseConverter:
    """Converts ``d3plot`` and the ``.k`` deck beside it with ``lsdyna_to_case``."""

    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool:
        deck = _deck(case_dir, case_id or case_dir.name)
        return deck is not None and (case_dir / "d3plot").is_file()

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
        """Convert the run; an unknown ``generation_date`` is the d3plot's own."""
        deck = _deck(case_dir, case_id)
        if deck is None:
            raise FileNotFoundError(f"{case_dir.name}: no {case_id}.k, nor one .k file")
        case = lsdyna_to_case(
            case_dir / "d3plot",
            deck,
            source_units=source_units,
            dimension=dimension,
            case_id=case_id,
            dataset_id=dataset_id,
        )
        if generation_date != "unknown" and case.metadata.provenance is not None:
            case.metadata.provenance.generation_date = generation_date
        return case
