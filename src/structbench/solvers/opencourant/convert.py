"""Turns a finished OpenCourant wedge run into a 2D axisymmetric ``Case``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.core import Case


@dataclass(frozen=True)
class OpenCourantCaseConverter:
    """Converts the deck, ``T01`` and the ``Annn`` files.

    The case is the wedge's front face in ``(r, z)``. Energies and the wall force
    are for the full revolution.
    """

    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool:
        raise NotImplementedError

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
        """Read a run that ended normally into a validated case.

        Raises
        ------
        ValueError
            If the deck is not a supported wedge, the run did not end normally,
            its clock is not uniform, or its response is not axisymmetric.
        """
        raise NotImplementedError
