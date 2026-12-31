"""LS-DYNA: a read-only solver. Readers and a converter; StructBench does not run it."""

from __future__ import annotations

from structbench.solver.types import ReadOnlySolver

from .converter import LsDynaCaseConverter
from .evidence_reader import LsDynaRunEvidenceReader
from .input import LsDynaInputReader

__all__ = ["lsdyna_solver"]


def lsdyna_solver() -> ReadOnlySolver:
    """LS-DYNA, bound as a read-only solver: readers and a converter."""
    return ReadOnlySolver(
        name="lsdyna",
        display_name="LS-DYNA",
        aliases=("ls-dyna",),
        status="admitted",
        deck_extension=".k",
        input_reader=LsDynaInputReader(),
        evidence_reader=LsDynaRunEvidenceReader(),
        converter=LsDynaCaseConverter(),
    )
