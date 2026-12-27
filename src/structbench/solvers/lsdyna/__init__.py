"""LS-DYNA: the readers and the converter. StructBench does not run it."""

from __future__ import annotations

from structbench.core import Solver

from .converter import LsDynaCaseConverter
from .evidence import LsDynaRunEvidenceReader
from .input import LsDynaInputReader

__all__ = ["lsdyna_solver"]


def lsdyna_solver() -> Solver:
    """LS-DYNA, whose runs are read but never launched."""
    return Solver(
        name="lsdyna",
        display_name="LS-DYNA",
        aliases=("ls-dyna", "dyna"),
        status="admitted",
        deck_extension=".k",
        input_reader=LsDynaInputReader(),
        evidence_reader=LsDynaRunEvidenceReader(),
        converter=LsDynaCaseConverter(),
    )
