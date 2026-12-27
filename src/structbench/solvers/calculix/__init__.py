"""CalculiX: a tied axisymmetric wedge, from its input deck to a 2D case.

Results are read straight from the solver's own files, so there is no exporter.
"""

from __future__ import annotations

from structbench.core import ExampleScaffoldTemplate, Solver

from .archiver import CalculiXArchiver
from .conformance import CalculiXConformanceChecker
from .convert import CalculiXCaseConverter
from .evidence import CalculiXRunEvidenceReader
from .input import CalculiXInputReader
from .runner import CalculiXRunner

__all__ = [
    "CalculiXArchiver",
    "CalculiXCaseConverter",
    "CalculiXConformanceChecker",
    "CalculiXInputReader",
    "CalculiXRunEvidenceReader",
    "CalculiXRunner",
    "calculix_solver",
]


def calculix_solver() -> Solver:
    """CalculiX, experimental until a conformance run is accepted (ADR-0079)."""
    return Solver(
        name="calculix",
        display_name="CalculiX",
        aliases=("ccx",),
        status="experimental",
        deck_extension=".inp",
        input_reader=CalculiXInputReader(),
        evidence_reader=CalculiXRunEvidenceReader(),
        converter=CalculiXCaseConverter(),
        runner=CalculiXRunner(),
        conformance=CalculiXConformanceChecker(),
        archiver=CalculiXArchiver(),
        template=ExampleScaffoldTemplate("calculix_copper_rod"),
    )
