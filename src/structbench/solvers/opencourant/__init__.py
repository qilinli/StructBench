"""OpenCourant: an axisymmetric wedge, from its deck to a 2D case.

Results are read straight from the solver's own files, so there is no exporter.
"""

from __future__ import annotations

from structbench.core import ExampleScaffoldTemplate, Solver

from .archiver import OpenCourantArchiver
from .conformance import OpenCourantConformanceChecker
from .convert import OpenCourantCaseConverter
from .evidence import OpenCourantRunEvidenceReader
from .input import OpenCourantInputReader
from .runner import OpenCourantRunner

__all__ = [
    "OpenCourantArchiver",
    "OpenCourantCaseConverter",
    "OpenCourantConformanceChecker",
    "OpenCourantInputReader",
    "OpenCourantRunEvidenceReader",
    "OpenCourantRunner",
    "opencourant_solver",
]


def opencourant_solver() -> Solver:
    """OpenCourant, experimental until a conformance run is accepted (ADR-0079)."""
    return Solver(
        name="opencourant",
        display_name="OpenCourant",
        aliases=("openradioss",),
        status="experimental",
        deck_extension=".rad",
        input_reader=OpenCourantInputReader(),
        evidence_reader=OpenCourantRunEvidenceReader(),
        converter=OpenCourantCaseConverter(),
        runner=OpenCourantRunner(),
        conformance=OpenCourantConformanceChecker(),
        archiver=OpenCourantArchiver(),
        template=ExampleScaffoldTemplate("opencourant_copper_rod"),
    )
