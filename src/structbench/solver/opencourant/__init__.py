"""OpenCourant: a direct-read experimental solver (ADR-0079)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from structbench.solver.types import DirectReadSolver

from .archiver import OpenCourantArchiver
from .conformance import OpenCourantConformanceChecker
from .converter import OpenCourantCaseConverter
from .deck_writer import OpenCourantDeckWriter
from .evidence_reader import OpenCourantRunEvidenceReader
from .input import OpenCourantInputReader
from .runner import OpenCourantJobRunner
from .template import OpenCourantScaffoldTemplate

__all__ = [
    "OpenCourantArchiver",
    "OpenCourantCaseConverter",
    "OpenCourantConformanceChecker",
    "OpenCourantDeckWriter",
    "OpenCourantInputReader",
    "OpenCourantJobRunner",
    "OpenCourantRunEvidenceReader",
    "OpenCourantRunner",
    "OpenCourantScaffoldTemplate",
    "opencourant_solver",
]

# Tests and archiver code still name the runner this way.
OpenCourantRunner = OpenCourantJobRunner


@dataclass(frozen=True, kw_only=True)
class _OpenCourantSolver(DirectReadSolver):
    def deck_filename(self, case_id: str) -> str:
        return f"{case_id}_0000.rad"

    def validate_case_id(self, case_id: str) -> str | None:
        return OpenCourantJobRunner().validate_case_id(case_id)

    def validate_work_dir(self, path: Path) -> str | None:
        return OpenCourantJobRunner().validate_work_dir(path)


def opencourant_solver() -> DirectReadSolver:
    """OpenCourant, experimental until a conformance run is accepted (ADR-0079)."""
    return _OpenCourantSolver(
        name="opencourant",
        display_name="OpenCourant",
        aliases=("openradioss",),
        status="experimental",
        deck_extension=".rad",
        template=OpenCourantScaffoldTemplate(),
        deck_writer=OpenCourantDeckWriter(),
        input_reader=OpenCourantInputReader(),
        runner=OpenCourantJobRunner(),
        converter=OpenCourantCaseConverter(),
        evidence_reader=OpenCourantRunEvidenceReader(),
        conformance=OpenCourantConformanceChecker(),
        archiver=OpenCourantArchiver(),
    )