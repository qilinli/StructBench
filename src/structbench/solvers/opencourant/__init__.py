"""OpenCourant: an axisymmetric wedge, from its deck to a 2D case.

Results are read straight from the solver's own files, so there is no exporter.
"""

from __future__ import annotations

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
]
