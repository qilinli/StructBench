"""Exporting solver type: native results need an export step."""

from __future__ import annotations

from dataclasses import dataclass

from ..ports import ResultExporter
from .direct_read import DirectReadSolver


@dataclass(frozen=True, kw_only=True)
class ExportingSolver(DirectReadSolver):
    """Data-generation solver whose native results need an export step."""

    exporter: ResultExporter
