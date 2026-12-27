"""Case file I/O: the HDF5 format, the run-evidence JSON and one ingestion adapter.

What reads a solver's own files lives in ``structbench.solvers`` (ADR-0082).
"""

from __future__ import annotations

from ..units import unit_factors
from ._common import mint_ids
from .hdf5 import read_case, write_case
from .meshgraphnets import build_deforming_plate_case, parse_meta
from .run_evidence import RUN_EVIDENCE_SCHEMA, dump_run_evidence, load_run_evidence

__all__ = [
    "read_case",
    "write_case",
    "RUN_EVIDENCE_SCHEMA",
    "dump_run_evidence",
    "load_run_evidence",
    "unit_factors",
    "mint_ids",
    "build_deforming_plate_case",
    "parse_meta",
]
