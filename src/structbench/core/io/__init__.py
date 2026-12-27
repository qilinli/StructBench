"""Case file I/O: the HDF5 format, the run-evidence JSON and the adapters."""

from __future__ import annotations

from ..units import unit_factors
from ._common import mint_ids
from .abaqus import ABAQUS_NPZ_FORMAT, abaqus_export_to_case, read_abaqus_export
from .hdf5 import read_case, write_case
from .lsdyna import (
    build_case,
    extract_geometry,
    extract_response,
    lsdyna_to_case,
    parse_deck_materials,
    read_d3plot,
)
from .lsdyna_run import read_input_facts, read_run_evidence
from .meshgraphnets import build_deforming_plate_case, parse_meta
from .run_evidence import RUN_EVIDENCE_SCHEMA, dump_run_evidence, load_run_evidence

__all__ = [
    "read_case",
    "write_case",
    "ABAQUS_NPZ_FORMAT",
    "abaqus_export_to_case",
    "read_abaqus_export",
    "lsdyna_to_case",
    "read_input_facts",
    "read_run_evidence",
    "RUN_EVIDENCE_SCHEMA",
    "dump_run_evidence",
    "load_run_evidence",
    "read_d3plot",
    "build_case",
    "extract_geometry",
    "extract_response",
    "parse_deck_materials",
    "unit_factors",
    "mint_ids",
    "build_deforming_plate_case",
    "parse_meta",
]
