"""Reads ``T01``, OpenCourant's binary time history."""

from __future__ import annotations

import math
import struct
from io import BytesIO
from pathlib import Path

import numpy as np

from ._records import T01_GLOBALS, Floats, History

_PART_NAMES = {
    1: "internal",
    2: "kinetic",
    3: "momentum_x",
    4: "momentum_y",
    5: "momentum_z",
    6: "mass",
    7: "hourglass",
    21: "shear_internal",
    24: "kinetic_rotation",
    32: "plastic_work",
}


def _record(stream: BytesIO, size: int) -> bytes:
    """Check both Fortran markers against the width required by the layout."""
    offset = stream.tell()
    marker = stream.read(4)
    if len(marker) != 4 or int.from_bytes(marker, "big", signed=True) != size:
        raise ValueError(f"Expected a {size}-byte T01 record at byte {offset}")
    payload = stream.read(size)
    if len(payload) != size or stream.read(4) != marker:
        raise ValueError(f"Incomplete or mismatched T01 record at byte {offset}")
    return payload


def _ints(stream: BytesIO, count: int) -> tuple[int, ...]:
    return struct.unpack(f">{count}i", _record(stream, 4 * count))


def _object_ids(stream: BytesIO, count: int, *, allow_zero: bool = False) -> list[int]:
    # Each object has an integer label and a 40-byte title.
    labels = [struct.unpack(">i40x", _record(stream, 44))[0] for _ in range(count)]
    if len(set(labels)) != count or min(labels) < (0 if allow_zero else 1):
        raise ValueError("Invalid or repeated T01 object ID")
    return labels


def _header(stream: BytesIO) -> tuple[dict[int, tuple[str, ...]], list[int]]:
    """Read the part channels and one rigid-wall group in sample order."""
    (magic,) = struct.unpack(">i80x", _record(stream, 84))
    if magic != 3040:
        raise ValueError(f"Unsupported T01 format {magic}")
    _record(stream, 80)  # date and solver banner
    n_parts, n_mat, n_geom, n_subsets, n_groups, n_globals = _ints(stream, 6)
    if (
        min(n_parts, n_mat, n_geom) < 1
        or (n_subsets, n_groups, n_globals) != (1, 1, len(T01_GLOBALS))
        or _ints(stream, n_globals) != tuple(range(1, n_globals + 1))
    ):
        raise ValueError("Unsupported T01 model or global variables")

    parts: dict[int, tuple[str, ...]] = {}
    materials, geometries = set[int](), set[int]()
    for _ in range(n_parts):
        part, subset, mat, geom, count = struct.unpack(">i40x4i", _record(stream, 60))
        if (
            part <= 0
            or part in parts
            or subset != 0
            or mat <= 0
            or not 1 <= count <= len(_PART_NAMES)
        ):
            raise ValueError("Invalid T01 part descriptor")
        codes = _ints(stream, count)
        if len(set(codes)) != count or any(code not in _PART_NAMES for code in codes):
            raise ValueError("Unknown or repeated T01 part variable")
        parts[part] = tuple(_PART_NAMES[code] for code in codes)
        materials.add(mat)
        geometries.add(geom)

    # The material table includes a zero-labelled placeholder.
    if not materials.issubset(_object_ids(stream, n_mat, allow_zero=True)):
        raise ValueError("Unknown T01 material")
    if not geometries.issubset(_object_ids(stream, n_geom)):
        raise ValueError("Unknown T01 geometry")
    subset_header = struct.unpack(">5i40x", _record(stream, 60))
    if (
        subset_header != (0, 0, 0, n_parts, 0)
        or set(_ints(stream, n_parts)) != parts.keys()
    ):
        raise ValueError("Unsupported T01 model subset")

    group, kind, option, n_walls, count = struct.unpack(">5i40x", _record(stream, 60))
    if group <= 0 or (kind, option, count) != (102, 0, 6) or n_walls < 1:
        raise ValueError("Unsupported T01 wall group")
    walls = _object_ids(stream, n_walls)
    if _ints(stream, count) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Expected T01 wall impulses FNX FNY FNZ FTX FTY FTZ")
    return parts, walls


def read_history(path: Path) -> History:
    """Read every sample.

    Raises
    ------
    ValueError
        If a record is cut short or the layout is not the supported one.
    """
    data = path.read_bytes()
    stream = BytesIO(data)
    parts, walls = _header(stream)
    widths = (1, len(T01_GLOBALS), sum(map(len, parts.values())), 6 * len(walls))
    sample_bytes = sum(4 * width + 8 for width in widths)
    n, remainder = divmod(len(data) - stream.tell(), sample_bytes)
    if not n or remainder:
        raise ValueError("Missing or incomplete T01 samples or trailing bytes")

    records = [np.empty((n, width), dtype=np.float64) for width in widths]
    for i in range(n):
        for values in records:
            values[i] = np.frombuffer(_record(stream, 4 * values.shape[1]), ">f4")
    if not all(np.isfinite(values).all() for values in records):
        raise ValueError("Non-finite T01 sample")
    times, global_data, part_data, impulses = records
    time = times[:, 0]
    if time[0] != 0 or np.any(np.diff(time) <= 0):
        raise ValueError("T01 times must start at zero and increase strictly")

    globals_ = dict(zip(T01_GLOBALS, global_data.T, strict=True))
    if np.any(globals_["time_step"] <= 0):
        raise ValueError("Non-positive T01 solver time step")
    columns = iter(part_data.T)
    return History(
        time=time,
        globals=globals_,
        parts={
            part: {name: next(columns) for name in names}
            for part, names in parts.items()
        },
        walls={wall: impulses[:, 6 * i : 6 * (i + 1)] for i, wall in enumerate(walls)},
    )


def scaled_energy_terms(history: History, *, factor: float) -> dict[str, Floats]:
    """Scale the extensive global terms and restore work to the solver's net total."""
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("The T01 scale factor must be finite and positive")
    names = (
        "internal",
        "kinetic",
        "kinetic_rotation",
        "spring",
        "contact",
        "hourglass",
        "plastic_work",
        "external_work",
        "net_total",
        "added_mass",
        "mass",
    )
    with np.errstate(over="ignore", invalid="ignore"):
        terms = {name: history.globals[name] * factor for name in names}
        terms["solver_total"] = terms["net_total"] + terms["external_work"]
    if not all(np.isfinite(scaled).all() for scaled in terms.values()):
        raise ValueError("Non-finite scaled T01 energy term")
    return terms
