"""Reads ``Annn``, OpenCourant's binary animation files."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ._records import Animation, Floats, Ints


class _Reader:
    """Consume the big-endian stream in file order, without record delimiters."""

    def __init__(self, data: bytes) -> None:
        self.remaining = memoryview(data)

    def take(self, size: int) -> memoryview:
        if size < 0:
            raise ValueError("Negative animation block size")
        if size > len(self.remaining):
            raise ValueError("Truncated animation file")
        block = self.remaining[:size]
        self.remaining = self.remaining[size:]
        return block

    def ints(self, count: int) -> Ints:
        return np.frombuffer(self.take(4 * count), ">i4").astype(np.int64)

    def counts(self, count: int) -> list[int]:
        values = self.ints(count)
        if (values < 0).any():
            raise ValueError("Negative animation block count")
        return values.tolist()

    def floats(self, count: int) -> Floats:
        values = np.frombuffer(self.take(4 * count), ">f4")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite animation data")
        return values.astype(np.float64)

    def field_names(self, count: int) -> list[str]:
        labels = np.frombuffer(self.take(81 * count), "S81")
        names = [label.rstrip(b" \0").decode("ascii").lstrip(" ") for label in labels]
        if not all(name.isprintable() for name in names):
            raise ValueError("Non-printable animation field name")
        if "" in names or len(set(names)) != count:
            raise ValueError("Missing or duplicate animation field name")
        return names

    def fields(self, count: int, rows: int, width: int) -> dict[str, Floats]:
        names = self.field_names(count)
        shape = (rows,) if width == 1 else (rows, width)
        return {name: self.floats(rows * width).reshape(shape) for name in names}

    def hierarchy(self) -> None:
        (subsets,) = self.counts(1)
        for _ in range(subsets):
            self.take(50 + 4)  # name and parent
            for _ in range(4):  # child subsets, then 2D, 3D and 1D parts
                (count,) = self.counts(1)
                self.take(4 * count)
        materials, properties = self.counts(2)
        for count in (materials, properties):
            self.take(50 * count)  # names
            self.take(4 * count)  # ids


def _connectivity(reader: _Reader, count: int, width: int, nodes: int) -> Ints:
    indices = reader.ints(width * count).reshape(count, width)
    if (indices < 0).any() or (indices >= nodes).any():
        raise ValueError("Animation connectivity index out of range")
    return indices


def read_animation(path: Path) -> Animation:
    """Read a numbered solid frame, excluding rigid-wall display geometry.

    Raises
    ------
    ValueError
        If the frame is malformed, incomplete or contains unsupported elements.
    """
    reader = _Reader(path.read_bytes())
    if reader.ints(1)[0] != 21548:
        raise ValueError("Invalid animation magic")
    time = float(reader.floats(1)[0])
    if time < 0.0 or not math.isfinite(time):
        raise ValueError("Invalid animation time")
    reader.take(3 * 81)  # titles
    mass, numbered, solids, lines, hierarchy, *extra = reader.counts(10)
    if (
        mass > 1
        or not numbered == solids == hierarchy == 1
        or lines
        or extra != [0, 1, 0, 0, 0]
    ):
        raise ValueError("Unsupported animation layout")

    nodes, faces, parts, nodal, surface, vectors, tensors, skews = reader.counts(8)
    reader.take(12 * skews)
    coords = reader.floats(3 * nodes).reshape(nodes, 3)
    face_nodes = _connectivity(reader, faces, 4, nodes)
    reader.take(faces)  # face status
    reader.take((4 + 50) * parts)  # last face and name per part
    reader.take(6 * nodes)  # packed normals
    reader.field_names(nodal)
    reader.field_names(surface)
    reader.floats(nodes * nodal + faces * surface)
    node_vectors = reader.fields(vectors, nodes, 3)
    reader.field_names(tensors)
    reader.floats(3 * faces * tensors)
    if mass:
        reader.floats(faces + nodes)
    node_id = reader.ints(nodes)
    face_id = reader.ints(faces)
    reader.take(12 * parts)  # subset, material and property ids
    if (node_id < 0).any():
        raise ValueError("Negative animation node id")
    real = node_id > 0
    model_ids = node_id[real]
    if np.unique(model_ids).size != model_ids.size:
        raise ValueError("Duplicate animation node id")
    if face_id.any() or real[face_nodes].any():
        raise ValueError("Unsupported shell elements in solid animation")

    elements, parts, scalars, tensors = reader.counts(4)
    if not elements:
        raise ValueError("No solids in animation")
    connectivity = _connectivity(reader, elements, 8, nodes)
    if not real[connectivity].all():
        raise ValueError("Solid references a display node")
    rows = np.cumsum(real, dtype=np.int64) - 1
    status = np.frombuffer(reader.take(elements), "u1")
    if (status > 1).any():
        raise ValueError("Invalid solid status")
    reader.take((4 + 50) * parts)
    element_scalars = reader.fields(scalars, elements, 1)
    # The binary order is already xx, yy, zz, xy, yz, zx.
    element_tensors = reader.fields(tensors, elements, 6)
    if mass:
        reader.floats(elements)
    element_id = reader.ints(elements)
    if (element_id <= 0).any() or np.unique(element_id).size != elements:
        raise ValueError("Invalid or duplicate animation element id")
    reader.take(12 * parts)
    reader.hierarchy()
    if reader.remaining:
        raise ValueError("Trailing bytes after animation hierarchy")

    return Animation(
        time=time,
        node_id=model_ids,
        coords=coords[real],
        vectors={name: values[real] for name, values in node_vectors.items()},
        element_id=element_id,
        connectivity=rows[connectivity],
        alive=status.astype(np.bool_),
        scalars=element_scalars,
        tensors=element_tensors,
    )
