"""Turns a finished OpenCourant wedge run into a 2D axisymmetric ``Case``."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from structbench.core import (
    Case,
    ElementBlock,
    Material,
    MaterialInput,
    Metadata,
    Nodes,
    Provenance,
    Response,
    unit_factors,
    validate,
)
from structbench.core.io._common import (
    map_label_positions,
    trim_off_interval_end_frame,
)

from ._files import LOG_NAME, STARTER_SUFFIX, animation_paths, history_path
from ._records import Floats, Ints, Wedge
from .anim import read_animation
from .input import read_deck
from .t01 import read_history, scaled_energy_terms

#: Largest departure from axisymmetry, relative to a field's peak in the frame.
#: A 12x96 rod at 150 m/s reaches 5.6e-8, in velocity.
_AXISYMMETRY_RTOL = 1e-4
#: Largest gap between a frame's coordinates and the deck's mesh plus the
#: displacement, relative to the rod's size. Single precision leaves 5.2e-8.
_GEOMETRY_RTOL = 1e-6
#: Largest shear out of the ``(r, z)`` plane [Pa]. The same rod reaches 1.2e-3.
_MAX_OUT_OF_PLANE_SHEAR = 2e5
#: Tolerance on the first frame interval against the deck's.
_INTERVAL_RTOL = 1e-5

#: Animation vectors -> (canonical name, unit-factor key).
_VECTORS = {
    "Displacement": ("displacement", "length"),
    "Velocity": ("velocity", "velocity"),
    "Acceleration": ("acceleration", "acceleration"),
}
_REQUIRED = {"Displacement", "Velocity", "Stress", "Plastic Strain"}

_COMMIT = re.compile(r"CommitID: *([0-9a-f]{12})")
#: Only the engine counts cycles. When an energy error or a NaN stops it early,
#: ``USER BREAK`` stands between these two lines.
_NORMAL_END = re.compile(r"NORMAL TERMINATION\s+TOTAL NUMBER OF CYCLES")
#: A step below the minimum prints ``**ERROR``, and then the normal end.
_ERROR = re.compile(r"[1-9]\d* ERROR\(S\)|\*\* ?ERROR|ERROR TERMINATION")


class _Frame(NamedTuple):
    """One animation file on the ``(r, z)`` mesh, in the deck's units."""

    time: float
    node: dict[str, Floats]  # animation vector -> (n_nodes, 2)
    stress: Floats  # (n_elem, 6), rr zz tt rz and two zeros
    plastic_strain: Floats  # (n_elem,)


def _project(values: Floats, front: Ints, back: Ints, half_angle: float) -> Floats:
    """``(r, z)`` components on the front face of a vector at every node.

    Raises
    ------
    ValueError
        If the faces disagree or a node moves around the axis.
    """
    cos, sin = math.cos(half_angle), math.sin(half_angle)
    faces = []
    for rows, side in ((front, -1.0), (back, 1.0)):
        x, y, axial = values[rows].T
        hoop = y * cos - side * x * sin
        faces.append(np.stack([x * cos + side * y * sin, axial, hoop], axis=-1))
    here, there = faces
    error = max(np.abs(here - there).max(), np.abs(here[:, 2]).max())
    if error > _AXISYMMETRY_RTOL * np.abs(values).max():
        raise ValueError("the wedge faces do not move as one axisymmetric body")
    return here[:, :2]


def _read_frame(path: Path, wedge: Wedge, stress_factor: float) -> _Frame:
    """Read one animation file in the wedge's own order.

    Raises
    ------
    ValueError
        If the file is not of this wedge, lacks a field or lost an element, or
        its response is not axisymmetric.
    """
    frame = read_animation(path)
    absent = _REQUIRED - {*frame.vectors, *frame.scalars, *frame.tensors}
    if absent:
        raise ValueError(f"{path.name} does not hold {sorted(absent)}")
    front, back = (
        map_label_positions(face, frame.node_id, "node")
        for face in (wedge.front, wedge.back)
    )
    cells = map_label_positions(wedge.element_id, frame.element_id, "element")
    if len(cells) != len(frame.element_id) or not frame.alive.all():
        raise ValueError(f"{path.name} does not hold the deck's elements, all intact")

    node = {
        name: _project(values, front, back, wedge.half_angle)
        for name, values in frame.vectors.items()
        if name in _VECTORS
    }
    deformed = wedge.coords + node["Displacement"]
    for rows in (front, back):
        x, y, z = frame.coords[rows].T
        gap = np.abs(np.stack([np.hypot(x, y), z], axis=-1) - deformed).max()
        if gap > _GEOMETRY_RTOL * wedge.coords.max():
            raise ValueError(
                f"{path.name}: the coordinates are not the deck's mesh displaced"
            )

    # The wedge is centred on +x, so at mid-angle x is radial and y is hoop.
    xx, yy, zz, xy, yz, zx = frame.tensors["Stress"][cells].T
    shear = max(np.abs(xy).max(), np.abs(yz).max()) * stress_factor
    if shear > _MAX_OUT_OF_PLANE_SHEAR:
        raise ValueError(f"{path.name}: {shear:.3g} Pa shear out of the (r, z) plane")
    zero = np.zeros_like(xx)
    return _Frame(
        time=frame.time,
        node=node,
        stress=np.stack([xx, zz, yy, zx, zero, zero], axis=-1),
        plastic_strain=frame.scalars["Plastic Strain"][cells],
    )


def _si(values: list[Floats] | Floats, factor: float) -> NDArray[np.float32]:
    return (np.asarray(values) * factor).astype(np.float32)


def _material(material: MaterialInput) -> Material:
    params: dict[str, Any] = {
        "density": material.density,
        "youngs_modulus": material.youngs_modulus,
        "poisson_ratio": material.poisson_ratio,
    }
    if material.yield_table is not None:
        params["yield_table"] = [list(column) for column in material.yield_table]
    return Material(
        material.material_id, "OPENCOURANT", params, material.canonical_model
    )


@dataclass(frozen=True)
class OpenCourantCaseConverter:
    """Converts the deck, ``T01``, the ``Annn`` files and ``runner.log``.

    The case is the wedge's front face in ``(r, z)``. Energies and the wall force
    are for the full revolution.

    Every frame is the solver's own, the first too. OpenCourant writes it after
    the wall has acted, so nodes that start on the wall are already at rest there.

    ``hourglass_energy`` is what the solver reports. For this element it is always
    zero, because the stabilisation work is part of the internal energy.
    ``reaction_force_2_wall`` is the slope of the wall's cumulative impulse over
    the neighbouring history samples, positive when the wall pushes the rod.
    """

    def is_convertible(self, case_dir: Path, case_id: str | None = None) -> bool:
        name = case_id or case_dir.name
        files = (
            case_dir / f"{name}{STARTER_SUFFIX}",
            history_path(case_dir, name),
            case_dir / LOG_NAME,
        )
        return all(file.is_file() for file in files) and bool(
            animation_paths(case_dir, name)
        )

    def convert_to_case(
        self,
        case_dir: Path,
        *,
        source_units: str,
        dimension: int,
        case_id: str,
        dataset_id: str | None = None,
        generation_date: str = "unknown",
    ) -> Case:
        """Read a run that ended normally into a validated case.

        Raises
        ------
        ValueError
            If the deck is not a supported wedge, the run did not end normally,
            its clock is not uniform, or its response is not axisymmetric.
        """
        if dimension != 2:
            raise ValueError(f"an OpenCourant wedge is a 2D case, not {dimension}D")
        deck_name = f"{case_id}{STARTER_SUFFIX}"
        deck_text = (case_dir / deck_name).read_text(encoding="utf-8")
        deck = read_deck(deck_text, source_units=source_units)
        facts, wedge = deck.facts, deck.wedge
        if wedge is None or facts.unparsable:
            raise ValueError(
                f"{deck_name} is not a supported wedge: {sorted(facts.unparsable)}"
            )
        if deck.field_interval is None or facts.end_time is None:
            raise ValueError(f"{deck_name} does not request animation files")
        log = (case_dir / LOG_NAME).read_text(encoding="utf-8", errors="replace")
        if _ERROR.search(log) or not _NORMAL_END.search(log):
            raise ValueError(f"{case_id}: {LOG_NAME} does not record a normal end")

        to_si = unit_factors(source_units)
        frames = [
            _read_frame(path, wedge, to_si["stress"])
            for path in animation_paths(case_dir, case_id)
        ]
        time = np.array([frame.time for frame in frames])
        keep = trim_off_interval_end_frame(time, case_id)
        frames, time = frames[:keep], time[:keep]
        interval = deck.field_interval
        if (
            keep < 2
            or not np.allclose(time[:2], (0, interval), rtol=_INTERVAL_RTOL, atol=0)
            or facts.end_time / to_si["time"] - time[-1] >= interval
        ):
            raise ValueError(
                f"{case_id}: the animation files do not cover the run at the deck's "
                f"interval of {interval:g}"
            )

        history = read_history(history_path(case_dir, case_id))
        # Both files hold the solver's clock in single precision, so one instant
        # is the same number in each.
        if not np.isin(time, history.time).all():
            raise ValueError(f"{case_id}: T01 has no sample at some animation frame")
        if len(deck.wall_ids) != 1 or deck.wall_ids != tuple(history.walls):
            raise ValueError(f"{case_id}: T01 is not of a rod that strikes one wall")
        samples = np.searchsorted(history.time, time)
        revolution = wedge.revolution_factor
        energy = scaled_energy_terms(history, factor=revolution * to_si["energy"])
        impulse = history.walls[deck.wall_ids[0]][:, 2]  # FNZ, on the wall
        force = -np.gradient(impulse, history.time) * revolution * to_si["force"]
        series = {
            "kinetic_energy": energy["kinetic"] + energy["kinetic_rotation"],
            "internal_energy": energy["internal"],
            "hourglass_energy": energy["hourglass"],
            "total_energy": energy["solver_total"],
            "plastic_dissipation": energy["plastic_work"],
            "external_work": energy["external_work"],
            "reaction_force_2_wall": force,
        }

        part = facts.parts[0]
        commit = _COMMIT.search(log)
        case = Case(
            metadata=Metadata(
                case_id=case_id,
                dimension=2,
                provenance=Provenance(
                    "OpenCourant", commit[1] if commit else "unknown", generation_date
                ),
                source_units=source_units,
                source_deck=deck_text,
                dataset_id=dataset_id,
            ),
            nodes=Nodes(coords=wedge.coords * to_si["length"], node_id=wedge.front),
            elements={
                "solid": ElementBlock(
                    connectivity=wedge.quads,
                    element_id=wedge.element_id,
                    part_id=np.full(len(wedge.element_id), part.part_id, np.int64),
                )
            },
            materials=[_material(material) for material in facts.materials],
            response=Response(
                time=time * to_si["time"],
                node={
                    canonical: _si([frame.node[name] for frame in frames], to_si[unit])
                    for name, (canonical, unit) in _VECTORS.items()
                    if name in frames[0].node
                },
                element={
                    "solid": {
                        "stress": _si([f.stress for f in frames], to_si["stress"]),
                        "effective_plastic_strain": _si(
                            [f.plastic_strain for f in frames], 1.0
                        ),
                    }
                },
                globals_={
                    name: values[samples].astype(np.float32)
                    for name, values in series.items()
                },
            ),
        )
        validate(case)
        return case
