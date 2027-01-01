"""Turns a finished OpenCourant wedge run into a 2D axisymmetric ``Case``."""

from __future__ import annotations

import math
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
    validate,
)
from structbench.core.io import unit_factors
from ._convert_common import map_label_positions, trim_off_interval_end_frame

from ._files import LOG_NAME, STARTER_SUFFIX, animation_paths, history_path
from ._records import Deck, Floats, Ints, Wedge
from .anim import read_animation
from .evidence_reader import engine_ended_normally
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
#: Tolerance on a frame's time against the deck's clock.
_INTERVAL_RTOL = 1e-5
#: Tolerance on the mass and the energy ``T01`` starts with, against the deck's mesh
#: and the first frame. Single precision leaves 3.3e-8.
_START_RTOL = 1e-5

#: Animation vectors -> (canonical name, unit-factor key).
_VECTORS = {
    "Displacement": ("displacement", "length"),
    "Velocity": ("velocity", "velocity"),
    "Acceleration": ("acceleration", "acceleration"),
}
#: Animation element fields -> (canonical name, unit-factor key).
_SOLID = {
    "Stress": ("stress", "stress"),
    "Plastic Strain": ("effective_plastic_strain", "strain"),
}


class _Frame(NamedTuple):
    """One animation file on the ``(r, z)`` mesh, in the deck's units."""

    time: float
    node: dict[str, Floats]  # each of _VECTORS it holds -> (n_nodes, 2)
    #: Each of _SOLID it holds. Stress is (n_elem, 6): rr zz tt rz and two zeros.
    solid: dict[str, Floats]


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
    if error > _AXISYMMETRY_RTOL * np.abs(faces).max():
        raise ValueError("the wedge faces do not move as one axisymmetric body")
    return here[:, :2]


def _read_frame(
    path: Path, wedge: Wedge, required: set[str], stress_factor: float
) -> _Frame:
    """Read one animation file in the wedge's own order.

    Raises
    ------
    ValueError
        If the file is not of this wedge, lacks a required field or lost an
        element, or its response is not axisymmetric.
    """
    frame = read_animation(path)
    absent = required - {*frame.vectors, *frame.scalars, *frame.tensors}
    if absent:
        raise ValueError(f"{path.name} does not hold {sorted(absent)}")
    if set(frame.node_id.tolist()) != {*wedge.front.tolist(), *wedge.back.tolist()}:
        raise ValueError(f"{path.name} does not hold the deck's nodes and no others")
    front, back = (
        map_label_positions(face, frame.node_id, "node")
        for face in (wedge.front, wedge.back)
    )
    cells = map_label_positions(wedge.element_id, frame.element_id, "element")
    if len(cells) != len(frame.element_id) or not frame.alive.all():
        raise ValueError(f"{path.name} does not hold the deck's elements, all intact")
    corners = np.hstack([wedge.front[wedge.quads], wedge.back[wedge.quads]])
    bricks = corners[:, [0, 1, 5, 4, 3, 2, 6, 7]]  # as the deck lists them
    if not np.array_equal(frame.node_id[frame.connectivity[cells]], bricks):
        raise ValueError(f"{path.name}: an element does not join the deck's nodes")

    node = {
        name: _project(values, front, back, wedge.half_angle)
        for name, values in frame.vectors.items()
        if name in _VECTORS
    }
    deformed = wedge.coords + node["Displacement"]
    for rows in (front, back):
        x, y, z = frame.coords[rows].T
        gap = np.abs(np.stack([np.hypot(x, y), z], axis=-1) - deformed).max()
        if gap > _GEOMETRY_RTOL * np.abs(wedge.coords).max():
            raise ValueError(
                f"{path.name}: the coordinates are not the deck's mesh displaced"
            )

    # The wedge is centred on +x, so at mid-angle x is radial and y is hoop.
    xx, yy, zz, xy, yz, zx = frame.tensors["Stress"][cells].T
    shear = max(np.abs(xy).max(), np.abs(yz).max()) * stress_factor
    if shear > _MAX_OUT_OF_PLANE_SHEAR:
        raise ValueError(f"{path.name}: {shear:.3g} Pa shear out of the (r, z) plane")
    zero = np.zeros_like(xx)
    solid = {"Stress": np.stack([xx, zz, yy, zx, zero, zero], axis=-1)}
    if "Plastic Strain" in frame.scalars:
        solid["Plastic Strain"] = frame.scalars["Plastic Strain"][cells]
    return _Frame(frame.time, node, solid)


def _mass_and_energy(
    coords: Floats, quads: Ints, density: float, velocity: Floats
) -> tuple[float, float]:
    """The full rod's mass and kinetic energy, from its mesh and nodal velocities.

    As in OpenCourant, an element shares its mass equally among its corners.
    """
    r, z = np.moveaxis(coords[quads], -1, 0)
    twice_area = (r[:, 2] - r[:, 0]) * (z[:, 3] - z[:, 1]) - (r[:, 3] - r[:, 1]) * (
        z[:, 2] - z[:, 0]
    )
    mass = density * math.pi * r.mean(axis=1) * twice_area
    speed_squared = (velocity**2).sum(axis=1)[quads].mean(axis=1)
    return float(mass.sum()), float(mass @ speed_squared) / 2.0


def _read_globals(
    path: Path, deck: Deck, wedge: Wedge, frames: list[_Frame], to_si: dict[str, float]
) -> dict[str, Floats]:
    """The full rod's history at the frames, in SI.

    Raises
    ------
    ValueError
        If ``T01`` is not of this deck and these frames.
    """
    history = read_history(path)
    if (
        len(deck.wall_ids) != 1
        or deck.wall_ids != tuple(history.walls)
        or deck.part_ids != tuple(history.parts)
    ):
        raise ValueError(f"{path.name} is not of the deck's rod and its one wall")
    # Both files hold the solver's clock in single precision, so one instant
    # is the same number in each.
    time = np.array([frame.time for frame in frames])
    if not np.isin(time, history.time).all():
        raise ValueError(f"{path.name} has no sample at some animation frame")
    samples = np.searchsorted(history.time, time)

    revolution = wedge.revolution_factor
    energy = scaled_energy_terms(history, factor=revolution * to_si["energy"])
    kinetic = energy["kinetic"] + energy["kinetic_rotation"]
    mass = history.globals["mass"][0] * revolution * to_si["mass"]
    density = deck.facts.materials[0].density
    assert density is not None  # the reader refuses a deck without it
    expected = _mass_and_energy(
        wedge.coords * to_si["length"],
        wedge.quads,
        density,
        frames[0].node["Velocity"] * to_si["velocity"],
    )
    for start, ours, what in zip(
        (mass, kinetic[0]), expected, ("kg", "J of kinetic energy"), strict=True
    ):
        if not math.isclose(start, ours, rel_tol=_START_RTOL):
            raise ValueError(
                f"{path.name} starts with {start:.7g} {what}, but the deck's rod has "
                f"{ours:.7g} in the first frame"
            )

    # Sampled before it is differentiated: the slope between finer samples is not
    # the mean force between frames.
    impulse = history.walls[deck.wall_ids[0]][samples, 2]  # FNZ, on the wall
    return {
        "kinetic_energy": kinetic[samples],
        "internal_energy": energy["internal"][samples],
        "hourglass_energy": energy["hourglass"][samples],
        "total_energy": energy["solver_total"][samples],
        "plastic_dissipation": energy["plastic_work"][samples],
        "external_work": energy["external_work"][samples],
        "reaction_force_2_wall": -np.gradient(impulse, time)
        * revolution
        * to_si["force"],
    }


def _si(
    name: str, values: list[Floats] | Floats, factor: float = 1.0
) -> NDArray[np.float32]:
    """A field as the case stores it, or ``ValueError`` if it does not fit."""
    with np.errstate(over="ignore"):
        out = (np.asarray(values) * factor).astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} overflows single precision in SI units")
    return out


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
    A field the deck need not ask for is stored when every frame holds it.

    ``hourglass_energy`` is what the solver reports. For this element it is always
    zero, because the stabilisation work is part of the internal energy.
    ``reaction_force_2_wall`` is the slope of the wall's cumulative impulse over
    the neighbouring frames, positive when the wall pushes the rod. Its integral by
    the trapezoid rule is that impulse.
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
            its frames are not the deck's clock, a file is not of this deck, its
            response is not axisymmetric, or a value overflows.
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
        normal, revision = engine_ended_normally(case_dir, case_id)
        if not normal or not (case_dir / LOG_NAME).is_file():
            raise ValueError(f"{case_id}: {LOG_NAME} does not record a normal end")

        to_si = unit_factors(source_units)
        required = {"Displacement", "Velocity", "Stress"}
        if facts.materials[0].yield_table is not None:
            required.add("Plastic Strain")
        frames = [
            _read_frame(path, wedge, required, to_si["stress"])
            for path in animation_paths(case_dir, case_id)
        ]
        held = [frame.node.keys() | frame.solid.keys() for frame in frames]
        partial = set[str]().union(*(names ^ held[0] for names in held))
        if partial:
            raise ValueError(f"{case_id}: only some frames hold {sorted(partial)}")

        written = np.array([frame.time for frame in frames])
        keep = trim_off_interval_end_frame(written, case_id)
        frames, time = frames[:keep], written[:keep]
        interval, end = deck.field_interval, facts.end_time / to_si["time"]
        if (
            keep < 2
            or not np.allclose(
                time, interval * np.arange(keep), rtol=_INTERVAL_RTOL, atol=0.0
            )
            or abs(time[-1] - end) >= interval / 2.0
            or written[-1] >= end + interval / 2.0
        ):
            raise ValueError(
                f"{case_id}: the animation files do not cover the run to {end:g} at "
                f"the deck's interval of {interval:g}"
            )
        series = _read_globals(
            history_path(case_dir, case_id), deck, wedge, frames, to_si
        )

        part = facts.parts[0]
        case = Case(
            metadata=Metadata(
                case_id=case_id,
                dimension=2,
                provenance=Provenance("OpenCourant", revision, generation_date),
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
                    field: _si(field, [f.node[name] for f in frames], to_si[unit])
                    for name, (field, unit) in _VECTORS.items()
                    if name in frames[0].node
                },
                element={
                    "solid": {
                        field: _si(field, [f.solid[name] for f in frames], to_si[unit])
                        for name, (field, unit) in _SOLID.items()
                        if name in frames[0].solid
                    }
                },
                globals_={name: _si(name, values) for name, values in series.items()},
            ),
        )
        validate(case)
        return case
