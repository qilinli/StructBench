"""What the OpenCourant file readers return, in the deck's units."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from structbench.core import InputFacts

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

#: The last of the 23 globals is the energy stores' sum less the external
#: work. Dropping it as unnamed loses ``net_total``.
T01_GLOBALS = (
    *("internal", "kinetic", "momentum_x", "momentum_y", "momentum_z", "mass"),
    *("time_step", "kinetic_rotation", "external_work", "spring", "contact"),
    *("hourglass", "contact_elastic", "contact_friction", "contact_damping"),
    *("plastic_work", "added_mass", "added_mass_percent", "mass_in", "mass_out"),
    *("energy_in", "energy_out", "net_total"),
)


@dataclass(frozen=True, eq=False)
class Wedge:
    """The specimen as a 2D ``(r, z)`` mesh of the wedge's front face.

    The wedge is centred on ``+x``. Its cut faces are at ``-half_angle`` (front)
    and ``+half_angle`` (back), so ``x`` is radial and ``y`` is hoop at mid-angle.
    """

    half_angle: float
    front: Ints
    back: Ints
    coords: Floats
    element_id: Ints
    quads: Ints

    @property
    def revolution_factor(self) -> float:
        """Full revolution over wedge volume, for faces that are flat chords."""
        return 2.0 * math.pi / math.sin(2.0 * self.half_angle)


@dataclass(frozen=True, eq=False)
class Deck:
    """A deck's facts and what the evidence and the case need from it.

    A clock field is ``None`` when the deck does not set it.
    """

    facts: InputFacts
    wedge: Wedge | None
    part_ids: tuple[int, ...]
    wall_ids: tuple[int, ...]
    field_interval: float | None
    history_interval: float | None
    fixed_dt: float | None


@dataclass(frozen=True, eq=False)
class History:
    """The ``T01`` file."""

    time: Floats
    globals: Mapping[str, Floats]
    parts: Mapping[int, Mapping[str, Floats]]
    walls: Mapping[int, Floats]


@dataclass(frozen=True, eq=False)
class Animation:
    """One ``Annn`` file: solids only, display nodes (id 0) left out."""

    time: float
    node_id: Ints
    coords: Floats
    vectors: Mapping[str, Floats]
    element_id: Ints
    connectivity: Ints
    alive: NDArray[np.bool_]
    scalars: Mapping[str, Floats]
    tensors: Mapping[str, Floats]
