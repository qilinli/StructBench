"""What the OpenCourant file readers return, in the deck's units."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from structbench.core import EvidenceRequestAudit, InputFacts

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

#: The 23 global variables of a T01 sample, in file order. The last has no name in
#: OpenCourant's own CSV: it is the energy stores' sum less the external work.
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

    half_angle: float  # [rad]
    front: Ints  # (n_nodes,) labels, ascending
    back: Ints  # (n_nodes,) each front node's partner; an axis node is its own
    coords: Floats  # (n_nodes, 2) of ``front``
    element_id: Ints  # (n_elem,) labels, ascending
    #: (n_elem, 4) rows of ``front``: inner bottom, outer bottom, outer top, inner top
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
    wedge: Wedge | None  # None when the specimen is not a supported wedge
    part_ids: tuple[int, ...]  # the specimen's parts; tools and walls are not in it
    wall_ids: tuple[int, ...]  # /RWALL
    field_interval: float | None  # /ANIM/DT
    history_interval: float | None  # /TFILE
    fixed_dt: float | None  # /DTIX
    audit: EvidenceRequestAudit


@dataclass(frozen=True, eq=False)
class History:
    """The ``T01`` file."""

    time: Floats  # (n,)
    globals: Mapping[str, Floats]  # every name in T01_GLOBALS -> (n,)
    parts: Mapping[int, Mapping[str, Floats]]  # part id -> global's name -> (n,)
    walls: Mapping[int, Floats]  # wall id -> (n, 6) impulses, normal then tangential


@dataclass(frozen=True, eq=False)
class Animation:
    """One ``Annn`` file: solids only, display nodes (id 0) left out."""

    time: float
    node_id: Ints  # (n_nodes,)
    coords: Floats  # (n_nodes, 3), deformed
    vectors: Mapping[str, Floats]  # name -> (n_nodes, 3)
    element_id: Ints  # (n_elem,)
    connectivity: Ints  # (n_elem, 8) rows of ``node_id``
    alive: NDArray[np.bool_]  # (n_elem,)
    scalars: Mapping[str, Floats]  # name -> (n_elem,)
    tensors: Mapping[str, Floats]  # name -> (n_elem, 6), xx yy zz xy yz zx
