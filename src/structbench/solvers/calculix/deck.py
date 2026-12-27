"""Writes the CalculiX input of a rod that strikes a rigid wall end on.

The rod is the thin tied wedge that ``input.py`` reads: its axis on ``z``, one
element thick, symmetric about ``y = 0``, falling onto a fixed block whose top is
``z = 0``. A dataset's ``problem.py`` imports this module by name (ADR-0082).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

#: Contact stiffness over Young's modulus [1/mm].
_CONTACT_STIFFNESS = 50.0
#: The wall's half-width and depth over the rod's radius.
_WALL_REACH, _WALL_DEPTH = 2.4, 0.1
_WALL_CELLS = 3  # along each side
_PER_LINE = 16  # labels per data line in a set


def num(x: float) -> str:
    """``x`` in at most 20 characters, which is all CalculiX reads of a number."""
    return f"{float(x):.13g}"


def _rows(rows: Iterable[Sequence[int]]) -> str:
    return "".join(", ".join(map(str, row)) + "\n" for row in rows)


def _node_set(name: str, labels: Sequence[int]) -> str:
    lines = [labels[k : k + _PER_LINE] for k in range(0, len(labels), _PER_LINE)]
    return f"*NSET, NSET={name}\n" + _rows(lines)


def _equality(a: int, b: int, dof: int) -> str:
    return f"2\n{a}, {dof}, 1.0, {b}, {dof}, -1.0\n"


@dataclass(frozen=True, kw_only=True)
class RodImpact:
    """A rod, its material, its mesh and its clock, in one consistent unit system.

    Lengths are in mm, because the contact stiffness is ``50 E`` per mm.

    Parameters
    ----------
    n_r, n_z : int
        Elements across the radius and along the length.
    plastic : sequence of (stress, plastic strain)
        The isotropic hardening curve.
    v0 : float
        Speed towards the wall.
    end_time, output_interval : float
        The run's length, a whole number of output intervals.
    dt_safety : float
        The largest increment, as a fraction of the time a sound wave takes to
        cross the wedge's shortest edge.
    """

    radius: float
    length: float
    n_r: int
    n_z: int
    youngs: float
    poisson: float
    density: float
    plastic: Sequence[tuple[float, float]]
    v0: float
    end_time: float
    output_interval: float
    wedge_angle_deg: float = 2.0
    dt_safety: float = 0.25

    def __post_init__(self) -> None:
        for name in (
            *("radius", "length", "youngs", "density", "v0"),
            *("end_time", "output_interval", "dt_safety"),
        ):
            if not 0.0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be positive and finite")
        if not -1.0 < self.poisson < 0.5:
            raise ValueError("poisson must lie between -1 and 0.5")
        if not 0.0 < self.wedge_angle_deg < 90.0:
            raise ValueError("wedge_angle_deg must lie between 0 and 90")
        if self.n_r < 2 or self.n_z < 1:
            raise ValueError("the mesh needs n_r >= 2 and n_z >= 1")
        if not self.plastic:
            raise ValueError("plastic needs at least one (stress, strain) row")
        intervals = self.end_time / self.output_interval
        if self.n_intervals < 1 or not math.isclose(
            intervals, self.n_intervals, rel_tol=1e-9
        ):
            raise ValueError("end_time must be a whole number of output intervals")

    @property
    def n_intervals(self) -> int:
        return round(self.end_time / self.output_interval)

    @property
    def increments_per_output(self) -> int:
        """The fewest equal increments of an output interval that are short enough."""
        nu = self.poisson
        stiffness = self.youngs * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
        wave_speed = math.sqrt(stiffness / self.density)
        chord = 2.0 * self.radius / self.n_r * math.sin(self._half_angle)
        longest = self.dt_safety * min(chord, self.length / self.n_z) / wave_speed
        return math.ceil(self.output_interval / longest * (1.0 - 1e-12))

    @property
    def _half_angle(self) -> float:
        return math.radians(self.wedge_angle_deg) / 2.0

    def input_deck(self) -> str:
        """The input file's text, the same for the same values."""
        per_output = self.increments_per_output
        return "".join(
            [
                "*HEADING\nA rod on a rigid wall, as a tied axisymmetric wedge\n",
                self._mesh(),
                self._materials_and_contact(),
                self._constraints(),
                "*INITIAL CONDITIONS, TYPE=VELOCITY\n",
                f"ROD_NODES, 3, {num(-self.v0)}\n",
                # Twice the increments needed, so the end time ends the run.
                f"*STEP, NLGEOM, INC={2 * per_output * self.n_intervals}\n",
                "*DYNAMIC, EXPLICIT, DIRECT\n",
                f"{num(self.output_interval / per_output)}, {num(self.end_time)}\n",
                f"*NODE FILE, FREQUENCY={per_output}\nU, V, A\n",
                f"*EL PRINT, ELSET=ROD, FREQUENCY={per_output}\nS, PEEQ\n",
                f"*EL PRINT, ELSET=ROD, TOTALS=ONLY, FREQUENCY={per_output}\n",
                "ELSE, ELKE\n",
                f"*NODE PRINT, NSET=WALL_NODES, TOTALS=ONLY, FREQUENCY={per_output}\n",
                "RF\n*END STEP\n",
            ]
        )

    # A row of nodes is the axis node, then a front and a back node per ring.

    def _pair(self, i: int, j: int) -> tuple[int, int]:
        """The front and the back node of ring ``i`` (from 1) in row ``j``."""
        front = 2 * i + j * (2 * self.n_r + 1)
        return front, front + 1

    def _axis(self, j: int) -> int:
        return 1 + j * (2 * self.n_r + 1)

    def _pairs(self) -> list[tuple[int, int]]:
        rings, rows = range(1, self.n_r + 1), range(self.n_z + 1)
        return [self._pair(i, j) for j in rows for i in rings]

    def _mesh(self) -> str:
        n_r, n_z = self.n_r, self.n_z
        nodes: list[tuple[float, float, float]] = []
        cos, sin = math.cos(self._half_angle), math.sin(self._half_angle)
        for j in range(n_z + 1):
            z = self.length * j / n_z
            nodes.append((0.0, 0.0, z))
            for i in range(1, n_r + 1):
                r = self.radius * i / n_r
                nodes += [(r * cos, -r * sin, z), (r * cos, r * sin, z)]
        n_rod_nodes = len(nodes)

        axis_column, body = [], []
        for j in range(n_z):
            label = 1 + j * n_r
            ends = [(self._axis(k), *self._pair(1, k)) for k in (j, j + 1)]
            axis_column.append((label, *ends[0], *ends[1]))
            for i in range(1, n_r):
                corners = []
                for k in (j, j + 1):
                    (a, b), (c, d) = self._pair(i, k), self._pair(i + 1, k)
                    corners += [a, c, d, b]
                body.append((label + i, *corners))

        side = _WALL_CELLS + 1
        reach = _WALL_REACH * self.radius
        ticks = [reach * (2 * k / _WALL_CELLS - 1) for k in range(side)]
        nodes += [
            (x, y, z)
            for z in (-_WALL_DEPTH * self.radius, 0.0)
            for y in ticks
            for x in ticks
        ]
        wall = []
        for cell in range(_WALL_CELLS**2):
            y, x = divmod(cell, _WALL_CELLS)
            a = n_rod_nodes + 1 + x + y * side
            base = (a, a + 1, a + 1 + side, a + side)
            label = n_r * n_z + 1 + cell
            wall.append((label, *base, *(n + side**2 for n in base)))

        return "".join(
            [
                "*NODE\n",
                *(
                    f"{label}, {num(x)}, {num(y)}, {num(z)}\n"
                    for label, (x, y, z) in enumerate(nodes, 1)
                ),
                "*ELEMENT, TYPE=C3D6, ELSET=ROD\n" + _rows(axis_column),
                "*ELEMENT, TYPE=C3D8I, ELSET=ROD\n" + _rows(body),
                "*ELEMENT, TYPE=C3D8, ELSET=WALL\n" + _rows(wall),
                _node_set("ROD_NODES", range(1, n_rod_nodes + 1)),
                _node_set("AXIS", [self._axis(j) for j in range(n_z + 1)]),
                _node_set("WALL_NODES", range(n_rod_nodes + 1, len(nodes) + 1)),
                f"*ELSET, ELSET=ROD_FACE, GENERATE\n1, {n_r}, 1\n",
                "*SURFACE, NAME=ROD_SURF, TYPE=ELEMENT\nROD_FACE, S1\n",
                "*SURFACE, NAME=WALL_SURF, TYPE=ELEMENT\nWALL, S2\n",
            ]
        )

    def _materials_and_contact(self) -> str:
        elastic = (
            f"*ELASTIC\n{num(self.youngs)}, {num(self.poisson)}\n"
            f"*DENSITY\n{num(self.density)}\n"
        )
        curve = "".join(f"{num(s)}, {num(e)}\n" for s, e in self.plastic)
        return (
            f"*MATERIAL, NAME=ROD\n{elastic}*PLASTIC\n{curve}"
            "*SOLID SECTION, ELSET=ROD, MATERIAL=ROD\n"
            f"*MATERIAL, NAME=WALLMAT\n{elastic}"
            "*SOLID SECTION, ELSET=WALL, MATERIAL=WALLMAT\n"
            "*SURFACE INTERACTION, NAME=SMOOTH\n"
            "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n"
            f"{num(_CONTACT_STIFFNESS * self.youngs)}, 0.0\n"
            "*CONTACT PAIR, INTERACTION=SMOOTH, TYPE=SURFACE TO SURFACE\n"
            "ROD_SURF, WALL_SURF\n"
        )

    def _constraints(self) -> str:
        """Each face slides in its own plane, and each pair moves as one ring."""
        pairs, slope = self._pairs(), math.tan(self._half_angle)
        slide = [
            f"2\n{node}, 2, 1.0, {node}, 1, {num(coefficient)}\n"
            for front, back in pairs
            for node, coefficient in ((front, slope), (back, -slope))
        ]
        tie = [_equality(front, back, dof) for front, back in pairs for dof in (1, 3)]
        return (
            "*EQUATION\n"
            + "".join(slide + tie)
            + "*BOUNDARY\nAXIS, 1, 2, 0.0\nWALL_NODES, 1, 3, 0.0\n"
        )
