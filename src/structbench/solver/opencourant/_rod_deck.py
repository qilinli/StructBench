"""Writes the OpenCourant deck of a rod that strikes a rigid wall end on.

The rod is the thin wedge that ``input.py`` reads: its axis on ``z``, one element
thick, centred on ``+x``, its lower end at ``z = 0`` and falling onto a plane just
below. A dataset's ``problem.py`` imports this module by name (ADR-0082).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ._files import ENGINE_HEADER, RUN_NAME, join_decks

#: How near the wall a node must start to be able to touch it [mm].
_WALL_SEARCH = 0.2
#: What the gap to the wall must stay below, as a share of the rod's length.
_MAX_GAP_SHARE = 0.01
#: Steps the run goes on after ``end_time``. ``T01`` lacks its last sample without.
_EXTRA_STEPS = 4
_PER_LINE = 10  # labels per data line in a group
_RULER = (
    "#---1----|----2----|----3----|----4----|----5----|"
    "----6----|----7----|----8----|----9----|---10----|\n"
)

# Written as they are in every deck. A blank or zero field takes the default.
_CONTROL = f"""\
/ANALY
#    N2D3D             IPARITH      ISUB
         0                   0         0
/SPMD
#   DOMDEC     Nproc              Dkword             Nthread
         0         0                   0                   1
{_RULER}"""
_HISTORY = f"""\
{_RULER}/TH/PART/1
rod
#      var
{"".join(f"{v:<10}" for v in "IE KE XMOM YMOM ZMOM MASS HE RKE RIE PW".split())}
#      Obj
         1
/TH/RWALL/2
wall
#      var
{"".join(f"{v:<10}" for v in "FNX FNY FNZ FTX FTY FTZ".split())}
#      Obj
         1
"""


def _card(**fields: float) -> str:
    """A line of field names and one of values: an int fills 10 columns, a float 20."""
    widths = [10 if isinstance(value, int) else 20 for value in fields.values()]
    names = "".join(f"{n:>{w}}" for n, w in zip(fields, widths, strict=True))
    values = (f"{v:>{w}.13g}" for v, w in zip(fields.values(), widths, strict=True))
    return f"#{names[1:]}\n{''.join(values)}\n"


def _coordinate(x: float) -> str:
    return f"{x:>20.14f}"


def _rows(rows: Iterable[Sequence[int]]) -> str:
    return "".join("".join(f"{n:>10}" for n in row) + "\n" for row in rows)


def _group(label: int, name: str, nodes: Sequence[int]) -> str:
    lines = [nodes[k : k + _PER_LINE] for k in range(0, len(nodes), _PER_LINE)]
    return f"/GRNOD/NODE/{label}\n{name}\n" + _rows(lines)


def _fixed(label: int, translations: str, skew: int, group: int) -> str:
    return (
        f"/BCS/{label}\nbc{label}\n#  Tra rot   skew_ID  grnod_ID\n"
        f"   {translations} 000{skew:>10}{group:>10}\n"
    )


def _is_multiple(whole: float, part: float) -> bool:
    count = round(whole / part)
    return count >= 1 and math.isclose(whole / part, count, rel_tol=1e-9)


@dataclass(frozen=True, kw_only=True)
class RodImpact:
    """A rod, its material, its mesh and its clock, in g, mm and ms.

    Parameters
    ----------
    n_r, n_z : int
        Elements across the radius and along the length.
    yield_stress, hardening : float
        The flow stress is ``yield_stress + hardening * p`` at plastic strain ``p``.
        A yield stress the run never reaches makes the rod elastic.
    v0 : float
        Speed towards the wall.
    end_time, output_interval : float
        The last output instant, a whole number of output intervals.
    time_step : float
        The fixed step. It must stay below the stable one for the whole run.
        OpenCourant writes on a uniform clock only when it and ``output_interval``
        are exact binary fractions and the interval is a whole number of steps.
        On other clocks a frame can come a step late, and the last can be missing.
    initial_gap : float
        How far below the rod the wall is at the start, 1 um unless given. With no
        gap the wall stops the rod's face before OpenCourant writes the first frame,
        which then lacks the start velocity there and its kinetic energy.
    """

    radius: float
    length: float
    n_r: int
    n_z: int
    youngs: float
    poisson: float
    density: float
    yield_stress: float
    hardening: float
    v0: float
    end_time: float
    output_interval: float
    time_step: float
    wedge_angle_deg: float = 2.0
    initial_gap: float = 1e-3

    def __post_init__(self) -> None:
        for name in (
            *("radius", "length", "youngs", "density", "yield_stress", "v0"),
            *("end_time", "output_interval", "time_step"),
        ):
            if not 0.0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be positive and finite")
        for name in ("hardening", "initial_gap"):
            if not 0.0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be zero or positive, and finite")
        if not 0.0 <= self.poisson < 0.5:
            raise ValueError("poisson must be at least 0 and below 0.5")
        if not 0.0 < self.wedge_angle_deg < 45.0:
            raise ValueError("wedge_angle_deg must lie between 0 and 45")
        for name in ("n_r", "n_z"):
            count = getattr(self, name)
            if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                raise ValueError(f"{name} must be an integer of at least 1")
        lowest_y = -self.radius * math.sin(self._half_angle)
        for name, reach in (
            *(("length", self.length), ("radius", self.radius)),
            ("radius", lowest_y),  # its sign takes a column
        ):
            if len(_coordinate(reach)) > 20:
                raise ValueError(f"{name} is too large for a 20-column coordinate")
        if not _is_multiple(self.end_time, self.output_interval):
            raise ValueError("end_time must be a whole number of output intervals")
        if not _is_multiple(self.output_interval, self.time_step):
            raise ValueError("output_interval must be a whole number of time steps")
        # From half an interval on, the extra steps could add an output of their own.
        if not _EXTRA_STEPS * self.time_step < self.output_interval / 2.0:
            raise ValueError(
                f"output_interval must exceed {2 * _EXTRA_STEPS} time steps"
            )
        if self.initial_gap > _WALL_SEARCH:
            raise ValueError(f"initial_gap must be at most {_WALL_SEARCH} mm")
        if not self.initial_gap < _MAX_GAP_SHARE * self.length:
            raise ValueError(f"initial_gap must be below {_MAX_GAP_SHARE} of length")
        # The wall stops a node in the step that would take it there.
        if 0.0 < self.initial_gap <= self.v0 * self.time_step:
            raise ValueError("initial_gap must be zero or exceed v0 * time_step")

    @property
    def _half_angle(self) -> float:
        return math.radians(self.wedge_angle_deg) / 2.0

    def input_deck(self) -> str:
        """The starter and engine decks as one text, the same for the same values."""
        return join_decks(self._starter(), self._engine())

    def _starter(self) -> str:
        units = f"{'g':>20}{'mm':>20}{'ms':>20}\n"
        return "".join(
            [
                f"#RADIOSS STARTER\n{_RULER}",
                f"/BEGIN\n{RUN_NAME:<80}\n{2022:>10}{0:>10}\n{units}{units}",
                f"/TITLE\nrod on a rigid wall, {self.n_r}x{self.n_z} wedge\n",
                _CONTROL,
                self._material(),
                _RULER,
                self._property(),
                self._cut_faces(),
                _RULER,
                self._mesh(),
                _RULER,
                self._impact(),
                _HISTORY,
                "/END\n",
            ]
        )

    def _engine(self) -> str:
        step, interval, end = (
            repr(float(t))
            for t in (self.time_step, self.output_interval, self.end_time)
        )
        stop = float(self.end_time + _EXTRA_STEPS * self.time_step)
        return (
            f"{ENGINE_HEADER}\n"
            f"/RUN/{RUN_NAME}/1\n{stop!r}\n"
            f"/TFILE\n{interval}\n"
            # Without its own end, the animation gains a frame when the run stops.
            f"/ANIM/DT\n0.0 {interval} {end}\n"
            "/ANIM/VECT/DISP\n/ANIM/VECT/VEL\n/ANIM/VECT/ACC\n"
            "/ANIM/ELEM/EPSP\n/ANIM/ELEM/VONM\n/ANIM/ELEM/P\n"
            "/ANIM/BRICK/TENS/STRESS\n"
            "/DT\n0.5 0.0\n"
            f"/DTIX\n{step} {step}\n"
            "/PRINT/-1000\n/VERS/2022\n"
        )

    # ``_card`` tells a real field from an integer one by its type, so a parameter
    # given as a whole number is made a float first.

    def _material(self) -> str:
        return (
            "/MAT/PLAS_JOHNS/1\nrod\n"
            + _card(RHO_I=float(self.density), RHO_0=0.0)
            + _card(E=float(self.youngs), Nu=float(self.poisson), Iflag=0)
            + _card(
                a=float(self.yield_stress),
                b=float(self.hardening),
                n=1.0,
                EPS_p_max=0.0,
                SIG_max0=0.0,
            )
            + _card(c=0.0, EPS_DOT_0=0.0, ICC=0, Fsmooth=0, F_cut=0.0, Chard=0.0)
            + _card(m=0.0, T_melt=0.0, rhoC_p=0.0, T_r=0.0)
        )

    def _property(self) -> str:
        return (
            "/PROP/SOLID/1\nrod_heph\n"
            + _card(
                Isolid=24,
                Ismstr=4,
                Iale=0,
                Icpre=2,
                Itetra10=0,
                Inpts=0,
                Itetra4=0,
                Iframe=1,
                dn=0.0,
            )
            # A zero q_b takes the default, 0.05, whose loss is in the internal energy.
            + _card(q_a=1.1, q_b=1e-6, h=0.0, LambdaV=0.0, MuV=0.0)
            + _card(dt_min=0.0, Istrain=0, IHKT=0)
        )

    def _cut_faces(self) -> str:
        """A frame on each cut face, with its third axis along the face's normal."""
        text = ""
        for label, angle in ((1, -self._half_angle), (2, self._half_angle)):
            cos, sin = math.cos(angle), math.sin(angle)
            text += f"/SKEW/FIX/{label}\ncut_face_{label}\n{0:>20}{0:>20}{0:>20}\n"
            for x, y in ((cos, sin), (-sin, cos)):
                text += f"{x:>20.16f}{y:>20.16f}{0.0:>20.16f}\n"
        return text

    def _node(self, i: int, j: int, side: int) -> int:
        """The label at ring ``i`` of row ``j``, on the front (0) or back (1) face.

        Ring 0 is the axis, where both faces have the same node.
        """
        row = 1 + j * (2 * self.n_r + 1)
        return row + i + side * self.n_r if i else row

    def _brick(self, i: int, j: int) -> tuple[int, ...]:
        """The corners between rings ``i`` and ``i + 1``: an axis node counts twice."""
        return tuple(
            self._node(ring, row, side)
            for row in (j, j + 1)
            for ring, side in ((i, 0), (i + 1, 0), (i + 1, 1), (i, 1))
        )

    def _mesh(self) -> str:
        rings, rows = range(1, self.n_r + 1), range(self.n_z + 1)
        cos, sin = math.cos(self._half_angle), math.sin(self._half_angle)
        nodes: list[tuple[float, float, float]] = []
        for j in rows:
            z = self.length * j / self.n_z
            nodes.append((0.0, 0.0, z))
            for y in (-sin, sin):
                radii = (self.radius * i / self.n_r for i in rings)
                nodes += [(r * cos, r * y, z) for r in radii]

        axis_column = [self._brick(0, j) for j in rows[:-1]]
        body = [self._brick(i, j) for j in rows[:-1] for i in rings[:-1]]
        bricks = enumerate(axis_column + body, 1)
        front, back = (
            [self._node(i, j, s) for j in rows for i in rings] for s in (0, 1)
        )
        return "".join(
            [
                "/NODE\n",
                *(
                    f"{label:>10}{''.join(map(_coordinate, xyz))}\n"
                    for label, xyz in enumerate(nodes, 1)
                ),
                f"{_RULER}/PART/1\nrod\n{1:>10}{1:>10}{0:>10}\n",
                "/BRICK/1\n" + _rows((label, *corners) for label, corners in bricks),
                _group(1, "axis", [self._node(0, j, 0) for j in rows]),
                _group(2, "face1", front),
                _group(3, "face2", back),
                _group(4, "all", range(1, len(nodes) + 1)),
            ]
        )

    def _impact(self) -> str:
        """The axis and faces held to symmetry, the start velocity and the wall."""
        return (
            _fixed(1, "110", skew=0, group=1)
            + _fixed(2, "001", skew=1, group=2)
            + _fixed(3, "001", skew=2, group=3)
            + "/INIVEL/TRA/1\nv0\n"
            + _card(Vx=0.0, Vy=0.0, Vz=-float(self.v0), Gnod_id=4, Skew_id=0)
            + "/RWALL/PLANE/1\nwall\n"
            + _card(node_ID=0, Slide=0, grnod_ID1=0, grnod_ID2=0)
            + _card(D_search=_WALL_SEARCH, fric=0.0, Diameter=0.0, ffac=0.0, ifq=0)
            # Not ``-gap``, which writes a zero gap as ``-0``.
            + _card(XM=0.0, YM=0.0, ZM=0.0 - self.initial_gap)
            + _card(XM1=0.0, YM1=0.0, ZM1=1.0)
        )
