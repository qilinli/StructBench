"""What an OpenCourant wedge deck establishes about a run (E1).

The one supported specimen is a thin wedge, centred on ``+x`` with its axis on
``z``, one element thick, whose cut faces are held in their planes so that it
deforms as an axisymmetric body. It is meshed with ``/BRICK`` alone: a cell on the
axis is the brick ``(a, b, c, a, d, e, f, d)``, whose inner face has collapsed to
an edge. ``/PENTA6`` is refused: OpenCourant rotates that element's stress with the
wrong frame when it writes it.

Any other deck is refused with a token in ``InputFacts.unparsable``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import NamedTuple

import numpy as np

from structbench.core import (
    EvidenceRequestAudit,
    InputFacts,
    MaterialInput,
    PartTraits,
    RigidPlane,
)
from structbench.core.io import unit_factors

from ._files import split_deck
from ._records import Deck, Floats, Ints, Wedge

#: The input version whose card layouts are read here.
_VERSION = 2022
#: How many ids each card that is read carries in its header.
_STARTER_CARDS = {
    **dict.fromkeys(("BEGIN", "TITLE", "ANALY", "SPMD", "NODE", "END"), 0),
    **dict.fromkeys(("MAT/PLAS_JOHNS", "MAT/LAW2", "MAT/ELAST", "MAT/LAW1"), 1),
    **dict.fromkeys(("PROP/SOLID", "PROP/TYPE14", "PART", "BRICK"), 1),
    **dict.fromkeys(("SKEW/FIX", "GRNOD/NODE", "BCS", "INIVEL/TRA"), 1),
    # ``T01`` is read with one wall group and no other, so ``/TH/NODE`` is not here.
    **dict.fromkeys(("RWALL/PLANE", "TH/PART", "TH/RWALL"), 1),
}
_ENGINE_CARDS = {
    **dict.fromkeys(("RUN", "PRINT", "VERS"), 1),
    **dict.fromkeys(("TFILE", "DT", "DTIX", "ANIM/DT"), 0),
    **dict.fromkeys(("ANIM/VECT/DISP", "ANIM/VECT/VEL", "ANIM/VECT/ACC"), 0),
    **dict.fromkeys(("ANIM/ELEM/EPSP", "ANIM/ELEM/VONM", "ANIM/ELEM/P"), 0),
    "ANIM/BRICK/TENS/STRESS": 0,
}
#: Cards that are a header and nothing else.
_BARE = ("ANIM/VECT/*", "ANIM/ELEM/*", "ANIM/BRICK/*", "PRINT", "VERS")
_OTHER_ELEMENTS = {
    *("PENTA6", "TETRA4", "TETRA10", "BRIC20", "SHEL16", "QUAD", "TRIA", "SHELL"),
    *("SH3N", "TRUSS", "BEAM", "SPRING", "SPHCEL", "XELEM"),
}
_MASS_SCALING = ("AMS", "DT/AMS", "DT/NODA/CST")
_VECTORS = ("DISP", "VEL", "ACC")
_IMPULSES = ("FNX", "FNY", "FNZ", "FTX", "FTY", "FTZ")
#: How a token starts when the reader understood what it refuses. Any other token
#: means that part of the deck was not read.
_UNDERSTOOD = ("unsupported_", "locked_solid", "initial_velocity", "mass_scaling")

_INCLUDE = re.compile(r"^\s*(#\s*|\*\s*|/)include\b", re.IGNORECASE | re.MULTILINE)
_ID = re.compile(r"-?[0-9]{1,10}")
_INTEGER = re.compile(r"[+-]?[0-9]+")
_VARIABLE = re.compile(r"[A-Z][A-Z0-9_]*")
_REAL = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([EeDd][+-]?[0-9]+)?")

#: Geometric tolerance, relative to the specimen's largest coordinate [-].
_GEOMETRY_RTOL = 1e-6
_ANGLE_TOL = 1e-6  # [rad]
#: ``(q_a, q_b)`` that were run and checked. A zero asks for the solver's default.
_BULK_VISCOSITIES = {(0.0, 0.0), (1.1, 1e-6)}
#: The hardening law is a straight line, which its values at two strains state.
_YIELD_STRAINS = (0.0, 10.0)
#: Whole numbers up to here have an exact float.
_EXACT_FLOATS = 2**53
#: Steps that ``deck.py`` lets a run go on after its last output instant.
_PADDING_STEPS = 4
_PADDING_RTOL = 1e-9
#: How far off a whole number of units may be, in units, however short they are.
_UNIT_TOL = 0.01


class _Refused(ValueError):
    """The deck is not the supported shape; the message is an evidence token."""


class _Card(NamedTuple):
    keyword: str  # upper case, without the ids that end its header
    ids: tuple[int, ...]
    rows: list[str]

    def malformed(self) -> _Refused:
        return _Refused(f"unknown_card_layout:{_token(self.keyword)}")

    def fields(self, row: str, layout: str) -> list[float]:
        """A starter row's integers (``I``) and reals (``F``). A blank one is 0.

        They are 10 and 20 columns wide, whatever blanks lie between them.
        """
        values: list[float] = []
        for kind in layout:
            width = 10 if kind == "I" else 20
            word, row = row[:width], row[width:]
            values.append(self._number(word.strip(" "), kind) if word.strip() else 0)
        if row.strip():
            raise self.malformed()
        return values

    def titled(self, *layouts: str) -> list[list[float]]:
        """The rows after a starter card's title, one layout each."""
        if len(self.rows) != 1 + len(layouts):
            raise self.malformed()
        return [self.fields(r, s) for r, s in zip(self.rows[1:], layouts, strict=True)]

    def free(self, *counts: int) -> list[float]:
        """The one row of an engine card: this many reals, separated by blanks."""
        words = " ".join(self.rows).split()
        if len(self.rows) != 1 or len(words) not in counts:
            raise self.malformed()
        return [self._number(word, "F") for word in words]

    def _number(self, word: str, kind: str) -> float:
        if not (_INTEGER if kind == "I" else _REAL).fullmatch(word):
            raise self.malformed()
        value = int(word) if kind == "I" else float(re.sub("[Dd]", "E", word))
        if not math.isfinite(value):
            raise self.malformed()
        return value


class _Specimen(NamedTuple):
    wedge: Wedge
    part: PartTraits
    material: MaterialInput


class _Engine(NamedTuple):
    """The engine deck's clocks, in its own time unit."""

    end_time: float
    fields: tuple[float, float, float] | None  # first, interval, last or 0 for none
    history_interval: float | None
    fixed_dt: float | None
    smallest_dt: float  # the run stops below it; 0 for never


def _token(word: str) -> str:
    return re.sub(r"[^A-Z0-9_.+-]", "_", word) or "_"


def _to_si(value: float, factor: float) -> float:
    """Convert a number of the deck, which can overflow although it was finite."""
    converted = value * factor
    if not math.isfinite(converted):
        raise _Refused("nonfinite_si_value")
    return converted


@contextmanager
def _refusing(tokens: set[str]) -> Iterator[None]:
    """Record why a part of the deck could not be read, and go on without it."""
    try:
        yield
    except _Refused as why:
        tokens.add(str(why))
    except (ValueError, KeyError, IndexError, ArithmeticError):
        tokens.add("unreadable_deck")


def _cards(text: str) -> list[_Card]:
    """Split a deck at its headers. A blank row counts, except at a card's end."""
    cards = [_Card("", (), [])]
    for line in text.splitlines():
        if line.startswith(("#", "$")):
            continue
        if not line.startswith("/"):
            cards[-1].rows.append(line)
            continue
        words = line[1:].strip().upper().split("/")
        if words[0] == "RUN":
            del words[1:2]  # the run's name
        ids: list[int] = []
        while len(words) > 1 and _ID.fullmatch(words[-1]):
            ids.insert(0, int(words.pop()))
        cards.append(_Card("/".join(words), tuple(ids), []))
    for card in cards:
        while card.rows and not card.rows[-1].strip():
            card.rows.pop()
    return cards if cards[0].rows else cards[1:]


def _like(cards: list[_Card], *patterns: str) -> list[_Card]:
    return [c for c in cards if any(fnmatchcase(c.keyword, p) for p in patterns)]


def _optional(cards: list[_Card], pattern: str) -> _Card | None:
    found = _like(cards, pattern)
    if len(found) > 1:
        raise _Refused(f"unsupported_card_count:{_token(pattern.rstrip('/*'))}")
    return found[0] if found else None


def _only(cards: list[_Card], pattern: str) -> _Card:
    card = _optional(cards, pattern)
    if card is None:
        raise _Refused(f"missing_card:{_token(pattern.rstrip('/*'))}")
    return card


def _unread(cards: list[_Card], known: Mapping[str, int]) -> set[str]:
    """Tokens for the cards nothing here reads or judges."""
    judged = _like(cards, "MAT/*", "PROP/*", *_OTHER_ELEMENTS, *_MASS_SCALING)
    bare = _like(cards, *_BARE)
    tokens = set()
    for card in cards:
        if card in judged:
            continue
        if card.keyword not in known:
            tokens.add(f"unread_card:{_token(card.keyword)}")
        elif len(card.ids) != known[card.keyword] or (card.rows and card in bare):
            tokens.add(str(card.malformed()))
    return tokens


def _check_header(starter: list[_Card], source_units: str) -> None:
    """Refuse a deck whose numbers cannot be read in ``source_units``."""
    ends = [i for i, card in enumerate(starter) if card.keyword == "END"]
    if ends != [len(starter) - 1] or starter[-1].rows:
        raise _Refused("misplaced_end")
    begin = _only(starter, "BEGIN")
    if len(begin.rows) != 4:
        raise begin.malformed()
    if begin.fields(begin.rows[1], "II") != [_VERSION, 0]:
        raise _Refused("unsupported_input_version")
    # Case counts in a deck: "Mg" is a tonne and "mg" a milligram.
    if any("-".join(r.split()) != source_units.lower() for r in begin.rows[2:]):
        raise _Refused("units_mismatch")


def _check_property(card: _Card) -> None:
    """Refuse a solid other than the one formulation that was run and checked."""
    if card.keyword not in _STARTER_CARDS:
        raise _Refused(f"unsupported_property:{_token(card.keyword[5:])}")
    shape, (q_a, q_b, *damping), options = card.titled("IIIIIIIIF", "FFFFF", "FII")
    isolid, ismstr, iale, icpre, itetra10, inpts, itetra4, iframe, dn = shape
    if isolid != 24:
        raise _Refused(f"unsupported_solid:{isolid}")
    # Without constant pressure an element this thin locks in plastic flow.
    if icpre in (0, 3):
        raise _Refused("locked_solid:24")
    if icpre != 2:
        raise _Refused("unsupported_icpre")
    if (
        ismstr != 4
        or iframe not in (1, 2)
        or (q_a, q_b) not in _BULK_VISCOSITIES
        or any((iale, itetra10, inpts, itetra4, dn, *damping, *options))
    ):
        raise _Refused("unsupported_property")


def _read_material(card: _Card, factors: dict[str, float]) -> MaterialInput:
    """The material as elastic, or elastic with linear isotropic hardening."""
    table = None
    if card.keyword in ("MAT/ELAST", "MAT/LAW1"):
        (density, reference), (youngs, poisson) = card.titled("FF", "FF")
    elif card.keyword in ("MAT/PLAS_JOHNS", "MAT/LAW2"):
        (density, reference), (youngs, poisson, flag), hardening, rate, heat = (
            card.titled("FF", "FFI", "FFFFF", "FFIIFF", "FFFF")
        )
        a, b, n, *limits = hardening
        if a <= 0.0 or b < 0.0 or n != 1.0 or any((flag, *limits, *rate, *heat)):
            raise _Refused("unsupported_material")
        stresses = tuple(_to_si(a + b * p, factors["stress"]) for p in _YIELD_STRAINS)
        table = (_YIELD_STRAINS, stresses)
    else:
        raise _Refused(f"unsupported_material:{_token(card.keyword[4:])}")
    if (
        density <= 0.0
        or reference not in (0.0, density)
        or youngs <= 0.0
        or not -1.0 < poisson < 0.5
    ):
        raise _Refused("unsupported_material")
    return MaterialInput(
        material_id=card.ids[0],
        canonical_model="elastic_plastic_isotropic" if table else "linear_elastic",
        density=_to_si(density, factors["density"]),
        shear_modulus=_to_si(youngs / (2.0 * (1.0 + poisson)), factors["stress"]),
        youngs_modulus=_to_si(youngs, factors["stress"]),
        poisson_ratio=poisson,
        yield_table=table,
    )


def _table(cards: list[_Card], keyword: str, layout: str) -> dict[int, list[float]]:
    """The rows of every ``keyword`` card by the label each starts with."""
    table: dict[int, list[float]] = {}
    for card in _like(cards, keyword):
        for row in card.rows:
            label, *values = card.fields(row, layout)
            if label <= 0 or label in table:
                raise card.malformed()
            table[int(label)] = values
    return table


def _fills_a_cylinder(rz: Floats, edges: Ints, tolerance: float) -> bool:
    """Whether every edge of only one cell is on the axis, the side or an end."""
    pairs, n_cells = np.unique(np.sort(edges), axis=0, return_counts=True)
    rim = rz[pairs[n_cells == 1]]
    (_, z_low), (r_high, z_high) = rz.min(axis=0), rz.max(axis=0)
    sides = ((0, 0.0), (0, r_high), (1, z_low), (1, z_high))
    on_side = [(np.abs(rim[:, :, k] - at) <= tolerance).all(axis=1) for k, at in sides]
    return bool(np.any(on_side, axis=0).all())


def _read_wedge(starter: list[_Card], length: float) -> Wedge:
    """The specimen's mesh, if it is a wedge of one layer about ``+x``."""
    nodes = _table(starter, "NODE", "IFFF")
    bricks = _table(starter, "BRICK", "IIIIIIIII")
    labels = np.array(sorted(nodes), dtype=np.int64)
    xyz = np.array([nodes[n] for n in labels.tolist()], dtype=np.float64)
    row_of = {n: i for i, n in enumerate(labels.tolist())}
    element_id = sorted(bricks)
    corners = np.array([[row_of[int(n)] for n in bricks[e]] for e in element_id])
    if not bricks or np.unique(corners).size != labels.size:
        raise _Refused("unsupported_deck_shape")

    tolerance = _GEOMETRY_RTOL * np.abs(xyz).max()
    with np.errstate(over="ignore"):
        rz = np.column_stack([np.hypot(xyz[:, 0], xyz[:, 1]), xyz[:, 2]])
    _to_si(float(np.abs(rz).max()), length)  # the case holds them in SI
    on_axis = rz[:, 0] <= tolerance
    rz[on_axis, 0] = 0.0
    angle = np.where(on_axis, 0.0, np.arctan2(xyz[:, 1], xyz[:, 0]))
    half_angle = float(angle.max())
    off_plane = np.abs(np.abs(angle[~on_axis]) - half_angle)
    if not 0.0 < half_angle < math.pi / 4 or (off_plane > _ANGLE_TOL).any():
        raise _Refused("unsupported_deck_shape")

    # Inner bottom, outer bottom, outer top, inner top, as OpenCourant numbers them.
    front, back = corners[:, [0, 1, 5, 4]], corners[:, [3, 2, 6, 7]]
    partner = np.zeros_like(labels)
    partner[front] = back
    r, z = rz[front, 0], rz[front, 1]
    twice_area = (r[:, 2] - r[:, 0]) * (z[:, 3] - z[:, 1]) - (r[:, 3] - r[:, 1]) * (
        z[:, 2] - z[:, 0]
    )
    kept = np.unique(front)
    quads = np.searchsorted(kept, front)
    edges = np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2)
    if not (
        (angle[front] <= 0.0).all()
        and (angle[back] >= 0.0).all()
        and (np.abs(rz[front] - rz[back]) <= tolerance).all()
        # The faces meet in the axis, where both have the same node.
        and ((front == back) == on_axis[front]).all()
        and (on_axis[front[:, 0]] == on_axis[front[:, 3]]).all()
        and (partner[front] == back).all()
        and np.unique(back).size == kept.size
        and (r[:, [0, 3]] < r[:, [1, 2]]).all()
        and (z[:, [0, 1]] < z[:, [3, 2]]).all()
        and (twice_area > 0.0).all()
        # Two cells that run along an edge the same way overlap.
        and len(np.unique(edges, axis=0)) == len(edges)
        and _fills_a_cylinder(rz[kept], edges, tolerance)
    ):
        raise _Refused("unsupported_deck_shape")
    return Wedge(
        half_angle=half_angle,
        front=labels[kept],
        back=labels[partner[kept]],
        coords=rz[kept],
        element_id=np.array(element_id, dtype=np.int64),
        quads=quads.astype(np.int64),
    )


def _node_groups(starter: list[_Card]) -> dict[int, set[int]]:
    groups: dict[int, set[int]] = {}
    for card in _like(starter, "GRNOD/NODE"):
        if card.ids[0] in groups:
            raise card.malformed()
        rows = [card.fields(row, "I" * 10) for row in card.rows[1:]]
        groups[card.ids[0]] = {int(n) for row in rows for n in row if n}
    return groups


def _check_symmetry(starter: list[_Card], wedge: Wedge) -> None:
    """Refuse a wedge that is not held to axisymmetric motion, or is held further.

    The axis must stay on ``z`` and each cut face in its plane. A node's
    constraints are summed as ``n n^T`` over the directions ``n`` it cannot move in.
    """
    frames = {0: np.eye(3)}
    for card in _like(starter, "SKEW/FIX"):
        _, y, z = card.titled("FFF", "FFF", "FFF")
        x = np.cross(y, z)
        if card.ids[0] in frames or not x.any():
            raise card.malformed()
        axes = np.stack([x, np.cross(z, x), np.array(z)])
        frames[card.ids[0]] = axes / np.linalg.norm(axes, axis=1, keepdims=True)

    groups = _node_groups(starter)
    held = {n: np.zeros((3, 3)) for n in (*wedge.front.tolist(), *wedge.back.tolist())}
    for card in _like(starter, "BCS"):
        if len(card.rows) != 2 or not re.match("   [01]{3} 000", card.rows[1]):
            raise card.malformed()
        skew, group = card.fields(card.rows[1][10:], "II")
        fixed = frames[int(skew)][[code == "1" for code in card.rows[1][3:6]]]
        for node in groups[int(group)]:
            held[node] += fixed.T @ fixed

    axis = np.diag([1.0, 1.0, 0.0])
    for face, angle in (
        (wedge.front, -wedge.half_angle),
        (wedge.back, wedge.half_angle),
    ):
        normal = np.array([-math.sin(angle), math.cos(angle), 0.0])
        for node, radius in zip(face.tolist(), wedge.coords[:, 0], strict=True):
            wanted = axis if radius == 0.0 else np.outer(normal, normal)
            if not np.allclose(held[node], wanted, rtol=0.0, atol=_ANGLE_TOL):
                raise _Refused("unsupported_boundary_condition")


def _read_specimen(starter: list[_Card], factors: dict[str, float]) -> _Specimen:
    """The one part, its material and its mesh, or a refusal of all three."""
    for card in _like(starter, *_OTHER_ELEMENTS):
        raise _Refused(f"unsupported_element_type:{card.keyword}")
    analysis = _only(starter, "ANALY")
    if len(analysis.rows) != 1:
        raise analysis.malformed()
    n2d3d, *options = analysis.fields(analysis.rows[0], "IIII")
    if n2d3d:
        raise _Refused("unsupported_dimension")
    if any(options):
        raise _Refused("unsupported_analysis_option")

    part, solid, matter = (_only(starter, p) for p in ("PART", "PROP/*", "MAT/*"))
    ((property_id, material_id, subset),) = part.titled("III")
    if (
        solid.ids != (property_id,)
        or matter.ids != (material_id,)
        or any(card.ids != part.ids for card in _like(starter, "BRICK"))
    ):
        raise _Refused("dangling_reference")
    if subset:
        raise _Refused("unsupported_deck_shape")
    _check_property(solid)
    material = _read_material(matter, factors)
    wedge = _read_wedge(starter, factors["length"])
    _check_symmetry(starter, wedge)
    # The solid has one integration point and a physical stabilisation.
    traits = PartTraits(part.ids[0], material.material_id, "solid", True)
    return _Specimen(wedge, traits, material)


def _axial_velocity(
    starter: list[_Card], wedge: Wedge, factor: float
) -> tuple[tuple[frozenset[int], int, float], ...]:
    """The start velocity on the ``(r, z)`` mesh; ``()`` when the deck states none."""
    card = _optional(starter, "INIVEL*")
    if card is None:
        return ()
    if card.keyword != "INIVEL/TRA":
        raise _Refused("initial_velocity")
    ((v_x, v_y, v_z, group, skew),) = card.titled("FFFII")
    front, back = wedge.front.tolist(), wedge.back.tolist()
    if v_x or v_y or skew or _node_groups(starter)[int(group)] != {*front, *back}:
        raise _Refused("initial_velocity")
    return ((frozenset(front), 2, _to_si(v_z, factor)),)


def _rigid_planes(
    starter: list[_Card], wedge: Wedge, length: float
) -> tuple[RigidPlane, ...]:
    """The wall under the rod, in the coordinates ``(r, z)`` of the 2D case."""
    card = _optional(starter, "RWALL*")
    if card is None:
        return ()
    if card.keyword != "RWALL/PLANE":
        raise _Refused("unsupported_rigid_wall")
    links, (search, *options), foot, head = card.titled("IIIII", "FFFFI", "FFF", "FFF")
    gap = wedge.coords[:, 1].min() - foot[2]
    if (
        any((*links, *options))
        or head[:2] != foot[:2]
        or head[2] <= foot[2]
        # With no node group, the wall only ever stops the nodes that start within
        # ``search`` of it, and a zero stops none, not even those that touch it.
        or search == 0.0
        or not 0.0 <= gap <= search
    ):
        raise _Refused("unsupported_rigid_wall")
    return (RigidPlane((0.0, _to_si(foot[2], length), 0.0), (0.0, 1.0, 0.0)),)


def _read_engine(cards: list[_Card]) -> _Engine:
    run = _only(cards, "RUN")
    (end_time,) = run.free(1)
    if run.ids != (1,) or end_time <= 0.0:
        raise run.malformed()

    fields = None
    if card := _optional(cards, "ANIM/DT"):
        first, interval, *rest = card.free(2, 3)
        last = rest[0] if rest else 0.0
        if first < 0.0 or interval <= 0.0 or last < 0.0:
            raise card.malformed()
        fields = (first, interval, last)

    history_interval = None
    if card := _optional(cards, "TFILE"):
        (history_interval,) = card.free(1)
        if history_interval <= 0.0:
            raise card.malformed()

    fixed_dt = None
    if card := _optional(cards, "DTIX"):
        initial, largest = card.free(2)
        if initial == largest > 0.0:
            fixed_dt = largest

    smallest_dt = 0.0
    if card := _optional(cards, "DT"):
        scale, smallest_dt = card.free(2)
        if not 0.0 < scale <= 1.0 or smallest_dt < 0.0:
            raise card.malformed()
    return _Engine(end_time, fields, history_interval, fixed_dt, smallest_dt)


def _is_multiple(interval: float, unit: float, rtol: float = 1e-10) -> bool:
    """Whether a positive interval is one or more whole units."""
    off = abs(math.remainder(interval, unit))
    return off <= min(rtol * interval, _UNIT_TOL * unit)


def _requested_end(run: _Engine) -> float:
    """When the deck asks the run to end, without the steps ``deck.py`` adds.

    Only a clock with exactly that padding ends at its last output instant. Any
    other keeps the time on ``/RUN``, so that a run cut short never looks complete.
    """
    if run.fields is None or run.fixed_dt is None:
        return run.end_time
    first, interval, last = run.fields
    padding = _PADDING_STEPS * run.fixed_dt
    off = abs(run.end_time - (last + padding))
    tolerance = min(
        _PADDING_RTOL * max(run.end_time, run.fixed_dt),
        _UNIT_TOL * run.fixed_dt,
    )
    padded = (
        first == 0.0
        and last > 0.0
        and _is_multiple(last, interval, _PADDING_RTOL)
        and _is_multiple(interval, run.fixed_dt, _PADDING_RTOL)
        and padding < interval / 2.0
        and off <= tolerance
    )
    return last if padded else run.end_time


def _keeps_time(run: _Engine) -> bool:
    """Whether every output instant is exactly a step, so that no frame comes late.

    Sums of the step must be exact floats up to the end of the run, and every
    output interval a whole number of steps.
    """
    if run.fixed_dt is None:
        return False
    steps = math.ceil(run.end_time / run.fixed_dt)
    intervals = (run.fields[1] if run.fields else None, run.history_interval)
    return run.fixed_dt.as_integer_ratio()[0] * steps <= _EXACT_FLOATS and all(
        math.fmod(interval, run.fixed_dt) == 0.0 for interval in intervals if interval
    )


def _requested(starter: list[_Card], keyword: str, label: int) -> set[str]:
    """The history variables the deck names for one part or wall.

    Rows of names come first, ten columns to a name, and rows of ids after them.
    As in OpenCourant, the first row is always names, and a later one is while it
    starts with a letter. A second card is refused: for a part it would replace the
    first, and for a wall it would add a group to ``T01``.
    """
    card = _optional(starter, keyword)
    if card is None:
        return set()
    rows = card.rows[1:]
    n_names = 1
    while n_names < len(rows) and rows[n_names][:10].strip()[:1].isalpha():
        n_names += 1
    cells = (r[k : k + 10] for r in rows[:n_names] for k in range(0, len(r), 10))
    names = {cell.strip(" ") for cell in cells} - {""}
    ids = {n for row in rows[n_names:] for n in card.fields(row, "I" * 10)}
    filled = all(row.strip() and not row[100:].strip() for row in rows)
    if not filled or not all(map(_VARIABLE.fullmatch, names)):
        raise card.malformed()
    return names if label in ids else set()


def _audit_requests(
    starter: list[_Card],
    engine: list[_Card],
    run: _Engine,
    specimen: _Specimen,
    walls: tuple[int, ...],
) -> EvidenceRequestAudit:
    """Check a deck for every request the readers depend on."""
    animated = {card.keyword for card in _like(engine, "ANIM/*")}
    part = _requested(starter, "TH/PART", specimen.part.part_id)
    first, interval, last = run.fields or (0.0, 0.0, 0.0)
    present = {
        "step:keeps_output_time": _keeps_time(run),
        "history:tfile": run.history_interval is not None,
        "anim:dt": run.fields is not None,
        "anim:whole_run": run.fields is not None
        and first == 0.0
        and (last == 0.0 or last > run.end_time - interval),
        "output:matched_frequency": run.fields is not None
        and run.history_interval is not None
        and _is_multiple(interval, run.history_interval),
        **{f"anim:{v.lower()}": f"ANIM/VECT/{v}" in animated for v in _VECTORS},
        "anim:stress": "ANIM/BRICK/TENS/STRESS" in animated,
        **{f"th_part:{v.lower()}": v in part for v in ("IE", "KE", "MASS")},
    }
    if specimen.material.yield_table is not None:
        present["anim:epsp"] = "ANIM/ELEM/EPSP" in animated
    for wall in walls:
        impulse = _requested(starter, "TH/RWALL", wall)
        present |= {f"th_rwall:{v.lower()}": v in impulse for v in _IMPULSES}
    return EvidenceRequestAudit.checked(
        missing=(token for token, ok in present.items() if not ok),
        n_required=len(present),
    )


def read_deck(text: str, *, source_units: str) -> Deck:
    """Read a joined deck once for the facts, the wedge and the output clocks.

    Never raises on deck content: a construct the reader cannot resolve is a
    token in ``facts.unparsable``, and an unsupported shape has no ``wedge``.
    """
    factors = unit_factors(source_units)
    starter, engine = (_cards(part) for part in split_deck(text))
    everything = [*starter, *engine]
    unparsable: set[str] = set()
    if _INCLUDE.search(text):
        unparsable.add("include")
    with _refusing(unparsable):
        _check_header(starter, source_units)

    specimen: _Specimen | None = None
    run: _Engine | None = None
    end_time: float | None = None
    velocity: tuple[tuple[frozenset[int], int, float], ...] | None = None
    planes: tuple[RigidPlane, ...] = ()
    audit = EvidenceRequestAudit.unsupported()
    walls = tuple(label for c in _like(starter, "RWALL*") for label in c.ids)
    if not unparsable:
        with _refusing(unparsable):
            specimen = _read_specimen(starter, factors)
        if specimen:
            with _refusing(unparsable):
                velocity = _axial_velocity(starter, specimen.wedge, factors["velocity"])
            with _refusing(unparsable):
                planes = _rigid_planes(starter, specimen.wedge, factors["length"])
        if engine:
            with _refusing(unparsable):
                run = _read_engine(engine)
                end_time = _to_si(_requested_end(run), factors["time"])
        if specimen and run:
            with _refusing(unparsable):
                audit = _audit_requests(starter, engine, run, specimen, walls)

    unparsable |= _unread(starter, _STARTER_CARDS) | _unread(engine, _ENGINE_CARDS)
    if not engine:
        unparsable.add("missing_engine")
    scaled = bool(_like(everything, *_MASS_SCALING))
    if scaled:
        unparsable.add("mass_scaling")
    unread = not all(token.startswith(_UNDERSTOOD) for token in unparsable)

    def defined(*patterns: str) -> bool | None:
        """Whether the deck has such a card; ``None`` if part of it was not read."""
        return bool(_like(everything, *patterns)) or (None if unread else False)

    if unread:
        audit = EvidenceRequestAudit.unassessed_input()
    facts = InputFacts(
        parts=(specimen.part,) if specimen else (),
        materials=(specimen.material,) if specimen else (),
        time_integration="explicit" if run and not unread else None,
        dimension=2 if specimen else None,
        plane_strain=False if specimen else None,
        end_time=end_time,
        other_termination_criteria=frozenset(
            {"min_timestep"} if run and run.smallest_dt else ()
        ),
        mass_scaling_enabled=defined(*_MASS_SCALING),
        erosion_enabled=None if unparsable else False,
        contact_defined=defined("RWALL*", "INTER*"),
        prescribed_motion_defined=defined("IMPVEL*", "IMPDISP*", "IMPACC*"),
        damping_defined=defined("DAMP*"),
        rigid_planes=planes,
        particle_pairwise_conservative=None,
        smoothing_length_scale_bounds=None,
        energy_terms_computed=None,
        databases_requested=None,
        unparsable=frozenset(unparsable),
        solver="opencourant",
        initial_velocity=velocity,
        initial_hardening=() if specimen and not unread else None,
    )
    return Deck(
        facts=facts,
        wedge=specimen.wedge if specimen else None,
        part_ids=(specimen.part.part_id,) if specimen else (),
        wall_ids=walls,
        field_interval=run.fields[1] if run and run.fields else None,
        history_interval=run.history_interval if run else None,
        fixed_dt=run.fixed_dt if run else None,
        audit=audit,
    )


@dataclass(frozen=True)
class OpenCourantInputReader:
    """Reads a joined starter and engine deck."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_deck(deck_text, source_units=source_units).facts

    def audit_evidence_requests(
        self, deck_text: str, *, source_units: str
    ) -> EvidenceRequestAudit:
        return read_deck(deck_text, source_units=source_units).audit