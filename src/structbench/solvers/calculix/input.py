"""What a CalculiX tied-wedge input establishes about a run (E1).

The one supported specimen is a thin wedge, symmetric about ``y = 0`` with its
axis on ``z``, one element thick, whose front and back faces are tied so that it
deforms as an axisymmetric body. Its body is ``C3D8I`` and its axis column
``C3D6``. Elements whose nodes are all fixed are the wall, not the specimen.
Any other deck is refused with a token in ``InputFacts.unparsable``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from structbench.core import (
    EvidenceRequestAudit,
    InitialStateFacts,
    InputFacts,
    MaterialInput,
    PartTraits,
    unit_factors,
)
from structbench.core.io._common import mint_ids

#: Integration points of each supported specimen element.
_POINTS = {"C3D8I": 8, "C3D6": 2}
_OUTPUT_CARDS = ("NODEFILE", "ELFILE", "ELPRINT", "NODEPRINT", "CONTACTPRINT")
_READ_CARDS = {
    *("HEADING", "NODE", "ELEMENT", "NSET", "ELSET", "SURFACE", "MATERIAL"),
    *("ELASTIC", "DENSITY", "PLASTIC", "SOLIDSECTION", "SURFACEINTERACTION"),
    *("SURFACEBEHAVIOR", "FRICTION", "CONTACTPAIR", "EQUATION", "BOUNDARY"),
    *("INITIALCONDITIONS", "STEP", "DYNAMIC", "TIMEPOINTS", "DAMPING", "ENDSTEP"),
    *("INCLUDE", *_OUTPUT_CARDS),
}
#: Geometric tolerance, relative to the specimen's largest coordinate [-].
_GEOMETRY_RTOL = 1e-6


class _Refused(ValueError):
    """The deck is not the supported shape; the message is an evidence token."""


class _Card(NamedTuple):
    keyword: str
    options: dict[str, str]  # a bare parameter maps to ""
    rows: list[list[str]]


@dataclass(frozen=True, eq=False)
class Wedge:
    """The specimen as a 2D ``(r, z)`` mesh of the wedge's front face.

    Parameters
    ----------
    half_angle : float
        Angle between ``y = 0`` and either face [rad].
    front, back : ndarray of int, shape (n_nodes,)
        Labels of the nodes at ``-half_angle``, ascending, and of the node each
        is tied to. A node on the axis is its own partner.
    coords : ndarray of float, shape (n_nodes, 2)
        ``(r, z)`` of ``front`` in the deck's length unit.
    element_id, points : ndarray of int, shape (n_elem,)
        Element labels, ascending, and the integration points of each.
    quads : ndarray of int, shape (n_elem, 4)
        Rows of ``front``: inner bottom, outer bottom, outer top, inner top.
    """

    half_angle: float
    front: NDArray[np.int64]
    back: NDArray[np.int64]
    coords: NDArray[np.float64]
    element_id: NDArray[np.int64]
    points: NDArray[np.int64]
    quads: NDArray[np.int64]

    @property
    def revolution_factor(self) -> float:
        """Full revolution over wedge volume, for faces that are flat chords."""
        return 2.0 * math.pi / math.sin(2.0 * self.half_angle)


@dataclass(frozen=True, eq=False)
class Deck:
    """A deck's facts and what the response needs from it to become a case.

    ``reaction`` is how the ``.dat`` file names the wall force, for example
    ``"set WALL_NODES"``; ``None`` when the deck does not request it.
    """

    facts: InputFacts
    wedge: Wedge | None
    reaction: str | None


def _cards(text: str) -> Iterator[_Card]:
    """Split a deck as CalculiX does: upper case, blanks dropped, ``**`` skipped."""
    card: _Card | None = None
    continued = False
    for raw in text.splitlines():
        line = re.sub(r"\s", "", raw).upper()
        if not line or line.startswith("**"):
            continue
        if continued and card is not None:
            words = line.split(",")
        elif line.startswith("*"):
            if card is not None:
                yield card
            keyword, *words = line[1:].split(",")
            card = _Card(keyword, {}, [])
        else:
            if card is not None:
                card.rows.append(line.rstrip(",").split(","))
            continue
        for word in filter(None, words):
            name, _, value = word.partition("=")
            card.options[name] = value
        continued = line.endswith(",")
    if card is not None:
        yield card


def _expand(card: _Card, sets: dict[str, list[int]]) -> list[int]:
    """The labels a ``*NSET`` or ``*ELSET`` card lists."""
    if "GENERATE" in card.options:
        spans = [[int(v) for v in row] for row in card.rows]
        return [n for s in spans for n in range(s[0], s[1] + 1, *s[2:])]
    return [n for row in card.rows for word in row for n in _labels(word, sets)]


def _labels(word: str, sets: dict[str, list[int]]) -> list[int]:
    return [int(word)] if word.isdigit() else sets[word]


class _Model:
    """The deck's cards with node, element and set labels resolved."""

    def __init__(self, cards: list[_Card]) -> None:
        self.cards = cards
        self.nodes: dict[int, tuple[float, ...]] = {}
        self.elements: dict[int, tuple[str, list[int]]] = {}
        self.node_sets: dict[str, list[int]] = {}
        self.element_sets: dict[str, list[int]] = {}
        for card in cards:
            labels: list[int] = []
            if card.keyword == "NODE":
                for row in card.rows:
                    xyz = [float(v) for v in row[1:4]]
                    self.nodes[int(row[0])] = (*xyz, *[0.0] * (3 - len(xyz)))
                    labels.append(int(row[0]))
            elif card.keyword == "ELEMENT":
                for row in card.rows:
                    connectivity = [int(v) for v in row[1:]]
                    self.elements[int(row[0])] = (card.options["TYPE"], connectivity)
                    labels.append(int(row[0]))
            elif card.keyword == "NSET":
                labels = _expand(card, self.node_sets)
            elif card.keyword == "ELSET":
                labels = _expand(card, self.element_sets)
            if card.keyword in ("NODE", "NSET") and "NSET" in card.options:
                self.node_sets.setdefault(card.options["NSET"], []).extend(labels)
            if card.keyword in ("ELEMENT", "ELSET") and "ELSET" in card.options:
                self.element_sets.setdefault(card.options["ELSET"], []).extend(labels)
        self.fixed = self._fixed_nodes()

    def named(self, *keywords: str) -> list[_Card]:
        return [c for c in self.cards if c.keyword in keywords]

    def _fixed_nodes(self) -> set[int]:
        held: dict[int, set[int]] = {}
        for card in self.named("BOUNDARY"):
            for row in card.rows:
                if _prescribed_value(row) == 0.0:
                    dofs = range(int(row[1]), int(row[2] if row[2:] else row[1]) + 1)
                    for node in _labels(row[0], self.node_sets):
                        held.setdefault(node, set()).update(dofs)
        return {node for node, dofs in held.items() if dofs >= {1, 2, 3}}


def _prescribed_value(row: list[str]) -> float:
    return float(row[3]) if row[3:] and row[3] else 0.0


def _read_wedge(model: _Model) -> tuple[Wedge, _Card]:
    """The specimen mesh and its one ``*SOLID SECTION``."""
    specimen = {
        label: element
        for label, element in sorted(model.elements.items())
        if not set(element[1]) <= model.fixed
    }
    for kind, _ in specimen.values():
        if kind not in _POINTS:
            raise _Refused(f"unsupported_element_type:{_token(kind)}")
    sections = [
        card
        for card in model.named("SOLIDSECTION")
        if specimen.keys() & set(model.element_sets[card.options["ELSET"]])
    ]
    if len(sections) != 1 or not specimen.keys() <= set(
        model.element_sets[sections[0].options["ELSET"]]
    ):
        raise _Refused("unsupported_deck_shape")

    used = {node for _, nodes in specimen.values() for node in nodes}
    xyz = {node: model.nodes[node] for node in used}
    tolerance = _GEOMETRY_RTOL * max(abs(v) for point in xyz.values() for v in point)
    rz = {node: (math.hypot(x, y), z) for node, (x, y, z) in xyz.items()}
    angle = {
        node: math.atan2(y, x) if rz[node][0] > tolerance else 0.0
        for node, (x, y, _) in xyz.items()
    }
    half_angle = max(angle.values())
    if not 0.0 < half_angle < math.pi / 4 or any(
        a != 0.0 and abs(abs(a) - half_angle) > _GEOMETRY_RTOL for a in angle.values()
    ):
        raise _Refused("unsupported_deck_shape")

    partner: dict[int, int] = {}
    faces: list[list[int]] = []
    for _, nodes in specimen.values():
        front = sorted({n for n in nodes if angle[n] <= 0.0})
        back = sorted({n for n in nodes if angle[n] >= 0.0})
        if len(front) != 4 or len(back) != 4:
            raise _Refused("unsupported_deck_shape")
        for node in front:
            twin = min(back, key=lambda b: math.dist(rz[b], rz[node]))
            apart = math.dist(rz[twin], rz[node]) > tolerance
            if apart or partner.setdefault(node, twin) != twin:
                raise _Refused("unsupported_deck_shape")
        faces.append(front)

    labels = np.array(sorted(partner), dtype=np.int64)
    coords = np.array([rz[int(n)] for n in labels])
    coords[coords[:, 0] <= tolerance, 0] = 0.0
    quads = np.searchsorted(labels, np.array(faces, dtype=np.int64))
    offset = coords[quads] - coords[quads].mean(axis=1, keepdims=True)
    order = np.argsort(np.arctan2(offset[..., 1], offset[..., 0]), axis=1)
    wedge = Wedge(
        half_angle=half_angle,
        front=labels,
        back=np.array([partner[int(n)] for n in labels], dtype=np.int64),
        coords=coords,
        element_id=np.array(list(specimen), dtype=np.int64),
        points=np.array([_POINTS[k] for k, _ in specimen.values()], dtype=np.int64),
        quads=np.take_along_axis(quads, order, axis=1),
    )
    return wedge, sections[0]


def _read_material(
    model: _Model, name: str, factors: dict[str, float]
) -> MaterialInput:
    """The named material as elastic, or elastic with isotropic hardening."""
    cards: dict[str, _Card] = {}
    current = ""
    for card in model.cards:
        if card.keyword == "MATERIAL":
            current = card.options["NAME"]
        elif card.keyword in ("ELASTIC", "DENSITY", "PLASTIC") and current == name:
            cards[card.keyword] = card
    elastic, density = cards["ELASTIC"], cards["DENSITY"]
    plastic = cards.get("PLASTIC")
    table = None
    if (
        elastic.options.get("TYPE", "ISO") not in ("ISO", "ISOTROPIC")
        or len(elastic.rows) != 1
        or len(density.rows) != 1
    ):
        raise _Refused("unsupported_material")
    if plastic is not None:
        if plastic.options.get("HARDENING", "ISOTROPIC") != "ISOTROPIC" or (
            len({tuple(row[2:3]) for row in plastic.rows}) != 1
        ):
            raise _Refused("unsupported_material")
        stress = [float(row[0]) * factors["stress"] for row in plastic.rows]
        strain = [float(row[1]) for row in plastic.rows]
        if len(stress) == 1:  # perfect plasticity
            stress, strain = stress * 2, [0.0, 1.0]
        table = (tuple(strain), tuple(stress))
    youngs, poisson = (float(v) for v in elastic.rows[0][:2])
    youngs *= factors["stress"]
    return MaterialInput(
        material_id=mint_ids([name])[name],
        canonical_model="elastic_plastic_isotropic" if table else "linear_elastic",
        density=float(density.rows[0][0]) * factors["density"],
        shear_modulus=youngs / (2.0 * (1.0 + poisson)),
        youngs_modulus=youngs,
        poisson_ratio=poisson,
        yield_table=table,
    )


def _axial_velocity(
    model: _Model, wedge: Wedge, factor: float
) -> tuple[tuple[frozenset[int], int, float], ...] | None:
    """Stated velocities on the ``(r, z)`` mesh, or ``None`` if not purely axial."""
    stated: dict[tuple[int, int], float] = {}
    for card in model.named("INITIALCONDITIONS"):
        if card.options.get("TYPE") == "VELOCITY":
            for row in card.rows:
                for node in _labels(row[0], model.node_sets):
                    stated[node, int(row[1])] = float(row[2])
    by_value: dict[float, set[int]] = {}
    for front, back in zip(wedge.front.tolist(), wedge.back.tolist(), strict=True):
        if any(stated.get((n, dof)) for n in (front, back) for dof in (1, 2)):
            return None
        axial = stated.get((front, 3))
        if axial != stated.get((back, 3)):
            return None
        if axial is not None:
            by_value.setdefault(axial * factor, set()).add(front)
    return tuple((frozenset(nodes), 2, value) for value, nodes in by_value.items())


def _tied(model: _Model) -> set[tuple[frozenset[int], int]]:
    """``(node pair, degree of freedom)`` of every two-node equality equation."""
    tied = set()
    for card in model.named("EQUATION"):
        rows = iter(card.rows)
        for head in rows:
            terms: list[str] = []
            while len(terms) < 3 * int(head[0]):
                terms += next(rows)
            if len(terms) == 6:
                a, i, ca, b, j, cb = terms
                if i == j and float(ca) == -float(cb) != 0.0:
                    tied.add((frozenset({int(a), int(b)}), int(i)))
    return tied


def _reaction(model: _Model, wedge: Wedge) -> str | None:
    """How ``.dat`` names the force the wall and specimen exert on each other."""
    wall = {
        node
        for _, nodes in model.elements.values()
        if set(nodes) <= model.fixed
        for node in nodes
    }
    for card in model.named("NODEPRINT"):
        name = card.options.get("NSET", "")
        if (
            wall
            and any("RF" in row for row in card.rows)
            and card.options.get("TOTALS") in ("YES", "ONLY")
            and set(model.node_sets.get(name, ())) == wall
        ):
            return f"set {name}"
    specimen = set(wedge.element_id.tolist())
    for card in model.named("CONTACTPRINT"):
        slave, master = card.options.get("SLAVE", ""), card.options.get("MASTER", "")
        faces = {
            label
            for surface in model.named("SURFACE")
            if surface.options.get("NAME") == slave
            for row in surface.rows
            for label in model.element_sets.get(row[0], ())
        }
        if faces and faces <= specimen and any("CF" in row for row in card.rows):
            return f"slave set {slave}, master set {master}"
    return None


def _audit_requests(
    model: _Model, wedge: Wedge, reaction: str | None
) -> EvidenceRequestAudit:
    """Check an explicit deck for every request the readers depend on."""

    def requested(keyword: str, whole: Iterable[int]) -> set[str]:
        """Variables a keyword asks for over at least the ``whole`` labels."""
        option, sets = (
            ("NSET", model.node_sets)
            if keyword == "NODEFILE"
            else ("ELSET", model.element_sets)
        )
        return {
            word
            for card in model.named(keyword)
            if card.options.get("TOTALS") != "ONLY"
            if option not in card.options
            or set(whole) <= set(sets.get(card.options[option], ()))
            for row in card.rows
            for word in row
        }

    nodes = requested("NODEFILE", [*wedge.front.tolist(), *wedge.back.tolist()])
    elements = requested("ELPRINT", wedge.element_id.tolist())
    energy = {w for c in model.named("ELPRINT", "ELFILE") for r in c.rows for w in r}
    outputs = model.named(*_OUTPUT_CARDS)
    tied = _tied(model)
    pairs = zip(wedge.front.tolist(), wedge.back.tolist(), strict=True)
    present = {
        "step:direct": all(
            c.options.get("DIRECT", "NO") != "NO" for c in model.named("DYNAMIC")
        ),
        "step:no_time_points": not model.named("TIMEPOINTS")
        and all("TIMEPOINTS" not in c.options for c in outputs),
        **{f"node_file:{v.lower()}": v in nodes for v in ("U", "V", "A")},
        **{f"el_print:{v.lower()}": v in elements for v in ("S", "PEEQ")},
        # CalculiX prints an explicit run's energies only if a card asks for one.
        "el_print:energy": bool(energy & {"ELSE", "ELKE", "ENER"}),
        "output:matched_frequency": len(
            {c.options.get("FREQUENCY", "1") for c in outputs}
        )
        == 1,
        "wall:reaction": reaction is not None,
        "equation:face_ties": all(
            (frozenset({a, b}), dof) in tied
            for a, b in pairs
            if a != b
            for dof in (1, 3)
        ),
    }
    return EvidenceRequestAudit.checked(
        missing=(token for token, ok in present.items() if not ok),
        n_required=len(present),
    )


def _token(word: str) -> str:
    return re.sub(r"[^A-Z0-9_.+-]", "_", word) or "_"


def read_deck(deck_text: str, *, source_units: str) -> Deck:
    """Read a deck once for the facts, the wedge and the wall-force name.

    Never raises on deck content: a construct the reader cannot resolve is a
    token in ``facts.unparsable``, and an unsupported shape has no ``wedge``.
    """
    factors = unit_factors(source_units)
    cards = list(_cards(deck_text))
    unparsable = {
        f"unread_card:{_token(c.keyword)}"
        for c in cards
        if c.keyword not in _READ_CARDS
    }
    hidden = any(c.keyword == "INCLUDE" or "INPUT" in c.options for c in cards)
    if hidden:
        unparsable.add("include")
    dynamic = [c for c in cards if c.keyword == "DYNAMIC"]
    one_step = len(dynamic) == 1 == sum(c.keyword == "STEP" for c in cards)
    if not one_step:
        unparsable.add("unsupported_step_count")

    wedge: Wedge | None = None
    part: PartTraits | None = None
    material: MaterialInput | None = None
    reaction: str | None = None
    velocity: tuple[tuple[frozenset[int], int, float], ...] | None = None
    audit = EvidenceRequestAudit.unsupported()
    explicit = one_step and "EXPLICIT" in dynamic[0].options
    end_time: float | None = None
    step_limited = False
    try:
        if one_step:
            increment, duration = (float(v) for v in dynamic[0].rows[0][:2])
            end_time = duration * factors["time"]
            step = next(c for c in cards if c.keyword == "STEP")
            allowed = int(step.options.get("INC", "100"))
            step_limited = allowed * increment < duration * (1.0 - 1e-9)
        model = _Model(cards)
        wedge, section = _read_wedge(model)
        material = _read_material(model, section.options["MATERIAL"], factors)
        part = PartTraits(
            part_id=mint_ids([section.options["ELSET"]])[section.options["ELSET"]],
            material_id=material.material_id,
            discretisation="solid",
            under_integrated=False,
        )
        velocity = _axial_velocity(model, wedge, factors["velocity"])
        if velocity is None:
            unparsable.add("initial_velocity")
        reaction = _reaction(model, wedge)
        if explicit:
            audit = _audit_requests(model, wedge, reaction)
    except (ValueError, KeyError, IndexError, StopIteration) as why:
        wedge = part = material = velocity = None
        audit = EvidenceRequestAudit.unsupported()
        unparsable.add(str(why) if isinstance(why, _Refused) else "unreadable_deck")

    # `TYPE=PLASTIC STRAIN` is a strain tensor CalculiX relaxes through stress,
    # so no equivalent plastic strain can be stated from it.
    initial_types = {
        c.options.get("TYPE", "") for c in cards if c.keyword == "INITIALCONDITIONS"
    }
    unparsable |= {
        f"initial_condition:{_token(kind)}" for kind in initial_types - {"VELOCITY"}
    }
    boundary = [c for c in cards if c.keyword == "BOUNDARY"]
    facts = InputFacts(
        parts=(part,) if part else (),
        materials=(material,) if material else (),
        time_integration=("explicit" if explicit else "implicit") if one_step else None,
        dimension=2 if wedge else None,
        plane_strain=False if wedge else None,
        end_time=end_time,
        other_termination_criteria=frozenset({"step_limit"} if step_limited else ()),
        # CalculiX scales mass by itself when the step exceeds the stable one,
        # which the deck alone does not show.
        mass_scaling_enabled=None,
        erosion_enabled=None if unparsable else False,
        contact_defined=None
        if hidden
        else any(c.keyword == "CONTACTPAIR" for c in cards),
        prescribed_motion_defined=None
        if unparsable
        else any(
            c.options.keys() - {"OP"} or any(_prescribed_value(r) for r in c.rows)
            for c in boundary
        ),
        damping_defined=None if hidden else any(c.keyword == "DAMPING" for c in cards),
        rigid_planes=(),
        particle_pairwise_conservative=None,
        smoothing_length_scale_bounds=None,
        unparsable=frozenset(unparsable),
        solver="calculix",
        evidence_request_audit=EvidenceRequestAudit.unassessed_input()
        if hidden
        else audit,
        initial_state=InitialStateFacts(
            velocity=None if hidden else velocity,
            hardening=()
            if wedge and not hidden and initial_types <= {"VELOCITY"}
            else None,
        ),
    )
    return Deck(facts, wedge, reaction)


@dataclass(frozen=True)
class CalculiXInputReader:
    """Reads a tied-wedge ``.inp`` deck."""

    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        return read_deck(deck_text, source_units=source_units).facts
