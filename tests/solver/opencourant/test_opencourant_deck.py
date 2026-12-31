"""The OpenCourant deck of a rod on a rigid wall (ADR-0082).

``tied_wedge`` holds a deck that OpenCourant ran to a normal end. ``_VERIFIED``
describes the same rod, but starting on the wall, as in ``truncated_crash``. ``_ROD``
is another, so a value fixed in the writer shows. It leaves the gap to the wall at
its default.
"""

from __future__ import annotations

import gzip
import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from tests.solver.opencourant.fixtures import FIXTURES

from structbench.core import RigidPlane
from structbench.solver.opencourant._files import join_decks, split_deck
from structbench.solver.opencourant._rod_deck import RodImpact
from structbench.solver.opencourant.input import OpenCourantInputReader

_VERIFIED = RodImpact(
    radius=5.0,
    length=40.0,
    n_r=4,
    n_z=32,
    youngs=124000.0,
    poisson=0.34,
    density=0.00896,
    yield_stress=200.0,
    hardening=500.0,
    v0=150.0,
    end_time=2.0**-8,
    output_interval=2.0**-10,
    time_step=2.0**-20,
    initial_gap=0.0,
)
_ROD = RodImpact(
    radius=3.0,
    length=10.0,
    n_r=3,
    n_z=5,
    youngs=1000.0,
    poisson=0.3,
    density=0.001,
    yield_stress=1e9,
    hardening=0.0,
    v0=12.5,
    end_time=2.0**-6,
    output_interval=2.0**-9,
    time_step=2.0**-18,
    wedge_angle_deg=3.0,
)
_HALF_ANGLE = math.radians(1.5)


def _block(deck: str, keyword: str) -> list[str]:
    """The lines under the one ``keyword`` line, without comments."""
    lines = deck.splitlines()
    assert lines.count(keyword) == 1, keyword
    block = []
    for line in lines[lines.index(keyword) + 1 :]:
        if line.startswith("/"):
            break
        if not line.startswith("#"):
            block.append(line)
    return block


def _numbers(line: str) -> list[float]:
    return [float(word) for word in line.split()]


def _nodes(deck: str) -> dict[int, np.ndarray]:
    rows = [_numbers(line) for line in _block(deck, "/NODE")]
    return {int(label): np.array(xyz) for label, *xyz in rows}


def _bricks(deck: str) -> dict[int, list[int]]:
    rows = [[int(n) for n in line.split()] for line in _block(deck, "/BRICK/1")]
    return {label: corners for label, *corners in rows}


def _group(deck: str, label: int) -> list[int]:
    return [
        int(n)
        for line in _block(deck, f"/GRNOD/NODE/{label}")[1:]
        for n in line.split()
    ]


# --- the whole deck -----------------------------------------------------------


def test_the_deck_is_the_one_that_ran() -> None:
    ran = (FIXTURES / "tied_wedge" / "tied_wedge_0000.rad").read_text()
    assert replace(_VERIFIED, initial_gap=1e-3).input_deck() == ran


def test_the_deck_without_a_gap_is_the_one_that_ran() -> None:
    path = FIXTURES / "truncated_crash" / "truncated_crash_0000.rad.gz"
    ran = gzip.decompress(path.read_bytes()).decode()

    def data(deck: str) -> list[str]:
        starter, engine = split_deck(deck)
        lines = [ln for ln in starter.splitlines() if not ln.startswith("#")]
        return lines + engine.splitlines()

    pairs = zip(data(ran), data(_VERIFIED.input_deck()), strict=True)
    # The title and the material's name.
    assert [a for a, b in pairs if a != b] == ["copper wedge 2deg 4x32x1", "copper"]


def test_the_same_rod_gives_the_same_deck() -> None:
    assert replace(_ROD).input_deck() == _ROD.input_deck()
    assert replace(_ROD, v0=13.0).input_deck() != _ROD.input_deck()


def test_a_whole_number_is_written_like_a_float() -> None:
    # A dataset's TOML gives ``v0 = 150`` as an int, and columns are fixed.
    whole = replace(
        _VERIFIED,
        **{"radius": 5, "length": 40, "youngs": 124000, "yield_stress": 200},
        **{"hardening": 500, "v0": 150, "wedge_angle_deg": 2, "initial_gap": 0},
    )
    assert whole.input_deck() == _VERIFIED.input_deck()


def test_the_text_splits_into_a_starter_and_an_engine_deck() -> None:
    deck = _ROD.input_deck()
    starter, engine = split_deck(deck)
    assert starter.startswith("#RADIOSS STARTER\n") and starter.endswith("\n/END\n")
    assert engine.startswith("#RADIOSS ENGINE\n/RUN/STRUCTBENCH/1\n")
    name, _, units, work_units = _block(starter, "/BEGIN")
    assert name.strip() == "STRUCTBENCH"
    assert units.split() == work_units.split() == ["g", "mm", "ms"]
    assert join_decks(starter, engine) == deck


# --- the mesh -----------------------------------------------------------------


def test_the_wedge_is_centred_on_x() -> None:
    nodes = _nodes(_ROD.input_deck())
    assert list(nodes) == list(range(1, 6 * 7 + 1))
    places = Counter()
    for x, y, z in nodes.values():
        r = math.hypot(x, y)
        angle = math.atan2(y, x) if r else 0.0
        assert abs(angle) == pytest.approx(_HALF_ANGLE if r else 0.0, abs=1e-12)
        places[round(r, 9), round(z, 9), int(np.sign(angle))] += 1
    expected = [(0.0, 2.0 * j, 0) for j in range(6)]
    expected += [
        (float(i), 2.0 * j, s) for i in (1, 2, 3) for j in range(6) for s in (-1, 1)
    ]
    assert places == Counter(expected)


def test_the_axis_column_is_collapsed_bricks() -> None:
    deck = _ROD.input_deck()
    nodes, bricks = _nodes(deck), _bricks(deck)
    assert "/PENTA6" not in deck
    assert list(bricks) == list(range(1, 3 * 5 + 1))
    axis = {label for label, (x, y, _) in nodes.items() if x == y == 0.0}
    for label, (a, b, c, d, e, f, g, h) in bricks.items():
        if label <= 5:
            assert (a, e) == (d, h) and {a, e} <= axis
            assert len({a, b, c, e, f, g}) == 6
        else:
            assert len({a, b, c, d, e, f, g, h}) == 8
            assert not axis & {a, b, c, d, e, f, g, h}


@pytest.mark.parametrize("rod", [_ROD, _VERIFIED, replace(_ROD, n_r=1)])
def test_the_bricks_fill_the_wedge(rod: RodImpact) -> None:
    deck = rod.input_deck()
    nodes, bricks = _nodes(deck), _bricks(deck)
    assert len(nodes) == (2 * rod.n_r + 1) * (rod.n_z + 1)
    assert len(bricks) == rod.n_r * rod.n_z
    volume = 0.0
    for corners in bricks.values():
        bottom, top = np.split(np.array([nodes[n] for n in corners]), 2)
        rise = top - bottom
        assert rise == pytest.approx(np.tile([0.0, 0.0, rod.length / rod.n_z], (4, 1)))
        x, y = bottom[:, 0], bottom[:, 1]
        area = 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))
        assert area > 0.0  # numbered so that the solver sees a positive volume
        volume += area * rise[0, 2]
    angle = math.radians(rod.wedge_angle_deg)
    assert volume == pytest.approx(0.5 * rod.radius**2 * math.sin(angle) * rod.length)


# --- the cards ----------------------------------------------------------------


def test_the_solid_is_heph_with_the_verified_viscosity() -> None:
    _, flags, viscosity, _ = _block(_ROD.input_deck(), "/PROP/SOLID/1")
    isolid, _, _, icpre, *_ = _numbers(flags)
    assert (isolid, icpre) == (24, 2)
    # A zero q_b would ask for the default, 0.05.
    assert _numbers(viscosity)[:2] == [1.1, 1e-6]


def test_the_material_and_the_speed_reach_their_cards() -> None:
    deck = _ROD.input_deck()
    _, density, elastic, plastic, rate, _ = _block(deck, "/MAT/PLAS_JOHNS/1")
    assert _numbers(density)[0] == 0.001
    assert _numbers(elastic) == [1000.0, 0.3, 0]
    # a, b, n, and no failure strain or stress cap.
    assert _numbers(plastic) == [1e9, 0.0, 1.0, 0.0, 0.0]
    assert _numbers(rate)[0] == 0.0
    _, velocity = _block(deck, "/INIVEL/TRA/1")
    assert _numbers(velocity) == [0.0, 0.0, -12.5, 4, 0]
    assert _group(deck, 4) == list(_nodes(deck))


def test_each_cut_face_is_held_along_its_own_normal() -> None:
    deck = _ROD.input_deck()
    nodes = _nodes(deck)
    held = [_block(deck, f"/BCS/{k}")[1].split() for k in (1, 2, 3)]
    assert held == [
        ["110", "000", "0", "1"],
        ["001", "000", "1", "2"],
        ["001", "000", "2", "3"],
    ]
    axis, *faces = (_group(deck, k) for k in (1, 2, 3))
    assert all(tuple(nodes[n][:2]) == (0.0, 0.0) for n in axis)
    for skew, face, side in zip((1, 2), faces, (-1, 1), strict=True):
        _, _, second, third = _block(deck, f"/SKEW/FIX/{skew}")
        in_plane, normal = np.array(_numbers(second)), np.array(_numbers(third))
        assert np.linalg.norm(normal) == pytest.approx(1.0)
        assert in_plane @ normal == pytest.approx(0.0, abs=1e-15)
        for n in face:
            assert normal @ nodes[n] == pytest.approx(0.0, abs=1e-12)
            assert np.sign(nodes[n][1]) == side
    assert sorted(axis + faces[0] + faces[1]) == list(nodes)


def test_the_wall_is_smooth_and_faces_the_rod() -> None:
    _, _, contact, point, towards = _block(_ROD.input_deck(), "/RWALL/PLANE/1")
    assert _numbers(contact)[1] == 0.0  # friction
    assert _numbers(point) == [0.0, 0.0, -1e-3]  # 1 um below the rod
    assert _numbers(towards) == [0.0, 0.0, 1.0]


@pytest.mark.parametrize("gap", [0.0, 1e-3, 0.05])
def test_the_gap_moves_the_wall_and_not_the_rod(gap: float) -> None:
    deck = replace(_ROD, initial_gap=gap).input_deck()
    point = _block(deck, "/RWALL/PLANE/1")[3]
    assert _numbers(point) == [0.0, 0.0, -gap]
    assert "-0" not in point.split()
    assert _block(deck, "/NODE") == _block(_ROD.input_deck(), "/NODE")
    assert min(z for _, _, z in _nodes(deck).values()) == 0.0


@pytest.mark.parametrize(
    ("rod", "wall_z"),
    [(_ROD, -1e-6), (_VERIFIED, 0.0), (replace(_VERIFIED, initial_gap=0.2), -2e-4)],
)
def test_the_reader_takes_the_wall_where_it_is(rod: RodImpact, wall_z: float) -> None:
    facts = OpenCourantInputReader().read_input_facts(
        rod.input_deck(), source_units="g-mm-ms"
    )
    assert facts.unparsable == frozenset()
    (wall,) = facts.rigid_planes
    assert wall == RigidPlane((0.0, pytest.approx(wall_z), 0.0), (0.0, 1.0, 0.0))


@pytest.mark.parametrize("rod", [_ROD, _VERIFIED])
def test_the_clock_is_exact_and_the_run_outlasts_it(rod: RodImpact) -> None:
    engine = split_deck(rod.input_deck())[1]
    ((start, interval, end),) = map(_numbers, _block(engine, "/ANIM/DT"))
    assert (start, interval, end) == (0.0, rod.output_interval, rod.end_time)
    assert _numbers(*_block(engine, "/TFILE")) == [rod.output_interval]
    assert _numbers(*_block(engine, "/DTIX")) == [rod.time_step] * 2
    (stop,) = _numbers(*_block(engine, "/RUN/STRUCTBENCH/1"))
    assert stop == rod.end_time + 4 * rod.time_step
    assert stop - rod.end_time < rod.output_interval / 2


def test_the_fields_a_case_needs_are_asked_for() -> None:
    asked = split_deck(_ROD.input_deck())[1].splitlines()
    assert {
        *("/ANIM/VECT/DISP", "/ANIM/VECT/VEL", "/ANIM/VECT/ACC"),
        *("/ANIM/ELEM/EPSP", "/ANIM/ELEM/P", "/ANIM/BRICK/TENS/STRESS"),
    } <= set(asked)


# --- the parameters -----------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        *("radius", "length", "youngs", "density", "yield_stress", "v0"),
        *("end_time", "output_interval", "time_step"),
    ],
)
@pytest.mark.parametrize("value", [0.0, -1.0, math.inf, math.nan])
def test_a_size_that_is_not_positive_and_finite_is_refused(
    name: str, value: float
) -> None:
    with pytest.raises(ValueError, match=name):
        replace(_ROD, **{name: value})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        *(("n_r", 0), ("n_z", 0), ("n_r", -1)),
        *(("poisson", 0.5), ("poisson", -0.1), ("poisson", math.nan)),
        *(("n_r", 4.0), ("n_z", 4.0), ("n_r", True), ("n_z", True)),
        *(("hardening", -1.0), ("hardening", math.inf)),
        *(("initial_gap", -1e-3), ("initial_gap", math.inf), ("initial_gap", math.nan)),
        *(("wedge_angle_deg", 0.0), ("wedge_angle_deg", 45.0)),
        *(("wedge_angle_deg", -2.0), ("wedge_angle_deg", math.nan)),
    ],
)
def test_a_value_out_of_range_is_refused(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        replace(_ROD, **{name: value})


def test_a_gap_the_wall_does_not_reach_across_is_refused() -> None:
    # The wall ignores nodes that start farther than its search distance, 0.2 mm.
    replace(_VERIFIED, initial_gap=0.2)
    with pytest.raises(ValueError, match="initial_gap must be at most 0.2 mm"):
        replace(_VERIFIED, initial_gap=0.201)


def test_a_gap_that_is_long_for_the_rod_is_refused() -> None:
    replace(_ROD, initial_gap=0.099)
    with pytest.raises(ValueError, match="initial_gap must be below 0.01 of length"):
        replace(_ROD, initial_gap=0.1)


def test_a_gap_the_rod_crosses_in_one_step_is_refused() -> None:
    # OpenCourant stops the face in that step, before it writes the first frame.
    one_step = _VERIFIED.v0 * _VERIFIED.time_step
    replace(_VERIFIED, initial_gap=1.01 * one_step)
    for gap in (0.5 * one_step, one_step):
        with pytest.raises(ValueError, match="initial_gap must be zero or exceed"):
            replace(_VERIFIED, initial_gap=gap)


@pytest.mark.parametrize(
    ("wedge_angle", "name", "fits", "too_large"),
    [
        *((3.0, "length", 99999.0, 1e5), (3.0, "radius", 99999.0, 1e5)),
        # The front face's y is negative, and its sign takes one of the columns.
        (44.0, "radius", 26000.0, 27000.0),
    ],
)
def test_a_coordinate_wider_than_its_columns_is_refused(
    wedge_angle: float, name: str, fits: float, too_large: float
) -> None:
    rod = replace(_ROD, wedge_angle_deg=wedge_angle)
    rows = _block(replace(rod, **{name: fits}).input_deck(), "/NODE")
    assert {len(row) for row in rows} == {10 + 3 * 20}
    with pytest.raises(ValueError, match=f"{name} is too large"):
        replace(rod, **{name: too_large})


@pytest.mark.parametrize(
    ("clock", "message"),
    [
        ({"end_time": 2.5 * 2.0**-9}, "output intervals"),
        ({"end_time": 2.0**-10}, "output intervals"),
        ({"time_step": 2.0**-9 / 100.5}, "time steps"),
        ({"time_step": 2.0**-8}, "time steps"),
        # The four extra steps would reach half an interval.
        ({"time_step": 2.0**-12}, "exceed 8 time steps"),
    ],
)
def test_a_clock_that_does_not_divide_is_refused(
    clock: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_ROD, **clock)


def test_the_limits_themselves_are_accepted() -> None:
    replace(_ROD, n_r=1, n_z=1, poisson=0.0, hardening=0.0).input_deck()
    # 0.3 / 0.1 is not 3.0 in floating point.
    clock = {"end_time": 0.3, "output_interval": 0.1, "time_step": 0.1 / 9}
    replace(_ROD, initial_gap=0.0, **clock).input_deck()
