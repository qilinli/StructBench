"""The offline OpenCourant deck reader on a tied wedge.

The deck is one OpenCourant ran. Every refusal here is that deck with one edit.
"""

from __future__ import annotations

import gzip
import math
import random
import re

import numpy as np
import pytest
from opencourant_fixtures import FIXTURES, UNITS

from structbench.core import (
    EvidenceRequestAudit,
    InputFacts,
    PartTraits,
    RigidPlane,
)
from structbench.solvers.opencourant._records import Deck, Wedge
from structbench.solvers.opencourant.deck import RodImpact
from structbench.solvers.opencourant.input import OpenCourantInputReader, read_deck

_DECK = (FIXTURES / "tied_wedge" / "tied_wedge_0000.rad").read_text()
_LISTING = (FIXTURES / "tied_wedge" / "tied_wedge_0000.out").read_text()
_STARTER, _ENGINE = _DECK.split("#RADIOSS ENGINE\n")

_ANALYSIS = "         0                   0         0\n/SPMD"
_SOLID = "        24         4         0         2         0         0"
_YIELD = "                 200                 500                   1"
_VELOCITY = "                   0                   0                -150         4"
_ANIMATION = "0.0 0.0009765625 0.00390625"
_FIXED_STEP = "9.5367431640625e-07 9.5367431640625e-07"
_LAST, _INTERVAL, _STEP = 2.0**-8, 2.0**-10, 2.0**-20  # the same clock [ms]
_HALF_STEP_OVER = 1.0 / (10**10 + 0.5)  # 1 ms is this many steps and a half [ms]
_WALL_SEARCH = "                 0.2                   0"
_WALL_FOOT = "ZM\n                   0                   0              -0.001"
_PART_HISTORY = (
    "IE        KE        XMOM      YMOM      ZMOM      MASS      "
    "HE        RKE       RIE       PW        \n#      Obj\n         1\n"
)
_CORNER_CELL = (
    "       128       283       284       288       287"
    "       292       293       297       296\n"
)
_INNER_CELL = (
    "        34         3         4         8         7"
    "        12        13        17        16\n"
)
_ELASTIC = re.sub(
    r"/MAT/PLAS_JOHNS/1\n((?:.*\n){4}.*0\.34).*\n(?:.*\n){6}",
    r"/MAT/ELAST/1\n\1\n",
    _DECK,
)


def _read(deck: str = _DECK) -> Deck:
    return read_deck(deck, source_units=UNITS)


def _edited(old: str, new: str) -> Deck:
    assert _DECK.count(old) == 1
    return _read(_DECK.replace(old, new))


def _wedge(deck: Deck) -> Wedge:
    assert deck.wedge is not None
    return deck.wedge


def _audit(deck: Deck) -> EvidenceRequestAudit:
    assert deck.facts.evidence_request_audit is not None
    return deck.facts.evidence_request_audit


# --- the deck that ran --------------------------------------------------------


def test_the_deck_establishes_an_axisymmetric_explicit_impact() -> None:
    facts = OpenCourantInputReader().read_input_facts(_DECK, source_units=UNITS)
    assert facts == _read().facts
    assert facts.solver == "opencourant"
    assert facts.unparsable == frozenset()
    assert (facts.dimension, facts.plane_strain) == (2, False)
    assert facts.time_integration == "explicit"
    assert facts.end_time == pytest.approx(3.90625e-06)
    assert facts.other_termination_criteria == frozenset()
    assert facts.contact_defined is True
    assert facts.rigid_planes == (RigidPlane((0.0, -1e-6, 0.0), (0.0, 1.0, 0.0)),)
    assert facts.mass_scaling_enabled is False
    assert facts.erosion_enabled is False
    assert facts.prescribed_motion_defined is False
    assert facts.damping_defined is False


def test_the_part_and_its_material_are_in_si() -> None:
    facts = _read().facts
    assert facts.parts == (PartTraits(1, 1, "solid", True),)
    (material,) = facts.materials
    assert material.material_id == 1
    assert material.canonical_model == "elastic_plastic_isotropic"
    assert material.density == pytest.approx(8960.0)
    assert material.youngs_modulus == pytest.approx(124e9)
    assert material.poisson_ratio == pytest.approx(0.34)
    assert material.shear_modulus == pytest.approx(124e9 / 2.68)
    assert material.yield_table is not None
    assert material.yield_table[0] == (0.0, 10.0)
    assert material.yield_table[1] == pytest.approx((200e6, 5200e6))


def test_an_elastic_deck_needs_no_plastic_strain() -> None:
    deck = _read(_ELASTIC.replace("/ANIM/ELEM/EPSP\n", ""))
    (material,) = deck.facts.materials
    assert material.canonical_model == "linear_elastic"
    assert material.yield_table is None
    assert deck.facts.unparsable == frozenset()
    assert _audit(deck).status == "checked" and not _audit(deck).missing


def test_the_wedge_is_the_rod_in_r_and_z() -> None:
    wedge = _wedge(_read())
    assert wedge.half_angle == pytest.approx(math.radians(1.0), rel=1e-12)
    assert wedge.revolution_factor == pytest.approx(
        2.0 * math.pi / math.sin(math.radians(2.0))
    )
    assert wedge.front.shape == wedge.back.shape == (5 * 33,)
    assert wedge.element_id.tolist() == list(range(1, 129))
    assert wedge.quads.shape == (128, 4)

    assert (np.diff(wedge.front) > 0).all()
    assert wedge.front[:7].tolist() == [1, 2, 3, 4, 5, 10, 11]
    assert wedge.back[:7].tolist() == [1, 6, 7, 8, 9, 10, 15]
    on_axis = wedge.coords[:, 0] == 0.0
    assert on_axis.sum() == 33
    np.testing.assert_array_equal(wedge.front == wedge.back, on_axis)

    radii, heights = np.linspace(0.0, 5.0, 5), np.linspace(0.0, 40.0, 33)
    expected = [(r, z) for z in heights for r in radii]
    np.testing.assert_allclose(wedge.coords, expected, atol=1e-12)


def test_every_cell_runs_counterclockwise_from_its_inner_bottom_corner() -> None:
    wedge = _wedge(_read())
    assert wedge.quads[0].tolist() == [0, 1, 6, 5]
    corners = wedge.coords[wedge.quads]
    offsets = [(0.0, 0.0), (1.25, 0.0), (1.25, 1.25), (0.0, 1.25)]
    np.testing.assert_allclose(
        corners - corners[:, :1], np.tile(offsets, (128, 1, 1)), atol=1e-12
    )


def test_mass_and_kinetic_energy_match_the_listing() -> None:
    deck = _read()
    wedge, state = _wedge(deck), deck.facts.initial_state
    assert state is not None and state.velocity is not None
    assert state.hardening == ()
    ((nodes, dof, speed),) = state.velocity
    assert (nodes, dof, speed) == (frozenset(wedge.front.tolist()), 2, -150.0)

    corners = wedge.coords[wedge.quads] * 1e-3
    (width, height) = (corners[:, 2] - corners[:, 0]).T
    volume = 2.0 * math.pi * (corners[:, :, 0].mean(axis=1) * width * height).sum()
    mass = deck.facts.materials[0].density * volume

    # The solver's own totals for the wedge, in g and mJ.
    listed_mass = re.search(r"^ +(0\.1563\d+) ", _LISTING, re.MULTILINE)
    listed_energy = re.search(r" (1\.7589\d+E\+03) ", _LISTING)
    assert listed_mass and listed_energy
    turn = wedge.revolution_factor * 1e-3
    assert mass == pytest.approx(float(listed_mass[1]) * turn, rel=1e-9)
    assert 0.5 * mass * speed**2 == pytest.approx(
        float(listed_energy[1]) * turn, rel=1e-8
    )


def test_the_clocks_and_history_ids_stay_in_deck_units() -> None:
    deck = _read()
    assert deck.field_interval == deck.history_interval == 2.0**-10
    assert deck.fixed_dt == 2.0**-20
    assert deck.part_ids == deck.wall_ids == (1,)


@pytest.mark.parametrize("card", [_ANIMATION, "0.0 0.0009765625"])
def test_the_animation_card_may_leave_out_its_stop_time(card: str) -> None:
    deck = _edited(_ANIMATION, card)
    assert deck.facts.unparsable == frozenset()
    assert deck.field_interval == 2.0**-10
    assert not _audit(deck).missing


# --- when it asks the run to end ----------------------------------------------


def _clocked(
    end: float, animation: str = _ANIMATION, fixed_step: str = _FIXED_STEP
) -> InputFacts:
    deck = _DECK
    for old, new in (
        ("0.003910064697265625", repr(end)),
        (_ANIMATION, animation),
        (_FIXED_STEP, fixed_step),
    ):
        assert deck.count(old) == 1
        deck = deck.replace(old, new)
    facts = _read(deck).facts
    assert facts.unparsable == frozenset()
    return facts


def test_the_four_padding_steps_are_not_part_of_the_request() -> None:
    assert _clocked(_LAST + 4 * _STEP).end_time == _LAST * 1e-3


@pytest.mark.parametrize(
    ("end_time", "output_interval", "time_step"),
    [(2.0**-6, 2.0**-9, 2.0**-18), (0.3, 0.1, 0.1 / 9), (0.05, 0.001, 1e-5)],
)
def test_a_written_deck_asks_for_its_own_end_time(
    end_time: float, output_interval: float, time_step: float
) -> None:
    rod = RodImpact(
        **{"radius": 3.0, "length": 10.0, "n_r": 2, "n_z": 2, "v0": 12.5},
        **{"youngs": 1000.0, "poisson": 0.3, "density": 0.001},
        **{"yield_stress": 1.0, "hardening": 0.0},
        end_time=end_time,
        output_interval=output_interval,
        time_step=time_step,
        initial_gap=0.0,
    )
    facts = _read(rod.input_deck()).facts
    assert facts.unparsable == frozenset()
    assert facts.end_time == end_time * 1e-3


@pytest.mark.parametrize(
    "end",
    [
        pytest.param(_LAST + 5 * _STEP, id="five_steps"),
        pytest.param(_LAST + 3 * _STEP, id="three_steps"),
        pytest.param(_LAST * (1 + 1e-8) + 4 * _STEP, id="four_steps_and_a_little"),
        pytest.param(2 * _LAST, id="twice_as_long"),
        pytest.param(_LAST / 2 + 4 * _STEP, id="cut_short"),
    ],
)
def test_any_other_padding_keeps_the_time_on_run(end: float) -> None:
    assert _clocked(end).end_time == end * 1e-3


@pytest.mark.parametrize(("steps", "padded"), [(3, False), (4, True), (5, False)])
def test_the_padding_is_four_steps_however_short_they_are(
    steps: int, padded: bool
) -> None:
    last, step = 1.0, 2.0**-38
    end = last + steps * step
    facts = _clocked(end, f"0.0 {_INTERVAL} {last}", f"{step} {step}")
    assert facts.end_time == (last if padded else end) * 1e-3


@pytest.mark.parametrize(
    ("last", "animation", "step", "largest_step"),
    [
        pytest.param(_LAST, f"0.0 {_INTERVAL}", _STEP, _STEP, id="no_stop"),
        pytest.param(_LAST, f"0.0 {_INTERVAL} 0.0", _STEP, _STEP, id="zero_stop"),
        pytest.param(
            _LAST, f"{_INTERVAL} {_INTERVAL} {_LAST}", _STEP, _STEP, id="late_start"
        ),
        pytest.param(
            3.5 * _INTERVAL,
            f"0.0 {_INTERVAL} {3.5 * _INTERVAL}",
            _STEP,
            _STEP,
            id="stop_between_frames",
        ),
        pytest.param(
            _LAST, _ANIMATION, _INTERVAL / 100.5, _INTERVAL / 100.5, id="broken_step"
        ),
        pytest.param(
            1.0, "0.0 1.0 1.0", _HALF_STEP_OVER, _HALF_STEP_OVER, id="broken_tiny_step"
        ),
        pytest.param(
            _LAST, _ANIMATION, _INTERVAL / 8, _INTERVAL / 8, id="half_an_interval"
        ),
        pytest.param(_LAST, _ANIMATION, _STEP, 2 * _STEP, id="step_not_fixed"),
    ],
)
def test_four_steps_on_any_other_clock_keep_the_time_on_run(
    last: float, animation: str, step: float, largest_step: float
) -> None:
    end = last + 4 * step
    facts = _clocked(end, animation, f"{step} {largest_step}")
    assert facts.end_time == end * 1e-3


def test_four_steps_of_no_stated_size_keep_the_time_on_run() -> None:
    facts = _edited(f"/DTIX\n{_FIXED_STEP}\n", "").facts
    assert facts.unparsable == frozenset()
    assert facts.end_time == (_LAST + 4 * _STEP) * 1e-3


# --- the outputs it asks for --------------------------------------------------


def test_the_deck_asks_for_every_output_the_readers_need() -> None:
    audit = _audit(_read())
    assert (audit.status, audit.missing) == ("checked", frozenset())
    assert audit.n_required == 19


@pytest.mark.parametrize(
    ("old", "new", "missing"),
    [
        ("/ANIM/VECT/DISP\n", "", {"anim:disp"}),
        ("/ANIM/VECT/VEL\n", "", {"anim:vel"}),
        ("/ANIM/VECT/ACC\n", "", {"anim:acc"}),
        ("/ANIM/ELEM/EPSP\n", "", {"anim:epsp"}),
        ("/ANIM/BRICK/TENS/STRESS\n", "", {"anim:stress"}),
        (_ANIMATION, "0.0 0.0009765625 0.002", {"anim:whole_run"}),
        (_ANIMATION, "0.001953125 0.0009765625", {"anim:whole_run"}),
        (_ANIMATION, "0.0 0.00146484375", {"output:matched_frequency"}),
        (
            f"/ANIM/DT\n{_ANIMATION}\n",
            "",
            {"anim:dt", "anim:whole_run", "output:matched_frequency"},
        ),
        (
            "/TFILE\n0.0009765625\n",
            "",
            {"history:tfile", "output:matched_frequency"},
        ),
        ("IE        KE ", "IE           ", {"th_part:ke"}),
        ("IE        KE ", "          KE ", {"th_part:ie"}),
        ("      MASS", "          ", {"th_part:mass"}),
        ("FNX       FNY       FNZ", "FNX       FNY", {"th_rwall:fnz"}),
        (
            "/DTIX\n9.5367431640625e-07 9.5367431640625e-07\n",
            "",
            {"step:keeps_output_time"},
        ),
        (
            "9.5367431640625e-07 9.5367431640625e-07",
            "1e-06 1e-06",
            {"step:keeps_output_time"},
        ),
    ],
)
def test_an_output_the_deck_does_not_ask_for_is_named(
    old: str, new: str, missing: set[str]
) -> None:
    deck = _edited(old, new)
    assert deck.facts.unparsable == frozenset()
    assert _audit(deck).status == "checked"
    assert _audit(deck).missing == missing


def test_history_names_and_ids_may_take_several_rows() -> None:
    rows = "IE        KE\nMASS\n         7\n         8         1\n"
    deck = _edited(_PART_HISTORY, rows)
    assert deck.facts.unparsable == frozenset()
    assert not _audit(deck).missing


def test_a_history_of_another_part_is_not_the_specimens() -> None:
    deck = _edited(_PART_HISTORY, _PART_HISTORY.replace("   1\n", "   7\n"))
    assert deck.facts.unparsable == frozenset()
    assert _audit(deck).missing == {"th_part:ie", "th_part:ke", "th_part:mass"}


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param("IE        KE        MASS               1\n", id="id_among_names"),
        pytest.param("         1\nIE        KE        MASS\n", id="ids_first"),
        pytest.param("IE        KE\n         1\nMASS\n", id="name_after_ids"),
        pytest.param("IE        KE\n         1      MASS\n", id="name_among_ids"),
        pytest.param("IE KE     MASS\n         1\n", id="two_names_in_a_column"),
        pytest.param("IE        KE        MASS\n\n         1\n", id="blank_row"),
        pytest.param(f"{'IE':<100}KE\n         1\n", id="eleventh_column"),
    ],
)
def test_history_names_and_ids_on_the_wrong_rows_are_refused(rows: str) -> None:
    deck = _edited(_PART_HISTORY, rows)
    assert deck.facts.unparsable == {"unknown_card_layout:TH_PART"}
    assert _audit(deck) == EvidenceRequestAudit.unassessed_input()


@pytest.mark.parametrize(
    ("card", "token"),
    [
        # OpenCourant writes what the last card names for a part, here ``IE`` alone.
        ("/TH/PART/3\nrod\nIE\n         1\n", "unsupported_card_count:TH_PART"),
        ("/TH/RWALL/3\nwall\nFNZ\n         1\n", "unsupported_card_count:TH_RWALL"),
        ("/TH/NODE/3\nnodes\nDZ\n         1\n", "unread_card:TH_NODE"),
        ("/TH/NODE/3\nnodes\n?! 0x\n", "unread_card:TH_NODE"),
    ],
)
def test_another_history_group_is_refused(card: str, token: str) -> None:
    deck = _edited("/END\n", f"{card}/END\n")
    assert deck.facts.unparsable == {token}
    assert _audit(deck).status != "checked"


# --- the wall -----------------------------------------------------------------


def _lifted(height: float) -> str:
    """The deck with its wall at zero and its rod moved up."""
    node = re.compile(r"^( +\d+(?: +-?\d\.\d{14}){2})( +\d+\.\d{14})$", re.M)
    deck, n_nodes = node.subn(
        lambda row: f"{row[1]}{float(row[2]) + height:20.14f}", _with_wall()
    )
    assert n_nodes == 297
    return deck


def _with_wall(foot: str = "0", search: str = "0.2") -> str:
    deck = _DECK
    for old, new in (
        (_WALL_FOOT, f"{_WALL_FOOT[:-20]}{foot:>20}"),
        (_WALL_SEARCH, f"{search:>20}{0:>20}"),
    ):
        assert deck.count(old) == 1
        deck = deck.replace(old, new)
    return deck


@pytest.mark.parametrize(
    ("text", "height"),
    [
        pytest.param(_with_wall(), 0.0, id="touching"),
        pytest.param(_with_wall(foot="-0.05"), -5e-5, id="wall_below"),
        pytest.param(_lifted(0.001), 0.0, id="rod_above"),
        pytest.param(_lifted(0.15), 0.0, id="rod_well_above"),
    ],
)
def test_a_rod_may_start_a_small_gap_from_the_wall(text: str, height: float) -> None:
    deck = _read(text)
    assert deck.facts.unparsable == frozenset()
    (plane,) = deck.facts.rigid_planes
    assert plane.point == pytest.approx((0.0, height, 0.0))
    assert _audit(deck).status == "checked" and not _audit(deck).missing


@pytest.mark.parametrize(
    ("foot", "search"),
    [
        # Without a search distance the wall holds no node, not even one it touches.
        pytest.param("0", "0", id="touching_without_a_search"),
        pytest.param("-0.001", "0", id="gap_without_a_search"),
        pytest.param("-0.3", "0.2", id="gap_beyond_the_search"),
        pytest.param("0.001", "0.2", id="wall_inside_the_rod"),
    ],
)
def test_a_wall_that_would_not_stop_the_rod_is_refused(foot: str, search: str) -> None:
    facts = _read(_with_wall(foot, search)).facts
    assert facts.unparsable == {"unsupported_rigid_wall"}
    assert facts.rigid_planes == ()


# --- what is refused ----------------------------------------------------------


def _refuses_the_specimen(deck: Deck, token: str) -> None:
    assert deck.facts.unparsable == {token}
    assert deck.wedge is None
    assert deck.facts.parts == () and deck.facts.materials == ()
    assert deck.facts.dimension is None
    assert _audit(deck).status != "checked"


def test_the_penta6_axis_column_is_refused() -> None:
    bricks = re.compile(
        r"^( +\d+)( +\d+)( +\d+)( +\d+)\2( +\d+)( +\d+)( +\d+)\5$", re.M
    )
    wedges = [m.expand(r"\1\2\3\4\5\6\7") for m in bricks.finditer(_DECK)]
    assert len(wedges) == 32
    deck = bricks.sub("", _DECK).replace("/BRICK/1\n" + "\n" * 32, "/BRICK/1\n")
    penta6 = "\n".join(["/PENTA6/1", *wedges, "/GRNOD/NODE/1"])
    _refuses_the_specimen(
        _read(deck.replace("/GRNOD/NODE/1", penta6)), "unsupported_element_type:PENTA6"
    )


@pytest.mark.parametrize(
    ("old", "new", "token"),
    [
        (_ANALYSIS, _ANALYSIS.replace("0", "1", 1), "unsupported_dimension"),
        (_SOLID, _SOLID.replace("2  ", "0  "), "locked_solid:24"),
        (_SOLID, _SOLID.replace("2  ", "3  "), "locked_solid:24"),
        (_SOLID, _SOLID.replace("2  ", "1  "), "unsupported_icpre"),
        (_SOLID, _SOLID.replace("24", "17"), "unsupported_solid:17"),
        ("1.1               1e-06", "1.1                0.05", "unsupported_property"),
        ("/PROP/SOLID/1", "/PROP/TYPE6/1", "unsupported_property:TYPE6"),
        ("/MAT/PLAS_JOHNS/1", "/MAT/LAW36/1", "unsupported_material:LAW36"),
        (_YIELD, _YIELD[:-1] + "2", "unsupported_material"),
        (
            "rod\n         1         1",
            "rod\n         1         7",
            "dangling_reference",
        ),
        (
            "      2022         0",
            "      2019         0",
            "unsupported_input_version",
        ),
    ],
)
def test_an_unsupported_model_is_refused(old: str, new: str, token: str) -> None:
    _refuses_the_specimen(_edited(old, new), token)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(
            "         9    4.99923847578196    0.08726203218642    0.00000000000000",
            "         9    4.99923847578196    0.08726203218642    0.01000000000000",
            id="partners_at_two_heights",
        ),
        pytest.param(
            "         9    4.99923847578196    0.08726203218642",
            "         9    4.98923847578196    0.08726203218642",
            id="node_off_its_plane",
        ),
        pytest.param(_CORNER_CELL, "", id="corner_cell_lost"),
        pytest.param(_INNER_CELL, "", id="hole"),
        pytest.param(
            _INNER_CELL,
            _INNER_CELL + _INNER_CELL.replace("  34", " 999"),
            id="cell_twice",
        ),
    ],
)
def test_a_mesh_that_is_not_a_filled_symmetric_wedge_is_refused(
    old: str, new: str
) -> None:
    _refuses_the_specimen(_edited(old, new), "unsupported_deck_shape")


def test_a_wedge_that_starts_at_x_is_refused() -> None:
    """Rotated by a degree, so that one face lies on ``y = 0``."""
    turn = math.radians(1.0)

    def rotated(row: re.Match[str]) -> str:
        x, y = float(row[2]), float(row[3])
        x, y = (
            x * math.cos(turn) - y * math.sin(turn),
            x * math.sin(turn) + y * math.cos(turn),
        )
        return f"{row[1]}{x:20.14f}{y:20.14f}{row[4]}"

    node = re.compile(r"^( +\d+)( +-?\d\.\d{14})( +-?\d\.\d{14})( +\d+\.\d{14})$", re.M)
    deck, n_nodes = node.subn(rotated, _DECK)
    assert n_nodes == 297
    _refuses_the_specimen(_read(deck), "unsupported_deck_shape")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("   110 000", "   100 000", id="axis_free_in_y"),
        pytest.param(
            "   001 000         1         2",
            "   111 000         1         2",
            id="clamped",
        ),
        pytest.param(
            "   001 000         2         3",
            "   001 000         1         3",
            id="wrong_skew",
        ),
        pytest.param(
            "/BCS/3\nbc3\n#  Tra rot   skew_ID  grnod_ID\n"
            "   001 000         2         3\n",
            "",
            id="face_free",
        ),
    ],
)
def test_faces_not_held_in_their_planes_are_refused(old: str, new: str) -> None:
    _refuses_the_specimen(_edited(old, new), "unsupported_boundary_condition")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("              124000", "               1e308", id="modulus"),
        pytest.param(
            "              124000                0.34",
            "               1e300 -0.9999999999999999",
            id="shear_modulus",
        ),
        pytest.param("             0.00896", "               1e305", id="density"),
        pytest.param(_YIELD, _YIELD.replace("  200", "1e305"), id="yield_stress"),
        pytest.param(_YIELD, _YIELD.replace("  500", "1e308"), id="hardening"),
        pytest.param(
            "    4.99923847578196    0.08726203218642    0.00000000000000\n        10",
            "             1.7e308             1.7e308    0.00000000000000\n        10",
            id="radius",
        ),
    ],
)
def test_a_value_that_overflows_in_si_is_refused(old: str, new: str) -> None:
    _refuses_the_specimen(_edited(old, new), "nonfinite_si_value")


def test_a_start_velocity_that_overflows_in_si_is_refused() -> None:
    units = f"{'g':>20}{'mm':>20}{'ms':>20}\n"
    assert _DECK.count(units) == 2 and _DECK.count(_VELOCITY) == 1
    deck = _DECK.replace(units, f"{'kg':>20}{'m':>20}{'us':>20}\n")
    fast = _VELOCITY.replace("  -150", "-1e305")
    facts = read_deck(deck.replace(_VELOCITY, fast), source_units="kg-m-us").facts
    assert facts.unparsable == {"nonfinite_si_value"}
    assert facts.initial_state is not None and facts.initial_state.velocity is None
    assert read_deck(deck, source_units="kg-m-us").facts.unparsable == frozenset()


def test_a_deck_in_other_units_is_refused() -> None:
    deck = read_deck(_DECK, source_units="kg-m-s")
    _refuses_the_specimen(deck, "units_mismatch")
    assert _audit(deck) == EvidenceRequestAudit.unassessed_input()


def test_the_deck_the_starter_rejected_is_refused() -> None:
    path = FIXTURES / "error_termination" / "error_termination_0000.rad.gz"
    deck = _read(gzip.decompress(path.read_bytes()).decode())
    _refuses_the_specimen(deck, "dangling_reference")


@pytest.mark.parametrize("line", ["#include more.inc", "/INCLUDE/more.inc"])
def test_an_include_leaves_the_deck_unread(line: str) -> None:
    deck = _edited("/TITLE\n", f"{line}\n/TITLE\n")
    facts = deck.facts
    assert "include" in facts.unparsable
    assert deck.wedge is None
    assert _audit(deck) == EvidenceRequestAudit.unassessed_input()
    assert facts.time_integration is None
    assert facts.mass_scaling_enabled is None and facts.erosion_enabled is None
    assert facts.initial_state is not None
    assert facts.initial_state.velocity is None
    assert facts.initial_state.hardening is None


@pytest.mark.parametrize("text", [_STARTER, _DECK + "#RADIOSS ENGINE\n" + _ENGINE])
def test_a_deck_without_one_engine_part_states_no_clock(text: str) -> None:
    deck = _read(text)
    assert "missing_engine" in deck.facts.unparsable
    assert deck.facts.end_time is None and deck.facts.time_integration is None
    assert deck.field_interval is None and deck.fixed_dt is None
    assert _audit(deck) == EvidenceRequestAudit.unassessed_input()


@pytest.mark.parametrize(
    ("old", "new", "card"),
    [
        ("             0.00896", "            ********", "MAT_PLAS_JOHNS"),
        ("              124000", "                 NaN", "MAT_PLAS_JOHNS"),
        ("              124000", "               1e999", "MAT_PLAS_JOHNS"),
        (_SOLID, _SOLID.replace("        24", "\t24"), "PROP_SOLID"),
        (_SOLID, _SOLID.replace("        24", "      24.0"), "PROP_SOLID"),
        (_INNER_CELL, _INNER_CELL.replace("16\n", "16         1\n"), "BRICK"),
        (_INNER_CELL, _INNER_CELL.replace("  34", "  33"), "BRICK"),
        (_VELOCITY, _VELOCITY.replace("-150", "-1x0"), "INIVEL_TRA"),
        ("0.003910064697265625", "soon", "RUN"),
        (_ANIMATION, "0.0009765625", "ANIM_DT"),
        (_ANIMATION, f"{_ANIMATION} 1.0", "ANIM_DT"),
        (_ANIMATION, "0.0 -0.0009765625", "ANIM_DT"),
    ],
)
def test_a_malformed_card_is_named(old: str, new: str, card: str) -> None:
    deck = _edited(old, new)
    assert deck.facts.unparsable == {f"unknown_card_layout:{card}"}
    assert _audit(deck) == EvidenceRequestAudit.unassessed_input()


@pytest.mark.parametrize(
    "new",
    [
        pytest.param(_VELOCITY.replace("0", "5", 1), id="sideways"),
        pytest.param(_VELOCITY[:-1] + "2", id="one_face"),
    ],
)
def test_a_start_that_is_not_one_axial_velocity_is_refused(new: str) -> None:
    deck = _edited(_VELOCITY, new)
    assert deck.facts.unparsable == {"initial_velocity"}
    assert deck.facts.initial_state is not None
    assert deck.facts.initial_state.velocity is None
    assert deck.wedge is not None


def _with_engine_card(card: str) -> InputFacts:
    return _edited("/PRINT/-1000\n", f"/PRINT/-1000\n{card}").facts


def test_cards_that_change_the_run_are_stated() -> None:
    scaled = _with_engine_card("/DT/NODA/CST\n0.9 1e-6\n")
    assert scaled.mass_scaling_enabled is True
    assert scaled.unparsable == {"mass_scaling"}

    damped = _edited("/END\n", "/DAMP/1\ndamping\n                 0.1\n/END\n").facts
    assert damped.damping_defined is True
    assert damped.unparsable == {"unread_card:DAMP"}

    stopped = _edited("\n0.5 0.0\n", "\n0.5 1e-9\n").facts
    assert stopped.other_termination_criteria == {"min_timestep"}
    assert stopped.unparsable == frozenset()


def test_an_unknown_card_leaves_the_absent_ones_unknown() -> None:
    facts = _with_engine_card("/DYREL\n1.0 0.1\n")
    assert facts.unparsable == {"unread_card:DYREL"}
    assert facts.damping_defined is None
    assert facts.mass_scaling_enabled is None
    assert facts.contact_defined is True


def test_no_text_raises() -> None:
    rng = random.Random(0)
    lines = _DECK.splitlines(keepends=True)
    in_mesh = re.compile(r"^ +\d+( +-?\d+\.\d{14}){3}$|^( {2,}\d+){9}$")
    rows = [i for i, line in enumerate(lines) if not in_mesh.match(line)]
    texts = ["", "\n", "/", "/END", "\0", "#RADIOSS ENGINE\n", _ENGINE + _STARTER]
    for _ in range(150):
        row = rng.choice(rows)
        line = lines[row]
        at = rng.randrange(len(line))
        edit = rng.choice(
            ["", line * 2, line[:at], line[:at] + "x9/ -"[at % 5] + line[at + 1 :]]
        )
        texts.append("".join([*lines[:row], edit, *lines[row + 1 :]]))
    for text in texts:
        deck = _read(text)
        if deck.wedge is None:
            assert deck.facts.unparsable
