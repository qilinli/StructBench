"""The shipped example definitions of the single rod: the conformance cases."""

import hashlib
from importlib import resources

import numpy as np
import pytest

pytest.importorskip("scipy")

from structbench.core import (  # noqa: E402
    Case,
    ElementBlock,
    Metadata,
    Nodes,
    Response,
    unit_factors,
)
from structbench.datagen import definition, sampling  # noqa: E402

EXAMPLES = resources.files("structbench.datagen") / "examples"


def _dir(name="abaqus_conformance"):
    with resources.as_file(EXAMPLES / name) as path:
        return path


def _production_params(d, problem):
    point = sampling.sample_split(d.variables, d.regions, d.split(d.pilot.split))[0]
    return {**d.fixed, **point.params, d.levels.refine_key: d.levels.production}


def test_the_example_loads_and_names_its_pilots():
    d = definition.load_definition(_dir())
    assert d.name == "abaqus_conformance" and d.solver == "abaqus"
    assert d.split(d.pilot.split).probe and len(d.split(d.pilot.split).points) == 3
    assert d.levels.production in d.levels.pilot


def test_the_example_deck_is_byte_stable_and_requests_the_ledger():
    d, problem = definition.load_definition(_dir()), definition.load_problem(_dir())
    params = _production_params(d, problem)
    a, b = problem.input_deck(params, None), problem.input_deck(params, None)
    assert hashlib.sha256(a.encode()).digest() == hashlib.sha256(b.encode()).digest()
    assert "ALLPW" in a and "*DYNAMIC, EXPLICIT, SCALE FACTOR=0.5" in a


@pytest.mark.parametrize(
    "name", ["abaqus_conformance", "calculix_copper_rod", "opencourant_copper_rod"]
)
def test_the_example_qoi_returns_the_declared_names(name):
    path = _dir(name)
    d, problem = definition.load_definition(path), definition.load_problem(path)
    mesh = problem.mesh(_production_params(d, problem))
    n, e = len(mesh.node_labels), len(mesh.element_labels)
    case = Case(
        metadata=Metadata(case_id="x", dimension=2, source_units=d.units),
        nodes=Nodes(coords=mesh.coords * 1e-3, node_id=mesh.node_labels),
        elements={
            "solid": ElementBlock(
                connectivity=mesh.connectivity - 1,
                element_id=mesh.element_labels,
                part_id=np.ones(e, np.int64),
            )
        },
        materials=[],
        response=Response(
            time=np.array([0.0, 1e-6]),
            node={"displacement": np.zeros((2, n, 2), np.float32)},
            element={"solid": {"effective_plastic_strain": np.zeros((2, e))}},
            globals_={},
        ),
    )
    out = problem.qoi(case)
    assert tuple(out) == d.qoi.names
    assert all(isinstance(v, float) for v in out.values())


def test_the_example_deck_asks_for_every_output_the_instrument_requires():
    """The writer's own output block meets the Abaqus input-request requirement,
    and so does the conformance run's widened energy request."""
    from structbench.solvers.abaqus import read_abaqus_input_facts
    from structbench.solvers.abaqus.deck import with_all_energy
    from structbench.verification.measures import measure_case

    d, problem = definition.load_definition(_dir()), definition.load_problem(_dir())
    deck = problem.input_deck(_production_params(d, problem), None)
    for text in (deck, with_all_energy(deck)):
        facts = read_abaqus_input_facts(text, source_units=d.units)
        result = measure_case(None, facts, None, case_id="x")
        (row,) = [
            m
            for m in result.measurements
            if m.quantity == "input_requests_required_evidence"
        ]
        assert row.value == 0.0, row
        assert row.n_samples == 10  # rigid wall contact, CAX4R: every addition


def test_the_calculix_example_is_the_abaqus_rod_on_a_finer_mesh():
    ours = definition.load_definition(_dir("calculix_copper_rod"))
    theirs = definition.load_definition(_dir())
    assert (ours.solver, ours.dimension) == ("calculix", 2)
    same = {k: v for k, v in theirs.fixed.items() if k != "dt_scale"}
    assert {k: ours.fixed[k] for k in same} == same
    assert ours.qoi.names == theirs.qoi.names
    assert ours.qoi.tolerance == (0.01, 0.02)
    split = ours.split(ours.pilot.split)
    assert [p["v0"] for p in split.points] == [1.0e5, 1.5e5, 2.0e5]
    # The verified accuracy is the 8x64 mesh's, in the pilots and in production.
    assert (ours.levels.production, dict(split.categorical)) == (
        "2",
        {"refine": ("2",)},
    )
    params = _production_params(ours, None)
    mesh = definition.load_problem(_dir("calculix_copper_rod")).mesh(params)
    assert mesh.connectivity.shape == (8 * 64, 4)


def test_the_calculix_deck_asks_for_every_output_and_states_its_material():
    from structbench.solvers.calculix import CalculiXInputReader
    from structbench.verification.measures import measure_case

    path = _dir("calculix_copper_rod")
    d, problem = definition.load_definition(path), definition.load_problem(path)
    deck = problem.input_deck(_production_params(d, problem), None)
    facts = CalculiXInputReader().read_input_facts(deck, source_units=d.units)
    assert facts.unparsable == frozenset()
    (row,) = [
        m
        for m in measure_case(None, facts, None, case_id="x").measurements
        if m.quantity == "input_requests_required_evidence"
    ]
    assert (row.value, row.n_samples) == (0.0, 11)
    assert facts.end_time == pytest.approx(4e-4)
    (material,) = facts.materials
    assert material.yield_table == ((0.0, 10.0), (2.0e8, 5.2e9))


def test_the_opencourant_example_is_the_calculix_rod_in_other_units():
    ours = definition.load_definition(_dir("opencourant_copper_rod"))
    theirs = definition.load_definition(_dir("calculix_copper_rod"))
    assert (ours.solver, ours.dimension) == ("opencourant", 2)

    def rod_in_si(d):
        to_si = unit_factors(d.units)
        same = ("E", "nu", "L", "D", "sigma0", "H", "wedge_angle_deg")
        points = d.split(d.pilot.split).points
        return [
            *(d.fixed[k] for k in same),
            d.fixed["rho"] * to_si["density"],
            *(v * to_si["velocity"] for v in d.variables["v0"]),
            *(p["v0"] * to_si["velocity"] for p in points),
        ]

    assert rod_in_si(ours) == pytest.approx(rod_in_si(theirs), rel=1e-12)
    assert ours.qoi == theirs.qoi and ours.levels == theirs.levels
    params = _production_params(ours, None)
    mesh = definition.load_problem(_dir("opencourant_copper_rod")).mesh(params)
    assert mesh.connectivity.shape == (8 * 64, 4)


def test_the_opencourant_deck_asks_for_every_output_and_states_its_material():
    from structbench.solvers.opencourant import OpenCourantInputReader
    from structbench.verification.measures import measure_case

    path = _dir("opencourant_copper_rod")
    d, problem = definition.load_definition(path), definition.load_problem(path)
    deck = problem.input_deck(_production_params(d, problem), None)
    facts = OpenCourantInputReader().read_input_facts(deck, source_units=d.units)
    assert facts.unparsable == frozenset()
    (row,) = [
        m
        for m in measure_case(None, facts, None, case_id="x").measurements
        if m.quantity == "input_requests_required_evidence"
    ]
    assert (row.value, row.n_samples) == (0.0, 19)
    assert facts.end_time == pytest.approx(410 * 2.0**-10 * 1e-3, rel=1e-12)
    (wall,) = facts.rigid_planes
    assert wall.point == pytest.approx((0.0, -1e-6, 0.0))  # 1 um below the rod
    (material,) = facts.materials
    strains, stresses = material.yield_table
    assert strains == (0.0, 10.0) and stresses == pytest.approx((2.0e8, 5.2e9))


@pytest.mark.parametrize("frame_factor", [1.0, 0.5])
@pytest.mark.parametrize("increment_factor", [1.0, 0.5])
@pytest.mark.parametrize("level", ["1", "2", "4"])
def test_every_deck_the_opencourant_preflight_can_ask_for_is_read_in_full(
    level, increment_factor, frame_factor
):
    from structbench.solvers.opencourant import OpenCourantInputReader

    path = _dir("opencourant_copper_rod")
    d, problem = definition.load_definition(path), definition.load_problem(path)
    params = _production_params(d, problem)
    params |= {
        d.levels.refine_key: level,
        d.pilot.increment_key: params[d.pilot.increment_key] * increment_factor,
        d.pilot.frame_key: params[d.pilot.frame_key] * frame_factor,
        d.pilot.frame_count_key: round(params[d.pilot.frame_count_key] / frame_factor),
    }
    deck = problem.input_deck(params, None)
    facts = OpenCourantInputReader().read_input_facts(deck, source_units=d.units)
    audit = facts.evidence_request_audit
    assert facts.unparsable == frozenset()
    assert (audit.status, audit.missing) == ("checked", frozenset())
    assert audit.n_required == 19
    assert facts.end_time == pytest.approx(410 * 2.0**-10 * 1e-3, rel=1e-12)


def test_the_opencourant_step_shrinks_with_the_elements_and_stays_exact():
    """A frame comes late when the solver must cut the step, or when a sum of steps
    is rounded, so each level's step is its own power of two."""
    from structbench.solvers.opencourant.input import read_deck

    path = _dir("opencourant_copper_rod")
    d, problem = definition.load_definition(path), definition.load_problem(path)
    params = _production_params(d, problem)
    clocks = {}
    for level in d.levels.pilot:
        text = problem.input_deck({**params, d.levels.refine_key: level}, None)
        deck = read_deck(text, source_units=d.units)
        clocks[level] = (deck.fixed_dt, deck.field_interval, deck.history_interval)
    assert clocks == {
        "1": (2.0**-20, 2.0**-10, 2.0**-10),
        "2": (2.0**-21, 2.0**-10, 2.0**-10),
        "4": (2.0**-22, 2.0**-10, 2.0**-10),
    }
