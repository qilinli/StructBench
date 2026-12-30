"""Which solver ran a sweep, read from records of every age (ADR-0082)."""

import json

import pytest

from structbench.core import Solver, SolverRegistry
from structbench.datagen.provenance import (
    PROVENANCE_FORMAT_V4,
    SWEEP_FORMAT,
    read_provenance_deck_sha256,
    read_provenance_dimension,
    resolve_sweep_solver,
)

_REGISTRY = SolverRegistry(
    [
        Solver(name="abaqus", display_name="Abaqus", aliases=("abq",)),
        Solver(name="opencourant", display_name="OpenCourant"),
    ]
)
_V4_ABAQUS = {"format": PROVENANCE_FORMAT_V4, "solver": "abaqus"}
_V4_OPENCOURANT = {"format": PROVENANCE_FORMAT_V4, "solver": "opencourant"}
_V3 = {"format": "abaqus-provenance/3"}


def _sweep(tmp_path, *records, sweep=None, decks=True):
    """A sweep with one case per provenance record, and its ``sweep.json``."""
    root = tmp_path / "toy"
    root.mkdir()
    if sweep is not None:
        (root / "sweep.json").write_text(json.dumps(sweep), encoding="utf-8")
    for n, record in enumerate(records):
        folder = root / f"T-{n:04d}"
        folder.mkdir()
        (folder / "provenance.json").write_text(json.dumps(record), encoding="utf-8")
        if decks:
            (folder / f"T-{n:04d}.inp").write_text("*HEADING\n", encoding="utf-8")
    return root


def _named(solver, **more):
    return {"format": SWEEP_FORMAT, "solver": solver, **more}


@pytest.mark.parametrize(
    "records, sweep, expected",
    [
        ([_V4_OPENCOURANT, _V4_OPENCOURANT], None, "opencourant"),
        ([], _named("opencourant"), "opencourant"),
        ([_V4_OPENCOURANT], _named("opencourant"), "opencourant"),
        ([{"format": "abaqus-provenance/1"}], None, "abaqus"),
        ([{"format": "abaqus-provenance/2"}], None, "abaqus"),
        ([_V3], None, "abaqus"),
        ([{"split": "train"}], None, "abaqus"),  # before the format was recorded
        # a sweep grown over several versions of the package
        ([{}, {"format": "abaqus-provenance/1"}, _V3, _V4_ABAQUS], None, "abaqus"),
        ([_V3], _named("abaqus"), "abaqus"),
    ],
)
def test_the_records_name_the_solver(tmp_path, records, sweep, expected):
    root = _sweep(tmp_path, *records, sweep=sweep)
    assert resolve_sweep_solver(root, registry=_REGISTRY).name == expected
    agreed = resolve_sweep_solver(root, registry=_REGISTRY, solver_override=expected)
    assert agreed is _REGISTRY.require(expected)


def test_a_versioned_abaqus_record_needs_no_deck_beside_it(tmp_path):
    root = _sweep(tmp_path, _V3, decks=False)
    assert resolve_sweep_solver(root, registry=_REGISTRY).name == "abaqus"


@pytest.mark.parametrize(
    "records, sweep, says",
    [
        ([_V4_ABAQUS, _V4_OPENCOURANT], None, "more than one solver.*T-0000.*T-0001"),
        ([_V3, _V4_OPENCOURANT], None, "more than one solver"),
        ([_V3], _named("opencourant"), "more than one solver.*sweep.json"),
        ([_V4_ABAQUS | {"solver": "radioss"}], None, "unknown solver 'radioss'"),
        ([_V4_ABAQUS | {"solver": "Abaqus"}], None, "unknown solver 'Abaqus'"),
        ([_V4_ABAQUS | {"solver": "abq"}], None, "unknown solver 'abq'"),
        ([_V4_ABAQUS | {"solver": 7}], None, "names no solver"),
        ([{"format": PROVENANCE_FORMAT_V4}], None, "names no solver"),
        ([{"format": "abaqus-provenance/4"}], None, "names no solver"),
        ([{"format": "structbench-provenance/5", "solver": "abaqus"}], None, "/5"),
        ([{"solver": "opencourant"}], None, "names no solver"),  # but no format
        ([_V3 | {"solver": "opencourant"}], None, "names no solver"),
        ([{"format": ["abaqus-provenance/3"]}], None, "names no solver"),
        ([_V3], {"solver": "abaqus"}, "sweep.json: names no solver"),
        ([_V3], {"format": SWEEP_FORMAT}, "sweep.json: names no solver"),
        ([_V3], {"format": "structbench-sweep/2", "solver": "abaqus"}, "sweep/2"),
        ([_V3, ["not", "an", "object"]], None, "T-0001.*not a JSON object"),
        ([], None, "no record names a solver"),
    ],
)
def test_a_sweep_that_cannot_be_attributed_is_refused(tmp_path, records, sweep, says):
    root = _sweep(tmp_path, *records, sweep=sweep)
    with pytest.raises(ValueError, match=says):
        resolve_sweep_solver(root, registry=_REGISTRY)


def test_a_record_without_a_format_is_abaquss_only_beside_an_abaqus_deck(tmp_path):
    root = _sweep(tmp_path, {"split": "train"}, decks=False)
    with pytest.raises(ValueError, match="T-0000.*names no solver"):
        resolve_sweep_solver(root, registry=_REGISTRY)


@pytest.mark.parametrize("name", ["sweep.json", "T-0000/provenance.json"])
def test_a_record_that_is_not_json_is_named(tmp_path, name):
    root = _sweep(tmp_path, _V3)
    (root / name).write_text('{"format": ', encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        resolve_sweep_solver(root, registry=_REGISTRY)


def test_an_override_decides_only_where_there_are_no_records(tmp_path):
    root = _sweep(tmp_path)
    asked = resolve_sweep_solver(
        root, registry=_REGISTRY, solver_override="opencourant"
    )
    assert asked.name == "opencourant"
    with pytest.raises(ValueError, match="unknown solver 'radioss'"):
        resolve_sweep_solver(root, registry=_REGISTRY, solver_override="radioss")
    (root / "sweep.json").write_text(json.dumps(_named("abaqus")), encoding="utf-8")
    with pytest.raises(ValueError, match="more than one solver.*asked for"):
        resolve_sweep_solver(root, registry=_REGISTRY, solver_override="opencourant")


def test_the_deck_hash_is_read_under_either_name():
    assert read_provenance_deck_sha256({"deck_sha256": "a"}) == "a"
    assert read_provenance_deck_sha256({"inp_sha256": "b"}) == "b"
    assert read_provenance_deck_sha256({"deck_sha256": "a", "inp_sha256": "b"}) == "a"
    assert read_provenance_deck_sha256({}) is None


@pytest.mark.parametrize(
    "record, dimension",
    [({}, 2), (_V3, 2), (_V4_ABAQUS | {"dimension": 3}, 3), ({"dimension": 2}, 2)],
)
def test_a_record_older_than_format_4_describes_a_2d_model(record, dimension):
    assert read_provenance_dimension(record) == dimension


@pytest.mark.parametrize(
    "record",
    [_V4_ABAQUS, *[{"dimension": d} for d in (1, 4, "3", 2.0, True)]],
)
def test_a_dimension_that_is_not_2_or_3_is_refused(record):
    with pytest.raises(ValueError, match="dimension"):
        read_provenance_dimension(record)
