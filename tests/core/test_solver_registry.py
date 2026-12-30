"""The solver facade and its registry (ADR-0082)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, cast

import pytest

from structbench.core import (
    ConformanceProbeResult,
    InputFacts,
    LaunchSpec,
    Solver,
    SolverRegistry,
    normalise_solver_id,
)
from structbench.solvers import default_registry


class _Reader:
    def read_input_facts(self, deck_text: str, *, source_units: str) -> InputFacts:
        raise AssertionError("not called")


class _Runner:
    """Only what the facade itself calls."""

    def deck_filename(self, case_id: str) -> str:
        return f"{case_id}-job.inp"


ABAQUS = Solver("abaqus", "Abaqus", status="admitted", input_reader=_Reader())
LSDYNA = Solver("lsdyna", "LS-DYNA", status="admitted", deck_extension=".k")
OPENCOURANT = Solver(
    "opencourant", "OpenCourant", aliases=("openradioss", "OpenRadioss Solver")
)


@pytest.fixture
def registry() -> SolverRegistry:
    return SolverRegistry([LSDYNA, OPENCOURANT, ABAQUS])


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("LS-DYNA", "lsdyna"),
        ("  LS-Dyna  ", "lsdyna"),
        ("ls_dyna", "lsdyna"),
        ("Abaqus", "abaqus"),
        ("", ""),
        (None, ""),
    ],
)
def test_solver_names_fold_to_one_id(name: str | None, expected: str) -> None:
    assert normalise_solver_id(name) == expected


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "LS-DYNA"},
        {"name": "2solve"},
        {"name": ""},
        {"status": "trusted"},
        {"deck_extension": "inp"},
        {"deck_extension": "."},
    ],
)
def test_a_solver_with_an_invalid_descriptor_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Solver(**{"name": "abaqus", "display_name": "Abaqus", **bad})


def test_a_solver_is_experimental_and_has_no_capability_until_told_otherwise() -> None:
    solver = Solver("newsolver", "New Solver")
    assert solver.status == "experimental"
    assert solver.input_reader is None
    assert not solver.supports_datagen
    with pytest.raises(dataclasses.FrozenInstanceError):
        solver.status = "admitted"  # type: ignore[misc]


def test_the_runner_names_the_deck_when_there_is_one() -> None:
    assert LSDYNA.deck_filename("c1") == "c1.k"
    with_runner = dataclasses.replace(LSDYNA, runner=cast(Any, _Runner()))
    assert with_runner.deck_filename("c1") == "c1-job.inp"


def test_datagen_needs_a_runner_evidence_a_converter_and_an_archiver() -> None:
    slots = ("runner", "evidence_reader", "converter", "archiver")
    full = dataclasses.replace(
        OPENCOURANT, **{slot: cast(Any, object()) for slot in slots}
    )
    assert full.supports_datagen
    for slot in slots:
        assert not dataclasses.replace(full, **{slot: None}).supports_datagen
    assert SolverRegistry([ABAQUS, full]).datagen_names() == ("opencourant",)


def test_get_accepts_names_and_aliases_and_get_exact_only_the_id(
    registry: SolverRegistry,
) -> None:
    for name in ("lsdyna", "LS-DYNA", "ls dyna"):
        assert registry.get(name) is LSDYNA
    for name in ("openradioss", "OpenRadioss", "OpenRadioss Solver", "OpenCourant"):
        assert registry.get(name) is OPENCOURANT
        assert name in registry
    assert registry.get_exact("opencourant") is OPENCOURANT
    assert registry.get_exact("openradioss") is None
    assert registry.get_exact("OpenCourant") is None


@pytest.mark.parametrize("name", ["COMSOL", "abaqus2", "", "--", None])
def test_an_unknown_solver_resolves_to_nothing(
    registry: SolverRegistry, name: str | None
) -> None:
    assert registry.get(name) is None
    assert registry.resolve_input_reader(name) is None
    assert name not in registry


def test_require_names_what_is_registered(registry: SolverRegistry) -> None:
    assert registry.require("abaqus") is ABAQUS
    with pytest.raises(KeyError, match="abaqus, lsdyna, opencourant"):
        registry.require("openradioss")


def test_an_input_reader_resolves_only_for_a_solver_that_has_one(
    registry: SolverRegistry,
) -> None:
    assert registry.resolve_input_reader("Abaqus") is ABAQUS.input_reader
    assert registry.resolve_input_reader("LS-DYNA") is None
    assert registry.input_readers() == (("abaqus", ABAQUS.input_reader),)


def test_solvers_are_listed_by_name_and_by_admission(registry: SolverRegistry) -> None:
    assert registry.list_solvers() == (ABAQUS, LSDYNA, OPENCOURANT)
    assert tuple(registry) == registry.list_solvers()
    assert len(registry) == 3
    assert registry.names() == ("abaqus", "lsdyna", "opencourant")
    assert registry.admitted_names() == ("abaqus", "lsdyna")
    assert registry.experimental_names() == ("opencourant",)


@pytest.mark.parametrize(
    "clash",
    [
        Solver("abaqus", "Abaqus again"),
        Solver("openradioss", "OpenRadioss"),
        Solver("other", "Other", aliases=("Abaqus",)),
        Solver("other", "Other", aliases=("openradioss",)),
        Solver("other", "LS-DYNA"),
    ],
    ids=["same id", "id is an alias", "alias is an id", "same alias", "display name"],
)
def test_two_solvers_cannot_answer_to_one_name(
    registry: SolverRegistry, clash: Solver
) -> None:
    with pytest.raises(ValueError):
        registry.with_solver(clash)


def test_with_solver_leaves_the_original_registry_alone() -> None:
    empty = SolverRegistry()
    one = empty.with_solver(ABAQUS)
    assert (len(empty), len(one)) == (0, 1)

    admitted = dataclasses.replace(OPENCOURANT, status="admitted")
    before = one.with_solver(OPENCOURANT)
    after = before.with_solver(admitted, replace=True)
    assert before.get("openradioss") is OPENCOURANT
    assert after.get("openradioss") is admitted
    assert after.names() == before.names()


def test_a_launch_spec_is_hashable_and_a_probes_detail_is_read_only() -> None:
    spec = LaunchSpec(
        ("starter", "-i", "c1"), Path("c1"), env=(("OMP_NUM_THREADS", "1"),)
    )
    assert spec in {spec}

    source = {"increments": 10}
    probe = ConformanceProbeResult("assessed", detail=source)
    source["increments"] = 11
    assert probe.detail["increments"] == 10
    with pytest.raises(TypeError):
        probe.detail["increments"] = 12  # type: ignore[index]


def test_the_default_registry_is_one_registry() -> None:
    assert isinstance(default_registry(), SolverRegistry)
    assert default_registry() is default_registry()
