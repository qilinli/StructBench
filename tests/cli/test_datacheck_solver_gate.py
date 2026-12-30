"""The measure path must not hand a foreign deck to the LS-DYNA parser.

`measure_dataset` once called `read_input_facts` — the LS-DYNA *keyword*
parser — on whatever `metadata.source_deck` held. Given an Abaqus `.inp` it
did not merely fail: it reported `time_integration='explicit'` for a `*Static`
job and `databases_requested=frozenset()`, so the conformance row failed with
`bears_on="input"` and accused a correct deck of omitting outputs. The solver
registry now names the reader (ADR-0082).

The naive repair — pass `facts=None` — relocates the misreport rather than
closing it: `gate()` then returns `SOURCE_MISSING`, which is NOT in
`PLATFORM_REASONS`, so a contributor who supplied a complete parseable deck
is told their input is missing. The gate has to report a *platform* reason.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from structbench.benchmarks import get_benchmark
from structbench.cli.datacheck import input_facts_for, measure_dataset
from structbench.core import (
    AbsenceReason,
    Case,
    ElementBlock,
    Material,
    Metadata,
    Nodes,
    Provenance,
    Response,
    Solver,
    SolverRegistry,
    write_case,
)
from structbench.core.evidence import PLATFORM_REASONS
from structbench.solvers import default_registry

_REGISTRY = default_registry()

_LSDYNA_DECK = "\n".join(
    [
        "*KEYWORD",
        "*CONTROL_TERMINATION",
        "$#  endtim",
        "      0.25",
        "*END",
    ]
)
_ABAQUS_DECK = "\n".join(["*Heading", "** Job name: Cantilever", "*Static", "1., 1."])


def _opencourant_deck() -> str:
    from structbench.solvers.opencourant.deck import RodImpact

    return RodImpact(
        radius=5.0,
        length=40.0,
        n_r=2,
        n_z=8,
        youngs=124000.0,
        poisson=0.34,
        density=0.00896,
        yield_stress=200.0,
        hardening=500.0,
        v0=150.0,
        end_time=2.0**-8,
        output_interval=2.0**-10,
        time_step=2.0**-20,
    ).input_deck()


def _case(deck: str | None, solver: str | None) -> Case:
    provenance = None if solver is None else Provenance(solver, "unknown", "2026-09-24")
    return Case(
        metadata=Metadata(
            case_id="c",
            dimension=3,
            source_units="g-mm-ms",
            source_deck=deck,
            provenance=provenance,
        ),
        nodes=Nodes(coords=np.zeros((2, 3)), node_id=np.array([1, 2], dtype=np.int64)),
        elements={
            "solid": ElementBlock(
                connectivity=np.array([[0, 1]], dtype=np.int64),
                element_id=np.array([1], dtype=np.int64),
                part_id=np.array([1], dtype=np.int64),
            )
        },
        materials=[],
        response=Response(time=np.array([0.0, 1.0]), node={}),
    )


def test_an_lsdyna_deck_is_still_read() -> None:
    facts, reason = input_facts_for(_case(_LSDYNA_DECK, "LS-DYNA"), registry=_REGISTRY)
    assert reason is None
    assert facts is not None and facts.end_time is not None


def test_the_solver_name_is_matched_without_punctuation_or_case() -> None:
    for spelling in ("ls-dyna", "LSDYNA", "  LS-Dyna  "):
        facts, reason = input_facts_for(
            _case(_LSDYNA_DECK, spelling), registry=_REGISTRY
        )
        assert reason is None, spelling
        assert facts is not None, spelling


def test_an_abaqus_deck_now_goes_to_the_abaqus_reader() -> None:
    """Registered since ADR-0068 step 7; it is never handed to LS-DYNA's."""
    facts, reason = input_facts_for(_case(_ABAQUS_DECK, "Abaqus"), registry=_REGISTRY)
    assert reason is None
    assert facts is not None and facts.solver == "abaqus"
    assert facts.time_integration == "implicit"  # *Static, not LS-DYNA's default


def test_an_unregistered_solver_is_the_platforms_gap() -> None:
    """DeformingPlate already declares COMSOL, for which there is no reader."""
    facts, reason = input_facts_for(_case(_ABAQUS_DECK, "COMSOL"), registry=_REGISTRY)
    assert facts is None  # not handed to whichever parser happens to be first
    assert reason is AbsenceReason.UNSUPPORTED
    assert reason in PLATFORM_REASONS  # so it never counts against the dataset


def test_an_unnamed_solver_fails_closed_rather_than_guessing() -> None:
    """Provenance is optional. An input we cannot attribute is not parsed."""
    facts, reason = input_facts_for(_case(_LSDYNA_DECK, None), registry=_REGISTRY)
    assert facts is None
    assert reason is AbsenceReason.UNSUPPORTED


def test_a_case_that_stores_no_input_is_the_datasets_gap_not_the_platforms() -> None:
    """No deck is a different claim from a deck we cannot read."""
    facts, reason = input_facts_for(_case(None, "LS-DYNA"), registry=_REGISTRY)
    assert facts is None
    assert reason is None  # falls through to SOURCE_MISSING / E1, as before


def test_deforming_plate_shape_is_unchanged() -> None:
    """It declares COMSOL and stores no deck; nothing should newly fire."""
    facts, reason = input_facts_for(_case(None, "COMSOL"), registry=_REGISTRY)
    assert facts is None and reason is None


# --- the ownership plumbing itself, which mutation testing showed unpinned ----


def test_an_unreadable_input_puts_a_platform_reason_on_an_e1_gated_row() -> None:
    """Reverting gate()'s input_reason branches left the suite fully green.

    That is the half of the repair that stops the false blame, so it needs its
    own assertion rather than resting on the rows it happens to affect.
    """
    from structbench.core import DeclaredFacts
    from structbench.verification.measures import measure_case
    from structbench.verification.quantities import CATALOGUE

    case = _case(_ABAQUS_DECK, "COMSOL")
    facts, reason = input_facts_for(case, registry=_REGISTRY)
    assert facts is None and reason is AbsenceReason.UNSUPPORTED
    # The benchmark declares its unit system, so E1 is the only evidence item
    # missing *because of the reader*. Leaving E10a out too would test the
    # fixture rather than the gate.
    declared = DeclaredFacts(unit_system="g-mm-ms")
    result = measure_case(case, facts, declared, case_id="c", input_reason=reason)
    e1_rows = {q.name for q in CATALOGUE if "E1" in {str(e) for e in q.requires}}
    blamed = [
        m.quantity
        for m in result.measurements
        if m.quantity in e1_rows
        and m.absence is not None
        and m.absence.reason not in PLATFORM_REASONS
    ]
    assert blamed == []


_DECKS = {
    "abaqus": _ABAQUS_DECK,
    "lsdyna": _LSDYNA_DECK,
    "opencourant": _opencourant_deck(),
}


@pytest.mark.parametrize("name", [name for name, _ in _REGISTRY.input_readers()])
def test_each_reader_stamps_the_solver_name_it_is_dispatched_on(name: str) -> None:
    """A new solver with a reader needs a deck in ``_DECKS``."""
    facts, reason = input_facts_for(_case(_DECKS[name], name), registry=_REGISTRY)
    assert reason is None
    assert facts is not None and facts.solver == name


# --- the registry is the caller's ---------------------------------------------


@pytest.mark.parametrize(
    "registry",
    [
        SolverRegistry(),
        SolverRegistry([Solver(name="abaqus", display_name="Abaqus")]),  # no reader
    ],
)
def test_only_the_injected_registry_is_asked(registry: SolverRegistry) -> None:
    facts, reason = input_facts_for(_case(_ABAQUS_DECK, "Abaqus"), registry=registry)
    assert facts is None
    assert reason is AbsenceReason.UNSUPPORTED


def test_an_empty_registry_is_not_replaced_by_the_built_in_one(tmp_path: Path) -> None:
    """It is falsy, so ``registry or default_registry()`` would replace it."""
    case = _case(_LSDYNA_DECK, "LS-DYNA")
    case.materials.append(Material(1, "MAT_ELASTIC", {}))
    case.response.node["displacement"] = np.zeros((2, 2, 3), dtype=np.float32)
    write_case(case, tmp_path / "c.h5")
    spec = get_benchmark("taylor_impact_2d")

    def reason(registry: SolverRegistry | None) -> AbsenceReason | None:
        (case,) = measure_dataset(spec, tmp_path, ["c"], registry=registry).cases
        (row,) = (
            m
            for m in case.measurements
            if m.quantity == "input_requests_required_evidence"
        )
        return row.absence.reason if row.absence else None

    assert reason(None) is None  # the built-in LS-DYNA reader read it
    assert reason(SolverRegistry()) is AbsenceReason.UNSUPPORTED
