"""``LsDynaSolver`` and the audit its reader makes (ADR-0082, Phase 2).

Decks are synthetic, on the real fixed-width layout. No d3plot is read: the
conversion is checked at the call it makes.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pytest
from audit_parity import assert_matches_the_measure

from structbench.core import (
    Case,
    EvidenceRequestAudit,
    InputFacts,
    Metadata,
    Nodes,
    Provenance,
)
from structbench.core.io import lsdyna_run
from structbench.solvers import default_registry
from structbench.solvers.lsdyna import converter as converter_module
from structbench.solvers.lsdyna import lsdyna_solver

# --- the registry -------------------------------------------------------------


@pytest.mark.parametrize("name", ["lsdyna", "LS-DYNA", "ls-dyna", "dyna"])
def test_the_registry_resolves_lsdyna(name: str) -> None:
    solver = default_registry().get(name)
    assert solver is not None and solver.name == "lsdyna"


def test_lsdyna_runs_are_read_and_never_launched() -> None:
    solver = lsdyna_solver()
    assert solver.supports_datagen is False
    assert (solver.display_name, solver.status) == ("LS-DYNA", "admitted")
    assert solver.deck_extension == ".k"
    assert solver.input_reader and solver.evidence_reader and solver.converter
    unused = (solver.runner, solver.exporter, solver.conformance, solver.archiver)
    assert (*unused, solver.template) == (None,) * 5


# --- the input: what it asks for ----------------------------------------------


def _row(*values: object) -> str:
    return "".join(f"{v!s:>10}" for v in values)


_SPH_PART = "\n".join(
    ["*PART", "the bar", _row(1, 7, 2, 0, 0), "*SECTION_SPH", _row(7, 1.2, 0.8, 1.2)]
)
_SOLID_PART = "\n".join(
    ["*PART", "the block", _row(1, 7, 2, 0, 0), "*SECTION_SOLID", _row(7, 1)]
)
_WALL = "\n".join(
    [
        "*RIGIDWALL_PLANAR",
        _row(0, 0, 0, 0.0),
        _row(-1.5, 0.0, 0.0, 3.5, 0.0, 0.0, 0.0),
    ]
)
_CONTACT = "*CONTACT_AUTOMATIC_NODES_TO_SURFACE\n" + _row(1, 2)
_MOTION = "*BOUNDARY_PRESCRIBED_MOTION_SET\n" + _row(1, 1, 0, 3)
_DAMPING = "*DAMPING_GLOBAL\n" + _row(0, 0.1)
_ALL_TERMS = "*CONTROL_ENERGY\n" + _row(2, 2, 2, 2)
_NO_TERMS = "*CONTROL_ENERGY\n" + _row(1, 1, 1, 1)
_INCLUDE = "*INCLUDE\nmesh.k"


def _database(*names: str) -> str:
    return "\n".join(f"*DATABASE_{name}\n{_row(0.001)}" for name in names)


_BOTH = _database("GLSTAT", "MATSUM")


def _facts(*blocks: str, part: str = _SPH_PART) -> InputFacts:
    deck = "\n".join(
        [
            "*KEYWORD",
            "*CONTROL_TERMINATION",
            _row(0.25, 0, 0.0, 0.0, 0.0),
            part,
            *(block for block in blocks if block),
            "*END",
        ]
    )
    reader = lsdyna_solver().input_reader
    assert reader is not None
    return reader.read_input_facts(deck, source_units="g-mm-ms")


@pytest.mark.parametrize(
    ("blocks", "part", "missing", "n_required"),
    [
        ((_BOTH, _ALL_TERMS), _SPH_PART, set(), 2),
        ((_ALL_TERMS,), _SPH_PART, {"database_glstat", "database_matsum"}, 2),
        ((_database("GLSTAT"), _ALL_TERMS), _SPH_PART, {"database_matsum"}, 2),
        ((_BOTH,), _SPH_PART, {"control_energy:stated"}, 3),
        # A term nothing in the run can produce is not asked for.
        ((_BOTH, _NO_TERMS), _SPH_PART, set(), 2),
        (
            (_BOTH, _NO_TERMS, _CONTACT),
            _SPH_PART,
            {"database_rcforc", "database_sleout", "control_energy:contact"},
            5,
        ),
        (
            (_BOTH, _NO_TERMS, _WALL),
            _SPH_PART,
            {"database_rwforc", "control_energy:rigid_surface"},
            4,
        ),
        ((_BOTH, _NO_TERMS, _MOTION), _SPH_PART, {"database_bndout"}, 3),
        ((_BOTH, _NO_TERMS, _DAMPING), _SPH_PART, {"control_energy:damping"}, 3),
        # Whether a solid is under-integrated is not established, so its modes'
        # energy is not asked for.
        ((_BOTH, _NO_TERMS), _SOLID_PART, set(), 2),
        (
            (
                _database("GLSTAT", "MATSUM", "RCFORC", "SLEOUT", "RWFORC", "BNDOUT"),
                *(_ALL_TERMS, _CONTACT, _WALL, _MOTION, _DAMPING),
            ),
            _SPH_PART,
            set(),
            9,
        ),
    ],
)
def test_an_input_is_checked_for_what_its_features_need(
    blocks: tuple[str, ...], part: str, missing: set[str], n_required: int
) -> None:
    assert _facts(*blocks, part=part).evidence_request_audit == (
        EvidenceRequestAudit.checked(missing=missing, n_required=n_required)
    )


def test_an_under_integrated_part_must_compute_its_modes_energy() -> None:
    """No deck reaches this rule yet: the reader leaves ``under_integrated`` unset.

    The measure has it, so the audit does, and the two are compared on facts
    that state it.
    """
    solid = _facts(_BOTH, _NO_TERMS, part=_SOLID_PART)
    assert [p.under_integrated for p in solid.parts] == [None]
    audit = lsdyna_run._request_audit(
        frozenset({"under_integrated"}),
        solid.databases_requested,
        solid.energy_terms_computed,
    )
    assert audit == EvidenceRequestAudit.checked(
        missing={"control_energy:zero_energy_mode"}, n_required=3
    )
    parts = tuple(dataclasses.replace(p, under_integrated=True) for p in solid.parts)
    assert_matches_the_measure(
        dataclasses.replace(solid, parts=parts, evidence_request_audit=audit)
    )


def test_a_hidden_input_is_unassessed() -> None:
    audit = _facts(_BOTH, _ALL_TERMS, _INCLUDE).evidence_request_audit
    assert audit == EvidenceRequestAudit.unassessed_input()


def test_an_implicit_run_is_audited_like_any_other() -> None:
    """Unlike Abaqus: the LS-DYNA requirement never named an analysis type."""
    implicit = "*CONTROL_IMPLICIT_GENERAL\n" + _row(1, 0.01)
    facts = _facts(_BOTH, _ALL_TERMS, implicit)
    assert facts.time_integration == "implicit"
    assert facts.evidence_request_audit == EvidenceRequestAudit.checked(n_required=2)


def test_the_audit_is_the_measures_on_every_combination() -> None:
    """Every request the audit reads, in every combination of its states."""
    everything = _database("GLSTAT", "MATSUM", "RCFORC", "SLEOUT", "RWFORC", "BNDOUT")
    statuses = set()
    for (
        part,
        databases,
        energy,
        contact,
        wall,
        motion,
        damping,
        hidden,
    ) in itertools.product(
        (_SPH_PART, _SOLID_PART),
        ("", _database("GLSTAT"), _BOTH, everything),
        ("", _ALL_TERMS, _NO_TERMS, "*CONTROL_ENERGY\n" + _row(1, 2, 2, 1)),
        ("", _CONTACT),
        ("", _WALL),
        ("", _MOTION),
        ("", _DAMPING),
        ("", _INCLUDE),
    ):
        facts = _facts(
            databases, energy, contact, wall, motion, damping, hidden, part=part
        )
        assert_matches_the_measure(facts)
        assert facts.evidence_request_audit is not None
        statuses.add(facts.evidence_request_audit.status)
    assert statuses == {"checked", "unassessed_input"}


def test_the_reader_does_not_look_for_an_initial_state() -> None:
    """``None`` is the reader's gap; ``()`` would claim the input states none."""
    velocity = "*INITIAL_VELOCITY\n" + _row(0) + "\n" + _row(-200.0, 0.0, 0.0)
    assert _facts(_BOTH, velocity).initial_state is None


# --- the run's own files ------------------------------------------------------

_MES = (
    "     |  Precision  : Double precision (I8R8)           |\n"
    "                         ls-dyna mpp.123456 d           date 01/01/2020\n"
    " N o r m a l    t e r m i n a t i o n                   01/01/20 10:00:01\n"
    " Problem time       =    4.0020E-03\n"
    " Problem cycle      =        52\n"
)


def _glstat() -> str:
    text = "                         ls-dyna mpp.123456 d           date 01/01/2020\n"
    for cycle, time, kinetic, internal in ((1, 0.0, 2e3, 0.0), (52, 4e-3, 1e2, 1.9e3)):
        text += f"\n dt of cycle{cycle:>8} is controlled by sph             1000\n\n"
        for label, value in (
            ("time", time),
            ("time step", 8.0e-5),
            ("kinetic energy", kinetic),
            ("internal energy", internal),
            ("stonewall energy", 0.0),
            ("spring and damper energy", 0.0),
            ("system damping energy", 0.0),
            ("sliding interface energy", 0.0),
            ("external work", 0.0),
            ("eroded kinetic energy", 0.0),
            ("eroded internal energy", 0.0),
            ("eroded hourglass energy", 0.0),
            ("total energy", kinetic + internal),
        ):
            text += f" {label:.<31}{value:>13.5E}\n"
    return text


def test_the_statistics_are_read_only_when_asked_for(tmp_path: Path) -> None:
    (tmp_path / "mes0000").write_text(_MES, encoding="utf-8")
    (tmp_path / "glstat").write_text(_glstat(), encoding="utf-8")
    reader = lsdyna_solver().evidence_reader
    assert reader is not None
    full = reader.read_run_evidence(tmp_path, source_units="g-mm-ms")
    assert full.termination is not None and full.termination[0].status == "normal"
    assert full.ledger is not None
    without = reader.read_run_evidence(
        tmp_path, source_units="g-mm-ms", include_ledger=False
    )
    assert without.ledger is None
    assert without.termination == full.termination


def test_a_folder_with_no_files_is_read_as_no_evidence(tmp_path: Path) -> None:
    reader = lsdyna_solver().evidence_reader
    assert reader is not None
    evidence = reader.read_run_evidence(tmp_path, source_units="g-mm-ms")
    assert (evidence.identity, evidence.termination, evidence.ledger) == (None,) * 3


# --- the canonical case -------------------------------------------------------


def _converter():
    converter = lsdyna_solver().converter
    assert converter is not None
    return converter


def test_a_case_needs_a_d3plot_and_one_deck(tmp_path: Path) -> None:
    folder = tmp_path / "C1"
    folder.mkdir()
    (folder / "d3plot").touch()
    assert not _converter().is_convertible(folder)
    (folder / "Taylor.k").touch()  # decks are not named after their case
    assert _converter().is_convertible(folder)
    (folder / "mesh.k").touch()
    assert not _converter().is_convertible(folder)  # neither is guessed
    (folder / "C1.k").touch()
    assert _converter().is_convertible(folder)
    (folder / "d3plot").unlink()
    assert not _converter().is_convertible(folder)


def test_the_conversion_is_the_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def adapter(d3plot: Path, deck: Path, **options: object) -> Case:
        calls.append((d3plot, deck, options))
        return Case(
            metadata=Metadata(
                case_id="C1",
                dimension=2,
                source_units="g-mm-ms",
                provenance=Provenance("LS-DYNA", "unknown", "2020-01-01"),
            ),
            nodes=Nodes(coords=np.zeros((1, 2)), node_id=np.array([1])),
            elements={},
            materials=[],
        )

    monkeypatch.setattr(converter_module, "lsdyna_to_case", adapter)
    (tmp_path / "Taylor.k").touch()
    options = {
        "source_units": "g-mm-ms",
        "dimension": 2,
        "case_id": "C1",
        "dataset_id": "taylor",
    }
    case = _converter().convert_to_case(tmp_path, **options)
    assert calls == [(tmp_path / "d3plot", tmp_path / "Taylor.k", options)]
    assert case.metadata.provenance is not None
    assert case.metadata.provenance.generation_date == "2020-01-01"  # the d3plot's
    dated = _converter().convert_to_case(
        tmp_path, generation_date="2019-05-01", **options
    )
    assert dated.metadata.provenance is not None
    assert dated.metadata.provenance.generation_date == "2019-05-01"


def test_a_conversion_with_no_deck_says_so(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="C1.k"):
        _converter().convert_to_case(
            tmp_path, source_units="g-mm-ms", dimension=2, case_id="C1"
        )
