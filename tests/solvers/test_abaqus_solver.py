"""``AbaqusSolver`` and the audit its reader makes (ADR-0082, Phase 2).

No Abaqus is needed: exports are written in the layout ``odb_export.py``
writes, and a Python stub stands in where a command is run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from structbench.core import (
    EvidenceRequestAudit,
    InitialStateFacts,
    InputFacts,
    LaunchSpec,
    PartTraits,
    Solver,
)
from structbench.solvers import default_registry
from structbench.solvers.abaqus import _run, abaqus_solver

_FIXTURES = Path(__file__).parents[1] / "core" / "fixtures"

# --- the registry -------------------------------------------------------------


@pytest.mark.parametrize("name", ["abaqus", "Abaqus", " ABAQUS "])
def test_the_registry_resolves_abaqus(name: str) -> None:
    solver = default_registry().get(name)
    assert solver is not None and solver.name == "abaqus"


@pytest.mark.parametrize("name", ["COMSOL", "MeshGraphNets", "radioss"])
def test_a_solver_that_is_not_wrapped_resolves_to_none(name: str) -> None:
    assert default_registry().get(name) is None


def test_abaqus_is_admitted_to_data_generation() -> None:
    solver = abaqus_solver()
    assert solver.supports_datagen is True
    assert (solver.display_name, solver.status) == ("Abaqus", "admitted")
    assert solver.deck_extension == ".inp"
    assert solver.template is not None
    assert solver.template.example_name == "abaqus_conformance"


def test_building_the_registry_loads_no_heavy_package() -> None:
    """The verifier builds it on a core install, which has no scipy or torch."""
    code = (
        "import sys; from structbench.solvers import default_registry; "
        "default_registry(); "
        "print([m for m in sys.modules if m.split('.')[0] in ('torch', 'scipy') "
        "or m.startswith('structbench.datagen')])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


# --- the input: what it asks for, and its initial state -----------------------

_HEAD = """*HEADING
toy
*NODE
1, 0.0, 0.0
2, 1.0, 0.0
3, 0.0, 1.0
4, 1.0, 1.0
*ELEMENT, TYPE={element}, ELSET=E
1, 1, 2, 4, 3
*NSET, NSET=ALLN
1, 2, 3, 4
*MATERIAL, NAME=M
*DENSITY
7e-09
*ELASTIC
200000.0, 0.3
*SOLID SECTION, ELSET=E, MATERIAL=M
*INITIAL CONDITIONS, TYPE=VELOCITY
ALLN, 2, -30000.0
*INITIAL CONDITIONS, TYPE=HARDENING
1, 0.15
*STEP, NAME=S, NLGEOM=YES
"""
_EXPLICIT = "*DYNAMIC, EXPLICIT\n, 0.001\n"
_STATIC = "*STATIC\n1., 1.\n"
_MARKED = "*OUTPUT, FIELD, TIME INTERVAL=1e-06, TIME MARKS=YES\n*NODE OUTPUT\nU\n"
_UNMARKED = _MARKED.replace(", TIME MARKS=YES", "")
_CLOCK = "*OUTPUT, HISTORY, TIME INTERVAL=1e-06\n"
_FINER_CLOCK = "*OUTPUT, HISTORY, TIME INTERVAL=5e-07\n"  # divides the field one
_OTHER_CLOCK = "*OUTPUT, HISTORY, TIME INTERVAL=2e-06\n"
_LEDGER = "ALLAE, ALLCD, ALLFD, ALLIE, ALLKE, ALLPD, ALLPW, ALLSE, ALLVD, ALLWK, ETOTAL"
_ENERGY = f"*ENERGY OUTPUT\n{_LEDGER}\n"
_PRESELECT = "*OUTPUT, HISTORY, TIME INTERVAL=1e-06, VARIABLE=PRESELECT\n"
_CONTACT = "*CONTACT PAIR, INTERACTION=I\nA, B\n"
_INCLUDE = "*INCLUDE, INPUT=more.inp\n"


def _facts(*step: str, element: str = "CAX4R") -> InputFacts:
    deck = _HEAD.format(element=element) + "".join(step) + "*END STEP\n"
    reader = abaqus_solver().input_reader
    assert reader is not None
    return reader.read_input_facts(deck, source_units="t-mm-s")


def _without(*terms: str) -> str:
    kept = [term for term in _LEDGER.split(", ") if term not in terms]
    return f"*ENERGY OUTPUT\n{', '.join(kept)}\n"


def _checked(*missing: str, n: int, unconfirmed: int = 0) -> EvidenceRequestAudit:
    return EvidenceRequestAudit.checked(
        missing=missing, n_required=n, n_unconfirmed=unconfirmed
    )


_UNSUPPORTED = EvidenceRequestAudit.unsupported()
_UNASSESSED = EvidenceRequestAudit.unassessed_input()


@pytest.mark.parametrize(
    ("step", "missing"),
    [
        ((_EXPLICIT, _MARKED, _CLOCK, _ENERGY), set()),
        ((_EXPLICIT, _CONTACT, _MARKED, _CLOCK, _ENERGY), set()),
        ((_EXPLICIT, _MARKED, _CLOCK, _without("ALLPW")), set()),
        (
            (_EXPLICIT, _CONTACT, _MARKED, _CLOCK, _without("ALLPW")),
            {"energy_output:allpw"},
        ),
        ((_EXPLICIT, _MARKED, _CLOCK, _without("ALLAE")), {"energy_output:allae"}),
        ((_EXPLICIT, _MARKED, _CLOCK, _without("ALLVD")), {"energy_output:allvd"}),
        ((_EXPLICIT, _UNMARKED, _CLOCK, _ENERGY), {"output:time_marks"}),
        (
            (_EXPLICIT, _MARKED, _OTHER_CLOCK, _ENERGY),
            {"output:history_on_field_clock"},
        ),
    ],
)
def test_an_explicit_input_is_checked_for_what_it_must_ask(
    step: tuple[str, ...], missing: set[str]
) -> None:
    audit = _facts(*step).evidence_request_audit
    assert audit is not None and audit.status == "checked"
    assert audit.missing == missing
    assert audit.n_unconfirmed == 0


def test_an_input_that_asks_for_nothing_misses_everything_it_needs() -> None:
    audit = _facts(_EXPLICIT).evidence_request_audit
    assert audit is not None and len(audit.missing) == audit.n_required
    assert {"energy_output:etotal", "energy_output:allae"} <= audit.missing
    assert {"output:time_marks", "output:history_on_field_clock"} <= audit.missing


def test_only_explicit_analyses_are_audited_whatever_the_input_hides() -> None:
    assert _facts(_STATIC, _ENERGY).evidence_request_audit == _UNSUPPORTED
    assert _facts(_STATIC, _INCLUDE).evidence_request_audit == _UNSUPPORTED


def test_a_hidden_explicit_input_is_unassessed() -> None:
    included = _facts(_EXPLICIT, _MARKED, _CLOCK, _ENERGY, _INCLUDE)
    assert included.evidence_request_audit == _UNASSESSED
    unread = _facts(_EXPLICIT, _MARKED, "*ENERGY OUTPUT, VARIABLE=PRESELECT\n")
    assert unread.evidence_request_audit == _UNASSESSED


def test_a_miss_the_reader_cannot_confirm_is_not_the_inputs() -> None:
    # The solver may write ALLVD: it chose what the preselected request holds.
    chosen = _facts(_EXPLICIT, _MARKED, _CLOCK, _without("ALLVD"), _PRESELECT)
    assert chosen.evidence_request_audit == _UNSUPPORTED
    # The history clock divides the field one, which no run has placed.
    finer = _facts(_EXPLICIT, _MARKED, _FINER_CLOCK, _ENERGY)
    assert finer.evidence_request_audit == _UNSUPPORTED


def test_a_certain_miss_beside_an_unconfirmed_one_is_counted() -> None:
    facts = _facts(_EXPLICIT, _UNMARKED, _CLOCK, _without("ALLVD"), _PRESELECT)
    complete = _facts(_EXPLICIT, _MARKED, _CLOCK, _ENERGY).evidence_request_audit
    assert complete is not None
    assert facts.evidence_request_audit == _checked(
        "output:time_marks", n=complete.n_required, unconfirmed=1
    )


@pytest.mark.parametrize(
    ("under_integrated", "contact", "n_required"),
    [
        (True, True, 10),  # the ledger's five, ALLAE, ALLFD, ALLPW, two clocks
        (True, False, 8),
        (None, False, 8),  # not known to be fully integrated: fail closed
        (False, False, 7),
        (False, None, 9),  # nor known to be without contact
    ],
)
def test_the_requirement_follows_the_models_features(
    under_integrated: bool | None, contact: bool | None, n_required: int
) -> None:
    audit = _run._request_audit(
        (PartTraits(1, 1, "solid", under_integrated),),
        time_integration="explicit",
        contact_defined=contact,
        requested=frozenset(),
    )
    assert audit.n_required == len(audit.missing) == n_required
    assert ("energy_output:allae" in audit.missing) is (under_integrated is not False)
    assert ("energy_output:allpw" in audit.missing) is (contact is not False)


def test_an_analysis_of_unknown_type_is_not_audited() -> None:
    facts = _facts(_MARKED, _CLOCK)
    assert facts.time_integration is None
    assert facts.evidence_request_audit == _UNSUPPORTED


def test_the_initial_state_is_the_one_the_input_states() -> None:
    state = _facts(_EXPLICIT).initial_state
    assert state == InitialStateFacts(
        velocity=((frozenset({1, 2, 3, 4}), 2, pytest.approx(-30.0)),),  # m/s
        hardening=((1, pytest.approx(0.15)),),
    )


def test_none_stated_and_hidden_are_told_apart() -> None:
    reader = abaqus_solver().input_reader
    assert reader is not None
    bare = _HEAD.format(element="CAX4R").split("*INITIAL")[0] + "*STEP\n*END STEP\n"
    stated = reader.read_input_facts(bare, source_units="t-mm-s").initial_state
    assert stated == InitialStateFacts(velocity=(), hardening=())
    hidden = _facts(_EXPLICIT, _INCLUDE).initial_state
    assert hidden == InitialStateFacts(velocity=None, hardening=None)


# --- the run's own files ------------------------------------------------------

_STA = (
    " Abaqus/Standard 2025                  DATE 01-Jan-2026 TIME 09:00:00\n"
    "   1     1   1     0     1     1  1.00       1.00       1.000     \n"
    " THE ANALYSIS HAS COMPLETED SUCCESSFULLY\n"
)
_TERMS = {
    **{"ALLAE": 1.0, "ALLCD": 0.0, "ALLFD": 3.0, "ALLIE": 4.0, "ALLKE": 5.0},
    **{"ALLPD": 6.0, "ALLPW": 9.0, "ALLSE": 7.0, "ALLVD": 8.0, "ALLWK": 9.0},
    "ETOTAL": 2.0,  # KE + IE + VD + FD - PW - WK
}


def _export(path: Path, terms: dict[str, float], **manifest: str) -> Path:
    """One element, two frames and the solver's duplicate end frame."""
    t = np.array([0.0, 0.0005, 0.0005])
    inst = "PART-1-1"
    record = {
        "format": "abaqus-npz/1",
        "odb_sha256": "0" * 64,
        "abaqus_release": "Abaqus/Explicit 2025",
        "precision": "DOUBLE_PRECISION",
        "materials": ["M"],
        "sections": ["Section-E"],
        "fields": {},
        "skipped": [],
        **manifest,
    }
    arrays = {
        "manifest": np.array(json.dumps(record)),
        f"mesh/{inst}/node_labels": np.array([1, 2, 3, 4]),
        f"mesh/{inst}/node_coords": np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=float
        ),
        f"mesh/{inst}/elements/CAX4R/labels": np.array([1]),
        f"mesh/{inst}/elements/CAX4R/connectivity": np.array([[1, 2, 4, 3]]),
        "step/S/frame_times": t,
    }
    for name in ("U", "V", "A"):
        arrays[f"field/S/{name}/{inst}/data"] = np.zeros((3, 4, 2), np.float32)
        arrays[f"field/S/{name}/{inst}/node_labels"] = np.array([1, 2, 3, 4])
    for name, width in (("S", 4), ("PEEQ", 1)):
        arrays[f"field/S/{name}/{inst}/data"] = np.zeros((3, 1, width), np.float32)
        arrays[f"field/S/{name}/{inst}/element_labels"] = np.array([1])
        arrays[f"field/S/{name}/{inst}/integration_points"] = np.array([1])
    for term, value in terms.items():
        arrays[f"history/S/Assembly Assembly-1/{term}"] = np.stack(
            [t, np.array([0.0, value, value])], -1
        )
    np.savez(path, **arrays)
    return path


def _case_dir(tmp_path: Path, terms: dict[str, float] | None = None) -> Path:
    folder = tmp_path / "T-0000"
    folder.mkdir()
    (folder / "T-0000.sta").write_text(_STA, encoding="utf-8")
    deck = _HEAD.format(element="CAX4R") + _EXPLICIT + "*END STEP\n"
    (folder / "T-0000.inp").write_text(deck, encoding="utf-8")
    _export(folder / "T-0000.npz", _TERMS if terms is None else terms)
    return folder


def _evidence(folder: Path, **options: bool):
    reader = abaqus_solver().evidence_reader
    assert reader is not None
    return reader.read_run_evidence(folder, source_units="t-mm-s", **options)


def test_the_ledger_is_read_only_when_asked_for(tmp_path: Path) -> None:
    folder = _case_dir(tmp_path)
    full = _evidence(folder)
    assert full.termination is not None and full.termination[0].status == "normal"
    assert full.ledger is not None
    without = _evidence(folder, include_ledger=False)
    assert without.ledger is None
    assert without.termination == full.termination
    assert _evidence(folder, archived=True) == full


def test_an_export_the_adapter_refuses_leaves_the_ledger_unparsable(
    tmp_path: Path,
) -> None:
    folder = _case_dir(tmp_path)
    _export(folder / "T-0000.npz", _TERMS, format="abaqus-npz/0")
    assert "energy_ledger" in _evidence(folder).unparsable
    assert "energy_ledger" not in _evidence(folder, include_ledger=False).unparsable


def test_a_folder_with_no_files_is_read_as_no_evidence(tmp_path: Path) -> None:
    evidence = _evidence(tmp_path)
    assert (evidence.identity, evidence.termination, evidence.ledger) == (None,) * 3


# --- the canonical case -------------------------------------------------------


def test_a_case_needs_its_export_and_its_input(tmp_path: Path) -> None:
    folder = _case_dir(tmp_path)
    converter = abaqus_solver().converter
    assert converter is not None
    assert converter.is_convertible(folder)
    assert converter.is_convertible(folder, "T-0000")
    assert not converter.is_convertible(folder, "T-0001")
    case = converter.convert_to_case(
        folder,
        source_units="t-mm-s",
        dimension=2,
        case_id="T-0000",
        dataset_id="toy",
        generation_date="2026-01-01",
    )
    assert case.metadata.case_id == "T-0000"
    assert case.metadata.provenance is not None
    assert case.metadata.provenance.generation_date == "2026-01-01"
    assert case.response is not None and case.response.time.shape == (2,)
    (folder / "T-0000.inp").unlink()
    assert not converter.is_convertible(folder)


def test_a_real_run_starts_from_the_state_its_input_states() -> None:
    """The committed export of one real Abaqus/Explicit run."""
    solver = abaqus_solver()
    assert solver.converter is not None and solver.input_reader is not None
    name = "cyclic_element_export"
    assert solver.converter.is_convertible(_FIXTURES, name)
    case = solver.converter.convert_to_case(
        _FIXTURES, source_units="t-mm-s", dimension=2, case_id=name
    )
    deck = (_FIXTURES / f"{name}.inp").read_text(encoding="utf-8")
    facts = solver.input_reader.read_input_facts(deck, source_units="t-mm-s")
    assert facts.initial_state is not None and case.response is not None
    assert facts.initial_state.hardening == ((1, 0.01),)
    strain = case.response.element["solid"]["effective_plastic_strain"]
    assert strain[0, 0] == pytest.approx(0.01)


# --- the runner ---------------------------------------------------------------


def _runner():
    runner = abaqus_solver().runner
    assert runner is not None
    return runner


def test_the_run_command_is_one_foreground_double_precision_job(tmp_path: Path) -> None:
    runner = _runner()
    assert runner.default_executable == "abaqus"
    assert runner.deck_filename("T-0000") == "T-0000.inp"
    spec = runner.build_run_command("/opt/abaqus", tmp_path, "T-0000")
    assert spec == LaunchSpec(
        command=(
            "/opt/abaqus",
            "job=T-0000",
            "input=T-0000.inp",
            "double=both",
            "cpus=1",
            "interactive",
        ),
        cwd=tmp_path,
    )
    assert not runner.is_stand_in_command(spec.command)


def test_a_stand_in_is_told_apart_and_is_told_to_terminate(tmp_path: Path) -> None:
    runner = _runner()
    launched = runner.build_run_command(
        "python", tmp_path, "T-0000", solver_args=("fake.py",)
    )
    assert launched.command[:3] == ("python", "fake.py", "job=T-0000")
    assert runner.is_stand_in_command(launched.command)
    assert not runner.is_stand_in_command(("abaqus",))
    (plain,) = runner.build_terminate_command("abaqus", tmp_path, "T-0000")
    assert plain == LaunchSpec(("abaqus", "terminate", "job=T-0000"), cwd=tmp_path)
    (standing_in,) = runner.build_terminate_command(
        "python", tmp_path, "T-0000", launched=launched
    )
    assert standing_in.command == ("python", "fake.py", "terminate", "job=T-0000")


@pytest.mark.parametrize(
    ("case_id", "safe"),
    [
        ("T-0000", True),
        ("a" * 38, True),
        ("a" * 39, False),
        ("0-T", False),
        ("T 0", False),
        ("T.0", False),
        ("T-0\n", False),
        ("", False),
    ],
)
def test_a_case_id_must_be_a_safe_job_name(case_id: str, safe: bool) -> None:
    assert (_runner().validate_case_id(case_id) is None) is safe


def test_a_work_folder_must_not_hold_whitespace(tmp_path: Path) -> None:
    assert _runner().validate_work_dir(tmp_path / "sweep") is None
    reason = _runner().validate_work_dir(tmp_path / "my runs" / "sweep")
    assert reason is not None and "whitespace" in reason


def test_an_executable_is_resolved_on_the_path() -> None:
    assert _runner().resolve_executable(sys.executable) is not None
    assert _runner().resolve_executable("no-such-abaqus") is None


# --- the exporter -------------------------------------------------------------

_RECORD_ARGV = (
    "import json, pathlib, sys\n"
    "pathlib.Path(__file__).with_name('argv.json').write_text(json.dumps(sys.argv))\n"
    "sys.exit(7)\n"
)


def test_an_exporter_stands_in_for_the_shipped_one(tmp_path: Path) -> None:
    exporter = abaqus_solver().exporter
    assert exporter is not None
    stub = tmp_path / "stub.py"
    stub.write_text(_RECORD_ARGV, encoding="utf-8")
    code = exporter.export_cases(
        tmp_path, sys.executable, cases=["T-0000"], exporter_args=[str(stub)]
    )
    assert code == 7
    argv = json.loads((tmp_path / "argv.json").read_text(encoding="utf-8"))
    assert argv[1:] == ["--sweep", str(tmp_path), "--cases", "T-0000"]


def test_the_shipped_exporter_runs_under_the_solvers_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("scipy")
    exporter = abaqus_solver().exporter
    assert exporter is not None
    calls = []

    def run(command: list[str]) -> subprocess.CompletedProcess[bytes]:
        calls.append(command)
        assert Path(command[2]).is_file()  # still there while the export runs
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert exporter.export_cases(tmp_path, sys.executable) == 0
    ((_, python, script, *selection),) = calls
    assert python == "python" and Path(script).name == "odb_export.py"
    assert selection == ["--sweep", str(tmp_path)]


def test_a_missing_executable_stops_the_export(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    exporter = abaqus_solver().exporter
    assert exporter is not None
    with caplog.at_level(logging.ERROR):
        assert exporter.export_cases(tmp_path, "no-such-abaqus") == 3
    assert "no-such-abaqus" in caplog.text


def test_a_case_is_exported_once_its_npz_exists(tmp_path: Path) -> None:
    exporter = abaqus_solver().exporter
    assert exporter is not None
    folder = _case_dir(tmp_path)
    assert exporter.is_exported(folder) and exporter.is_exported(folder, "T-0000")
    assert not exporter.is_exported(folder, "T-0001")


# --- the conformance run ------------------------------------------------------


def _conformance():
    checker = abaqus_solver().conformance
    assert checker is not None
    return checker


def test_the_conformance_deck_is_the_deck_writers() -> None:
    pytest.importorskip("scipy")
    from structbench.datagen.abaqus import deck

    text = _HEAD.format(element="CAX4R") + deck.standard_output(
        1e-6,
        node_set="ALLN",
        node_vars=("U",),
        element_set="E",
        element_vars=("S",),
        history_node_set="ALLN",
        history_node_vars=("RF2",),
    )
    twice = text + text  # only the first request is widened
    for source in (text, twice):
        widened = _conformance().prepare_conformance_deck(source)
        assert widened.encode() == deck.with_all_energy(source).encode()
        assert widened != source
    with pytest.raises(ValueError, match="ENERGY OUTPUT"):
        _conformance().prepare_conformance_deck(_HEAD)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, {"identity_residual": pytest.approx(0.0, abs=1e-12)}),
        # total = ETOTAL + ALLWK = 13 against a balance of 11
        ({"ETOTAL": 4.0}, {"identity_residual": pytest.approx(2.0 / 13.0)}),
        ({"ALLCD": 2.0}, {"extra_nonzero_terms": ("ALLCD",)}),
        ({"ALLVD": None}, {"missing_terms": ("ALLVD",), "identity_residual": None}),
        (
            {"ALLKE": float("nan")},
            {"non_finite_terms": ("ALLKE",), "identity_residual": None},
        ),
        ({"ETOTAL": -9.0}, {"scale_zero": True, "identity_residual": None}),
    ],
)
def test_the_probe_measures_what_the_preflight_step_judges(
    tmp_path: Path, change: dict[str, float | None], expected: dict[str, object]
) -> None:
    terms = {k: v for k, v in {**_TERMS, **change}.items() if v is not None}
    folder = _case_dir(tmp_path, terms)
    probe = _conformance().check_conformance(folder, source_units="t-mm-s")
    assert probe.status == "assessed"
    assert {name: getattr(probe, name) for name in expected} == expected

    pytest.importorskip("scipy")
    from structbench.datagen import preflight

    detail = preflight.step_conformance(probe, "t-mm-s").detail
    assert list(probe.terms) == detail["terms"]
    assert list(probe.missing_terms) == detail["missing"]
    assert list(probe.extra_nonzero_terms) == detail["extra_nonzero"]
    assert probe.identity_residual == detail["identity_residual"]


def test_a_run_with_no_readable_export_is_not_assessable(tmp_path: Path) -> None:
    folder = tmp_path / "T-0000"
    folder.mkdir()
    absent = _conformance().check_conformance(folder, source_units="t-mm-s")
    assert absent.status == "not_assessable" and "no export" in absent.summary
    (folder / "T-0000.npz").write_bytes(b"not an npz")
    broken = _conformance().check_conformance(folder, source_units="t-mm-s")
    assert broken.status == "not_assessable" and "T-0000.npz" in broken.summary
    assert str(tmp_path) not in broken.summary


# --- the archive --------------------------------------------------------------

_DAT = (
    "1\n\n   Abaqus 2025                                  Date 01-Jan-2026\n"
    "   For use by An Invented Customer\n\n"
    "   On machine build-box-17\n   you are authorized to run\n"
    "   Abaqus/Explicit until 31-Dec-2099\n\n   Your site id is: 4242\n\n"
    "   *   *   *   *\n   *   Abaqus   *\n"
    " ***WARNING: THE PARAMETER HOURGLASS ON THE *SECTION CONTROLS\n"
    " FlexNet server: licence-host-3\n"
)


def _archiver():
    archiver = abaqus_solver().archiver
    assert archiver is not None
    return archiver


def test_the_plan_lists_what_exists_and_the_odb_it_expects(tmp_path: Path) -> None:
    folder = _case_dir(tmp_path)
    (folder / "runner.log").write_text("Licensed to: seat 4242\n", encoding="utf-8")
    plan = _archiver().archive_artifacts(folder, "T-0000")
    assert _archiver().retained_artifact_label == "ODB"
    assert plan.run_files == (folder / "T-0000.sta",)  # no .msg, .dat or runner.log
    assert plan.export_files == (folder / "T-0000.npz",)
    assert plan.retained_files == (folder / "T-0000.odb",)
    assert not plan.retained_files[0].exists()  # so its absence can be reported


_MARK = b"   [licence header removed by archive.py]\n"


@pytest.mark.parametrize("suffix", [".dat", ".msg"])
@pytest.mark.parametrize(
    ("content", "kept"),
    [
        (
            _DAT.encode(),
            b"\n   Abaqus 2025                                  Date 01-Jan-2026\n"
            b"\n\n\n   *   *   *   *\n   *   Abaqus   *\n"
            b" ***WARNING: THE PARAMETER HOURGLASS ON THE *SECTION CONTROLS\n",
        ),
        (
            b" Abaqus 2025\n Licensed to: seat 4242\n STEP 1\n",
            b" Abaqus 2025\n STEP 1\n",
        ),
        (b"", b""),
        (
            b" STEP 1\r\n licen\xe7e \xff\r\n   *   *\r\n no final newline",
            b"   *   *\n no final newline",
        ),
    ],
)
def test_the_redaction_is_pinned(
    tmp_path: Path, suffix: str, content: bytes, kept: bytes
) -> None:
    """Archived copies are compared byte for byte with a later run's redaction."""
    path = tmp_path / f"T-0000{suffix}"
    path.write_bytes(content)
    assert _archiver().redact_for_archive(path) == _MARK + kept


def test_no_licence_detail_survives_and_the_record_does(tmp_path: Path) -> None:
    path = tmp_path / "T-0000.dat"
    path.write_text(_DAT, encoding="utf-8")
    redacted = _archiver().redact_for_archive(path)
    assert redacted is not None
    for secret in (b"Invented", b"build-box", b"4242", b"2099", b"licence-host"):
        assert secret not in redacted
    assert b"Abaqus 2025" in redacted and b"***WARNING" in redacted


def test_other_files_are_archived_as_they_are(tmp_path: Path) -> None:
    assert _archiver().redact_for_archive(tmp_path / "T-0000.sta") is None


def _prunable(tmp_path: Path) -> Path:
    folder = tmp_path / "T-0000"
    folder.mkdir()
    odb = folder / "T-0000.odb"
    odb.write_bytes(b"odb" * 100)
    digest = hashlib.sha256(odb.read_bytes()).hexdigest()
    _export(folder / "T-0000.npz", _TERMS, odb_sha256=digest)
    return odb


def _vouch(tmp_path: Path, odb: Path, status="admitted", **options: bool):
    return _archiver().vouch_for_prune(
        tmp_path, "T-0000", [odb], solver_status=status, **options
    )


def test_an_odb_may_go_only_when_the_export_was_made_from_it(tmp_path: Path) -> None:
    odb = _prunable(tmp_path)
    assert _vouch(tmp_path, odb) is None
    odb.write_bytes(b"another run")
    reason = _vouch(tmp_path, odb)
    assert reason is not None and "sha256" in reason
    odb.unlink()
    assert _vouch(tmp_path, odb) is not None


def test_an_export_that_cannot_be_read_vouches_for_nothing(tmp_path: Path) -> None:
    odb = _prunable(tmp_path)
    export = odb.with_suffix(".npz")
    export.write_bytes(b"not an npz")
    assert _vouch(tmp_path, odb) is not None
    export.unlink()
    assert _vouch(tmp_path, odb) is not None


def test_an_experimental_solvers_raw_files_are_kept_by_default(tmp_path: Path) -> None:
    odb = _prunable(tmp_path)
    assert _vouch(tmp_path, odb, "experimental") is not None
    assert _vouch(tmp_path, odb, "experimental", allow_experimental=True) is None


# --- shared use ---------------------------------------------------------------


def test_one_solver_serves_many_threads(tmp_path: Path) -> None:
    """The runner and ``collect`` share one instance across worker threads."""
    solver: Solver = default_registry().require("abaqus")
    folder = _case_dir(tmp_path)

    def work(_: int) -> tuple[object, ...]:
        assert solver.evidence_reader and solver.conformance and solver.runner
        return (
            solver.evidence_reader.read_run_evidence(folder, source_units="t-mm-s"),
            solver.conformance.check_conformance(
                folder, source_units="t-mm-s"
            ).identity_residual,
            solver.runner.build_run_command("abaqus", folder, "T-0000"),
        )

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(work, range(32)))
    assert all(result == results[0] for result in results)
