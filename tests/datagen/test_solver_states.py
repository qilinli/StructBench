"""A solver is admitted or experimental, and the stages say which (ADR-0079).

What a solver may do is what it has code for, not its status: an experimental one
runs every stage and its data is marked; one without the code is refused (ADR-0082).
"""

import json
from dataclasses import replace

import pytest
from _datagen_fixtures import (
    MINIMAL_TOML,
    PYTHON,
    REGISTRY,
    TOY,
    TOY_ADMITTED,
    TOY_TOML,
    commit_definition,
    write_definition,
    write_toy_case,
    write_toy_script,
)

pytest.importorskip("scipy")

from structbench.core import SolverRegistry  # noqa: E402
from structbench.datagen import (  # noqa: E402
    archive,
    card,
    cli,
    converge,
    definition,
    generate,
    preflight,
    run,
    template,
    verify,
)

EXPERIMENTAL = SolverRegistry([TOY])
ADMITTED = SolverRegistry([TOY_ADMITTED])
BANNER = "**The solver 'toysolver' is experimental (ADR-0079)"


@pytest.fixture
def toy(tmp_path):
    ds = write_definition(tmp_path / "toy", toml=TOY_TOML)
    (ds / card.CARD_FILE).write_bytes(card.template_card("toy").encode("utf-8"))
    return ds


def test_the_open_solvers_are_experimental_and_lsdyna_generates_no_data():
    assert REGISTRY.names() == ("abaqus", "calculix", "lsdyna", "opencourant")
    assert REGISTRY.admitted_names() == ("abaqus", "lsdyna")
    assert REGISTRY.experimental_names() == ("calculix", "opencourant")
    assert REGISTRY.datagen_names() == ("abaqus", "calculix", "opencourant")


def test_a_solver_that_is_not_registered_is_refused(tmp_path, capsys):
    ds = write_definition(tmp_path / "t", toml=TOY_TOML)
    with pytest.raises(definition.DefinitionError, match="dataset.solver"):
        definition.load_definition(ds, registry=REGISTRY)
    assert cli.main(["check", str(ds)]) == 1
    assert "dataset.solver" in capsys.readouterr().out


def test_check_accepts_an_experimental_solver_and_says_so(toy, capsys):
    assert template.main_check([str(toy)], registry=EXPERIMENTAL) == 0
    out = capsys.readouterr().out
    assert "note: solver 'toysolver' is experimental (ADR-0079)" in out


def test_check_says_nothing_of_an_admitted_solver(tmp_path, toy, capsys):
    assert cli.main(["check", str(write_definition(tmp_path / "a"))]) == 0
    assert template.main_check([str(toy)], registry=ADMITTED) == 0
    assert "experimental" not in capsys.readouterr().out


def test_new_offers_only_a_solver_with_a_template(tmp_path, capsys):
    target = str(tmp_path / "d")
    assert cli.main(["new", target, "--solver", "lsdyna"]) == 2
    assert "no template for solver 'lsdyna'" in capsys.readouterr().err
    assert cli.main(["new", target, "--solver", "nastran"]) == 2
    assert "unknown solver 'nastran'" in capsys.readouterr().err
    assert not (tmp_path / "d").exists()


# --- the stages -----------------------------------------------------------------


@pytest.mark.parametrize(
    "stage, argv",
    [
        (generate, ["--dataset", "{ds}", "--work-root", "{tmp}"]),
        (preflight, ["--dataset", "{ds}", "--work-root", "{tmp}"]),
        (converge, ["--dataset", "{ds}", "--sweep", "{tmp}"]),
        (verify, ["--dataset", "{ds}", "--sweep", "{tmp}"]),
        (archive, ["--dataset", "{ds}", "--sweep", "{tmp}", "--data-root", "{tmp}/o"]),
    ],
)
def test_a_stage_refuses_a_solver_it_has_no_code_for(tmp_path, capsys, stage, argv):
    """LS-DYNA is admitted, and has readers but nothing that launches a case."""
    toml = MINIMAL_TOML.replace('solver = "abaqus"', 'solver = "lsdyna"')
    ds = write_definition(tmp_path / "toy", toml=toml)
    assert stage.main([a.format(ds=ds, tmp=tmp_path) for a in argv]) == 2
    err = capsys.readouterr().err
    assert "solver 'lsdyna'" in err and "has no code for it" in err
    assert not (tmp_path / "toy" / "preflight").exists()


def test_a_sweep_stage_refuses_it_too(tmp_path, capsys):
    argv = ["--sweep", str(tmp_path), "--solver", "lsdyna", "--solver-exe", PYTHON]
    assert run.main(argv) == 2
    assert "has no code for it" in capsys.readouterr().err


def test_an_experimental_solver_generates_and_runs_marked_data(toy, tmp_path):
    commit_definition(toy)
    work = tmp_path / "work"
    argv = ["--dataset", str(toy), "--work-root", str(work), "--split", "pilot"]
    assert generate.main(argv, registry=EXPERIMENTAL) == 0
    sweep = work / "toy"
    record = json.loads((sweep / "sweep.json").read_text(encoding="utf-8"))
    assert record["format"] == "structbench-sweep/1"
    assert (record["solver"], record["solver_status"]) == ("toysolver", "experimental")
    case = sweep / "TOY-pilot-0000"
    prov = json.loads((case / "provenance.json").read_text(encoding="utf-8"))
    assert prov["format"] == "structbench-provenance/4"
    assert (prov["solver"], prov["solver_status"]) == ("toysolver", "experimental")
    assert prov["dimension"] == 2 and "inp_sha256" not in prov
    assert (case / "TOY-pilot-0000.toy").is_file()
    argv = ["--sweep", str(sweep), "--solver-exe", PYTHON]
    argv += ["--solver-args", write_toy_script(tmp_path)]
    assert run.main(argv, registry=EXPERIMENTAL) == 0


# --- the card -------------------------------------------------------------------


def _card(ds, registry, *, sweep=None):
    argv = ["--dataset", str(ds), *(["--sweep", str(sweep)] if sweep else [])]
    assert card.main(argv, registry=registry) == 0
    return (ds / card.CARD_FILE).read_text(encoding="utf-8")


def test_the_card_says_the_solver_is_experimental(toy):
    assert BANNER in _card(toy, EXPERIMENTAL)
    assert "experimental" not in _card(toy, ADMITTED)


@pytest.mark.parametrize("record", ["sweep.json", "provenance.json", "stamp.json"])
def test_the_card_remembers_a_sweep_made_while_the_solver_was_experimental(
    toy, tmp_path, record
):
    """Admitting a solver does not clear the data made before it was admitted."""
    sweep = tmp_path / "sweep"
    case = write_toy_case(sweep, "TOY-train-0000", solver=TOY_ADMITTED)
    assert "experimental" not in _card(toy, ADMITTED, sweep=sweep)
    path = {
        "sweep.json": sweep / "sweep.json",
        "provenance.json": case / "provenance.json",
        "stamp.json": sweep / "preflight" / "stamp.json",
    }[record]
    path.parent.mkdir(exist_ok=True)
    known = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if record == "stamp.json":
        known = {"passed": False, "steps": {}, "created_utc": "2026-01-01"}
    path.write_text(json.dumps({**known, "solver_status": "experimental"}))
    text = _card(toy, ADMITTED, sweep=sweep)
    assert "solver 'toysolver' was experimental (ADR-0079) when this sweep" in text
    assert BANNER in _card(toy, EXPERIMENTAL, sweep=sweep)


def test_the_card_of_a_solver_read_directly_has_no_export(toy, tmp_path):
    sweep = tmp_path / "sweep"
    case = write_toy_case(sweep, "TOY-train-0000")
    record = {"status": "completed", "solver_version": "1.0", "stand_in": True}
    (case / "run.json").write_text(json.dumps(record), encoding="utf-8")
    text = _card(toy, EXPERIMENTAL, sweep=sweep)
    assert "Exported" not in text and "structbench-datagen export" not in text
    assert "| Generated | Completed | Converted | Verified |" in text
    assert "solver release 1.0 (toysolver): 1 runs" in text
    assert "1 runs were launched with a script in the solver's place" in text
    # a record older than ``stand_in`` is judged on the command it kept
    record = {"status": "completed", "command": ["python", "toy.py", "run", "x"]}
    (case / "run.json").write_text(json.dumps(record), encoding="utf-8")
    assert "a script in the solver's place" in _card(toy, EXPERIMENTAL, sweep=sweep)
    record["command"] = ["toysolver", "run", "x"]
    (case / "run.json").write_text(json.dumps(record), encoding="utf-8")
    assert "in the solver's place" not in _card(toy, EXPERIMENTAL, sweep=sweep)


def test_a_solver_with_an_exporter_keeps_the_export_column(toy, tmp_path):
    class _Exporter:
        def is_exported(self, case_dir, case_id=None):
            return True

    registry = SolverRegistry([replace(TOY, exporter=_Exporter())])
    sweep = tmp_path / "sweep"
    write_toy_case(sweep, "TOY-train-0000")
    text = _card(toy, registry, sweep=sweep)
    assert "Exported" in text and "structbench-datagen export" in text
