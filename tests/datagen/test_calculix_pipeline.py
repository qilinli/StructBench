"""The CalculiX example through every stage of ``structbench-datagen``.

No solver runs here: a script stands in for ``ccx`` and hands back the output
CalculiX 2.24 wrote for a 4x32 rod at 150 m/s, three frames long
(``tests/fixtures/calculix/tied_wedge``). The example is cut to that run.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from _datagen_fixtures import commit_definition  # noqa: E402

from structbench.core.io import load_run_evidence, read_case  # noqa: E402
from structbench.datagen import cli, collect  # noqa: E402
from structbench.datagen.definition import load_problem  # noqa: E402
from structbench.validation.measures.taylor import taylor_outcome  # noqa: E402

FIXTURE = Path(__file__).parents[1] / "fixtures" / "calculix" / "tied_wedge"
NAME, CASE = "calculix_copper_rod", "CCX-pilot-0000"

#: ``ccx -i <job>`` as CalculiX answers it: files named for the job, the log on
#: standard output.
STAND_IN = f"""\
#!/bin/sh
[ "$1" = "-i" ] && [ -f "$2.inp" ] || exit 1
gunzip -c "{FIXTURE}/tied_wedge.frd.gz" > "$2.frd"
gunzip -c "{FIXTURE}/tied_wedge.dat.gz" > "$2.dat"
cp "{FIXTURE}/tied_wedge.sta" "$2.sta"
cat "{FIXTURE}/runner.log"
"""

#: The example cut to the fixture's run, which is in g, mm and ms.
CUT = {
    'units = "t-mm-s"': 'units = "g-mm-ms"',
    'unit_system = "t-mm-s"': 'unit_system = "g-mm-ms"',
    "rho = 8.96e-9": "rho = 8.96e-3",
    "frame_interval = 1.0e-6": "frame_interval = 1.0e-3",
    "n_intervals = 400": "n_intervals = 3",
    "v0 = [1.0e5, 2.0e5]": "v0 = [100.0, 200.0]",
    "  { v0 = 1.0e5 },\n  { v0 = 1.5e5 },\n  { v0 = 2.0e5 },\n": "  { v0 = 150.0 },\n",
    'refine = ["2"]': 'refine = ["1"]',
    'production = "2"': 'production = "1"',
    'fine_cases = ["CCX-pilot-0001"]': f'fine_cases = ["{CASE}"]',
    "fraction = 0.05": "fraction = 0.0",
    'cases = ["CCX-pilot-0001"]': "cases = []",
}


def _new(tmp_path: Path) -> Path:
    dataset = tmp_path / NAME
    assert cli.main(["new", str(dataset), "--solver", "calculix"]) == 0
    return dataset


def _files(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir()}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_new_writes_a_calculix_dataset_that_passes_check(tmp_path, capsys):
    dataset = tmp_path / "my_rod"
    assert cli.main(["new", str(dataset), "--solver", "calculix"]) == 0
    assert _files(dataset) == {
        "dataset.toml",
        "problem.py",
        "README.md",
        "DATA_CARD.md",
    }
    toml = tomllib.loads((dataset / "dataset.toml").read_text(encoding="utf-8"))
    assert (toml["dataset"]["name"], toml["dataset"]["solver"]) == (
        "my_rod",
        "calculix",
    )
    capsys.readouterr()
    assert cli.main(["check", str(dataset)]) == 0
    out = capsys.readouterr().out
    assert "ok: my_rod" in out and "experimental (ADR-0079)" in out


@pytest.mark.skipif(sys.platform == "win32", reason="runs a shell script")
def test_every_stage_runs_on_the_calculix_example(tmp_path, capsys):
    dataset = _new(tmp_path)
    toml = dataset / "dataset.toml"
    text = toml.read_text(encoding="utf-8")
    for old, new in CUT.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    toml.write_text(text, encoding="utf-8")
    commit_definition(dataset)
    ccx = tmp_path / "fake_ccx"
    ccx.write_text(STAND_IN)
    ccx.chmod(0o755)
    work, sweep = tmp_path / "runs", tmp_path / "runs" / NAME
    case_dir, h5 = sweep / CASE, sweep / "canonical" / f"{CASE}.h5"
    at, of = ["--sweep", str(sweep)], ["--dataset", str(dataset)]

    def stage(*argv: str) -> tuple[int, str]:
        capsys.readouterr()
        code = cli.main(list(argv))
        said = capsys.readouterr()
        return code, said.out + said.err

    assert stage("check", str(dataset))[0] == 0

    # generate: the sweep and each case say which solver, and that it is experimental
    code, said = stage("generate", *of, "--work-root", str(work), "--split", "pilot")
    assert (code, said.strip()) == (0, "written=1")
    for record, form in (
        (sweep / "sweep.json", None),
        (case_dir / "provenance.json", "structbench-provenance/4"),
    ):
        written = _json(record)
        assert (written["solver"], written["solver_status"], written["dimension"]) == (
            "calculix",
            "experimental",
            2,
        )
        assert form is None or written["format"] == form
    assert _json(case_dir / "provenance.json")["params"]["refine"] == "1"

    code, said = stage("run", *at, "--solver-exe", str(ccx))
    assert code == 0, said
    run = _json(case_dir / "run.json")
    assert (run["status"], run["solver"], run["solver_version"]) == (
        "completed",
        "calculix",
        "2.24",
    )
    assert run["stand_in"] is True

    # export: there is nothing to do, and that is not a fault
    before = _files(case_dir)
    code, said = stage("export", *at)
    assert code == 0 and "nothing to export" in said
    assert _files(case_dir) == before

    assert stage("convert", *at) == (0, "written=1 skipped=0 failed=0\n")
    case = read_case(h5)
    assert (case.metadata.dimension, case.metadata.dataset_id) == (2, NAME)
    assert case.metadata.provenance.solver_name == "CalculiX"
    problem = load_problem(dataset)
    grid = problem.mesh(_json(case_dir / "provenance.json")["params"])
    np.testing.assert_allclose(case.nodes.coords, grid.coords * 1e-3, atol=1e-12)
    np.testing.assert_array_equal(
        case.elements["solid"].connectivity, grid.connectivity - 1
    )
    qoi, taylor = problem.qoi(case), taylor_outcome(case)
    assert qoi["final_length"] == pytest.approx(taylor.length, rel=1e-12)
    # 3 us at up to 150 m/s takes 0.45 mm off 40 mm at most.
    assert 0.0395 < qoi["final_length"] < 0.04 and qoi["face_radius"] > 0.005

    evidence = tmp_path / "evidence.json"
    assert collect.main([*at, "--out", str(evidence)]) == 0
    recorded = load_run_evidence(evidence.read_text(encoding="utf-8"))[CASE]
    assert recorded.identity is not None and recorded.identity.name == "calculix"
    assert recorded.ledger is not None

    # verify: the one failing row is the gap the definition accepts
    code, said = stage("verify", *at, *of)
    assert code == 1 and "cases=1 fail_rows=1" in said
    assert f"fail {CASE}: solver_identity_complete=" in said

    assert stage("card", *of, *at)[0] == 0
    card = (dataset / "DATA_CARD.md").read_text(encoding="utf-8")
    assert "**The solver 'calculix' is experimental (ADR-0079)" in card
    assert "- solver release 2.24 (calculix): 1 runs" in card
    assert "launched with a script in the solver's place" in card
    # what a solver without an exporter has no use for
    assert "| Generated | Completed | Converted | Verified |" in card
    assert "Exported" not in card and "structbench-datagen export" not in card
    assert str(tmp_path) not in card

    # archive: the record is copied, the raw results are not, and none is deleted
    tree = tmp_path / "tree"
    archive = ("archive", *at, *of, "--data-root", str(tree), "--yes")
    assert stage(*archive)[0] == 0
    kept = tree / "raw" / NAME / "calculix" / CASE
    assert _files(kept) == {
        f"{CASE}.inp",
        f"{CASE}.sta",
        "provenance.json",
        "run.json",
        "runner.log",
        "convert_receipt.json",
    }
    assert (tree / "canonical" / NAME / f"{CASE}.h5").read_bytes() == h5.read_bytes()
    assert str(tmp_path) not in (kept / "run.json").read_text(encoding="utf-8")
    for asked in ((), ("--allow-experimental-prune",)):
        code, said = stage(*archive, "--prune-raw", *asked)
        assert code == 1 and f"refused {CASE}: CalculiX is experimental" in said
    assert {f"{CASE}.frd", f"{CASE}.dat"} <= _files(case_dir)
