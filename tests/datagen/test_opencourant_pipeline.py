"""The OpenCourant example through every stage of ``structbench-datagen``.

No solver runs here: a script stands in for the starter and the engine and hands
back what OpenCourant ``cb760c206e34`` wrote for a 4x32 rod at 150 m/s, five frames
long (``tests/fixtures/opencourant/tied_wedge``). The example is cut to that run.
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

from structbench.core import Absence, AbsenceReason, EvidenceItem  # noqa: E402
from structbench.core.io import load_run_evidence, read_case  # noqa: E402
from structbench.datagen import cli, collect  # noqa: E402
from structbench.datagen.definition import load_definition, load_problem  # noqa: E402
from structbench.validation.measures.taylor import taylor_outcome  # noqa: E402
from structbench.verification.criteria import judge  # noqa: E402
from structbench.verification.report import from_json  # noqa: E402
from structbench.verification.results import Verdict  # noqa: E402

FIXTURE = Path(__file__).parents[1] / "fixtures" / "opencourant" / "tied_wedge"
NAME, CASE = "opencourant_copper_rod", "OCR-pilot-0000"
FRAMES = {f"{CASE}A00{n}" for n in range(1, 6)}
#: The fixture ran in a container and its listings had their host name taken out. The
#: stand-in puts back what a native run prints: a host, and the deck's own path.
HOST = "somebodys-laptop"

#: ``-i <deck>`` as OpenCourant answers it: files named for the deck, the engine deck
#: cut from it, the log on standard output.
STAND_IN = f"""\
#!/bin/sh
[ "$1" = "-i" ] && [ -f "$2" ] || exit 1
job=${{2%_0000.rad}}
sed -n '/^#RADIOSS ENGINE/,$p' "$2" > "${{job}}_0001.rad"
for part in T01 A001 A002 A003 A004 A005; do
  gunzip -c "{FIXTURE}/tied_wedge$part.gz" > "$job$part"
done
for part in _0000.out _0001.out; do
  sed "s|<host>|{HOST}|; s|/work/tied_wedge|$PWD/$job|" \\
    "{FIXTURE}/tied_wedge$part" > "$job$part"
done
cat "{FIXTURE}/runner.log"
"""

#: The example cut to the fixture's run. No margin of free space is asked of the
#: machine that runs the tests.
CUT = {
    "n_intervals = 410": "n_intervals = 4",
    "  { v0 = 100.0 },\n  { v0 = 150.0 },\n  { v0 = 200.0 },\n": "  { v0 = 150.0 },\n",
    'refine = ["2"]': 'refine = ["1"]',
    'production = "2"': 'production = "1"',
    'fine_cases = ["OCR-pilot-0001"]': f'fine_cases = ["{CASE}"]',
    "min_free_gb = 20.0": "min_free_gb = 0.0",
    "fraction = 0.05": "fraction = 0.0",
    'cases = ["OCR-pilot-0001"]': "cases = []",
}


def _files(folder: Path) -> set[str]:
    return {p.name for p in folder.iterdir()}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_new_writes_an_opencourant_dataset_that_passes_check(tmp_path, capsys):
    dataset = tmp_path / "my_rod"
    assert cli.main(["new", str(dataset), "--solver", "opencourant"]) == 0
    assert _files(dataset) == {
        "dataset.toml",
        "problem.py",
        "README.md",
        "DATA_CARD.md",
    }
    toml = tomllib.loads((dataset / "dataset.toml").read_text(encoding="utf-8"))
    assert (toml["dataset"]["name"], toml["dataset"]["solver"]) == (
        "my_rod",
        "opencourant",
    )
    assert NAME not in (dataset / "README.md").read_text(encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["check", str(dataset)]) == 0
    out = capsys.readouterr().out
    assert "ok: my_rod" in out and "experimental (ADR-0079)" in out


@pytest.mark.skipif(sys.platform == "win32", reason="runs a shell script")
def test_every_stage_runs_on_the_opencourant_example(tmp_path, capsys):
    dataset = tmp_path / NAME
    assert cli.main(["new", str(dataset), "--solver", "opencourant"]) == 0
    toml = dataset / "dataset.toml"
    text = toml.read_text(encoding="utf-8")
    for old, new in CUT.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    toml.write_text(text, encoding="utf-8")
    commit_definition(dataset)
    exe = tmp_path / "fake_opencourant"
    exe.write_text(STAND_IN)
    exe.chmod(0o755)
    work, sweep = tmp_path / "runs", tmp_path / "runs" / NAME
    case_dir, h5 = sweep / CASE, sweep / "canonical" / f"{CASE}.h5"
    at, of = ["--sweep", str(sweep)], ["--dataset", str(dataset)]

    def stage(*argv: str) -> tuple[int, str]:
        capsys.readouterr()
        code = cli.main(list(argv))
        said = capsys.readouterr()
        return code, said.out + said.err

    assert stage("check", str(dataset))[0] == 0

    # preflight: everything one replayed mesh can show passes. The other levels and
    # the finer clock need runs of their own, so the stamp does not open the gate.
    made = [*of, "--work-root", str(work)]
    code, said = stage("preflight", *made, "--solver-exe", str(exe))
    assert code == 1, said
    stamp = _json(sweep / "preflight" / "stamp.json")
    verdicts = {name: step["verdict"] for name, step in stamp["steps"].items()}
    assert {name for name, verdict in verdicts.items() if verdict == "pass"} >= {
        *("deck_regression", "feasibility", "conformance", "increment"),
        *("energy", "budget", "verification"),
    }, verdicts
    assert (verdicts["space"], verdicts["frame"]) == ("not_assessable",) * 2
    assert (stamp["solver"], stamp["passed"]) == ("opencourant", False)
    refused, said = stage("generate", *made, "--split", "train")
    assert refused != 0 and "the preflight stamp did not pass" in said

    # generate: the sweep and each case say which solver, and that it is experimental
    code, said = stage("generate", *made, "--split", "pilot")
    assert (code, said.strip()) == (0, "written=1")
    for record, form in (
        (sweep / "sweep.json", None),
        (case_dir / "provenance.json", "structbench-provenance/4"),
    ):
        written = _json(record)
        assert (written["solver"], written["solver_status"], written["dimension"]) == (
            "opencourant",
            "experimental",
            2,
        )
        assert form is None or written["format"] == form
    # The replayed output is of this very deck.
    deck = case_dir / f"{CASE}_0000.rad"
    assert deck.read_bytes() == (FIXTURE / "tied_wedge_0000.rad").read_bytes()

    code, said = stage("run", *at, "--solver-exe", str(exe))
    assert code == 0, said
    run = _json(case_dir / "run.json")
    assert (run["status"], run["solver"], run["stand_in"]) == (
        "completed",
        "opencourant",
        True,
    )
    assert run["solver_version"] is None  # OpenCourant prints only a commit

    # export: there is nothing to do, and that is not a fault
    before = _files(case_dir)
    code, said = stage("export", *at)
    assert code == 0 and "nothing to export" in said
    assert _files(case_dir) == before

    assert stage("convert", *at) == (0, "written=1 skipped=0 failed=0\n")
    case = read_case(h5)
    assert (case.metadata.dimension, case.metadata.dataset_id) == (2, NAME)
    assert case.metadata.provenance.solver_name == "OpenCourant"
    np.testing.assert_allclose(
        case.response.time, np.arange(5) * 2.0**-10 * 1e-3, rtol=1e-6
    )
    problem = load_problem(dataset)
    grid = problem.mesh(_json(case_dir / "provenance.json")["params"])
    np.testing.assert_allclose(case.nodes.coords, grid.coords * 1e-3, atol=1e-12)
    # The deck numbers the cells on the axis first, so only the set is the same.
    cells = case.elements["solid"].connectivity
    assert len(cells) == len(grid.connectivity)
    assert {*map(tuple, cells.tolist())} == {
        *map(tuple, (grid.connectivity - 1).tolist())
    }
    qoi, taylor = problem.qoi(case), taylor_outcome(case)
    assert qoi["final_length"] == pytest.approx(taylor.length, rel=1e-12)
    # 3.9 us at up to 150 m/s takes 0.59 mm off 40 mm at most.
    assert 0.0394 < qoi["final_length"] < 0.04 and qoi["face_radius"] > 0.005

    evidence = tmp_path / "evidence.json"
    assert collect.main([*at, "--out", str(evidence)]) == 0
    recorded = load_run_evidence(evidence.read_text(encoding="utf-8"))[CASE]
    assert recorded.identity is not None and recorded.identity.name == "opencourant"
    assert recorded.identity.revision == "cb760c206e34"
    assert recorded.ledger is not None

    # verify: the one failing row is the gap the definition accepts
    code, said = stage("verify", *at, *of)
    assert code == 1 and "cases=1 fail_rows=1" in said
    assert f"fail {CASE}: solver_identity_complete=" in said
    record = from_json(
        (sweep / "datacheck" / "measurements.json").read_text(encoding="utf-8")
    )
    (judged,) = judge(record).cases
    failing = {r.quantity for r in judged.results if r.verdict is Verdict.FAIL}
    assert failing == set(load_definition(dataset).pilot.accepted_gaps)
    # OpenCourant reports no energy for the rigid wall, so these have no value.
    (measured,) = record.cases
    absence = {m.quantity: m.absence for m in measured.measurements}
    for row in ("energy_gain_max", "energy_loss_max", "energy_residual_final"):
        assert absence[row] == Absence(
            AbsenceReason.SOURCE_MISSING, frozenset({EvidenceItem.E5})
        )

    # converge: one level leaves nothing to compare, and the stage says so
    code, said = stage("converge", *at, *of)
    assert code == 1 and "0 cases across levels, 0 findings" in said
    assert _json(sweep / "converge" / "convergence.json")["solver"] == "opencourant"

    assert stage("card", *of, *at)[0] == 0
    card = (dataset / "DATA_CARD.md").read_text(encoding="utf-8")
    assert "**The solver 'opencourant' is experimental (ADR-0079)" in card
    assert "launched with a script in the solver's place" in card
    # what a solver without an exporter has no use for
    assert "| Generated | Completed | Converted | Verified |" in card
    assert "Exported" not in card and "structbench-datagen export" not in card
    assert str(tmp_path) not in card

    # archive: the record and T01 are copied once each, the animation is not
    tree = tmp_path / "tree"
    archive = ("archive", *at, *of, "--data-root", str(tree), "--yes")
    code, said = stage(*archive)
    kept = tree / "raw" / NAME / "opencourant" / CASE
    record_files = {
        f"{CASE}_0000.rad",
        f"{CASE}_0001.rad",
        f"{CASE}_0000.out",
        f"{CASE}_0001.out",
        f"{CASE}T01",
        "provenance.json",
        "run.json",
        "runner.log",
        "convert_receipt.json",
    }
    assert _files(kept) == record_files
    # A file listed twice would be copied, then found there and verified.
    n_files = len(record_files) + 1
    assert code == 0 and f"copied={n_files} verified=0 withheld=0 stopped=0" in said
    assert (tree / "canonical" / NAME / f"{CASE}.h5").read_bytes() == h5.read_bytes()

    # ... with this machine's paths and name cleared from it
    listing = (case_dir / f"{CASE}_0000.out").read_text(encoding="utf-8")
    assert HOST in listing and str(tmp_path) in listing
    for path in kept.iterdir():
        assert str(tmp_path).encode() not in path.read_bytes(), path.name
        assert HOST.encode() not in path.read_bytes(), path.name

    # prune: refused for an experimental solver, unless that is asked for by name
    code, said = stage(*archive, "--prune-raw")
    assert code == 1 and f"refused {CASE}: OpenCourant is experimental" in said
    assert _files(case_dir) >= FRAMES
    # ... and then only for the very bytes that were converted
    prune = (*archive, "--prune-raw", "--allow-experimental-prune")
    frame = case_dir / f"{CASE}A003"
    converted = frame.read_bytes()
    frame.write_bytes(converted + b"\0")
    code, said = stage(*prune)
    assert code == 1 and f"refused {CASE}: {frame.name}: its sha256 is not" in said
    assert _files(case_dir) >= FRAMES
    frame.write_bytes(converted)
    code, said = stage(*prune)
    assert code == 0 and said.count("pruned ") == len(FRAMES)
    assert _files(case_dir) == before - FRAMES | {"convert_receipt.json"}
