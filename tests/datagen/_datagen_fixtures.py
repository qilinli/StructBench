"""A minimal definition and a toy solver, shared by the data-generation tests.

Test folders are not packages: a test imports this module by its bare name, which
no other folder uses (``conftest`` is one name for several files).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from structbench.core import (
    ArchivePlan,
    Case,
    ConformanceProbeResult,
    ElementBlock,
    LaunchSpec,
    Material,
    Metadata,
    Nodes,
    Response,
    RunEvidence,
    Solver,
    SolverIdentity,
    TerminationRecord,
)
from structbench.solvers import default_registry

REGISTRY = default_registry()
ABAQUS = REGISTRY.require("abaqus")

MINIMAL_TOML = """\
[dataset]
name = "toy"
case_prefix = "TOY"
units = "t-mm-s"
solver = "abaqus"

[declaration]
unit_system = "t-mm-s"
discretisation = "FEM"
erosion = false
fields = ["node/displacement", "solid/stress", "global/kinetic_energy"]

[fixed]
E = 1000.0

[variables]
L = [1.0, 2.0]
v0 = [10.0, 20.0]

[splits.train]
n = 4
seed = 1

[splits.pilot]
points = [{ L = 1.0, v0 = 10.0 }, { L = 2.0, v0 = 20.0 }]
probe = true

[levels]
refine_key = "refine"
production = "1"
pilot = ["1", "2"]

[pilot]
split = "pilot"
fine_cases = ["TOY-pilot-0000"]
min_free_gb = 5.0
accepted_gaps = ["solver_identity_complete"]

[qoi]
names = ["length"]
units = ["m"]
"""
_ABAQUS_LINE = 'solver = "abaqus"'
assert MINIMAL_TOML.count(_ABAQUS_LINE) == 1
#: The same definition, run on the toy solver.
TOY_TOML = MINIMAL_TOML.replace(_ABAQUS_LINE, 'solver = "toysolver"')

MINIMAL_PROBLEM = '''\
"""A toy problem: one quad per level, byte-stable."""

from structbench.datagen.mesh import structured_quad_mesh


def title(params):
    return "toy"


def grid(params):
    k = int(params.get("refine", 1))
    return structured_quad_mesh(k, k, 0.0, float(params["L"]), 0.0, 1.0)


def input_deck(params, variant):
    g = grid(params)
    rows = [
        f"{label}, {float(x)!r}, {float(y)!r}"
        for label, (x, y) in zip(g.node_labels, g.coords, strict=True)
    ]
    return "\\n".join(["*HEADING", title(params), "*NODE", *rows, ""])


def mesh(params):
    return grid(params)


def qoi(case):
    x = case.nodes.coords
    return {"length": float(x[:, 0].max() - x[:, 0].min())}
'''


def problem_with(extra: str) -> str:
    """The minimal problem with ``extra`` at its end.

    A function defined again there takes the first one's place, so a test changes
    a hook without matching the text of this one.
    """
    return f"{MINIMAL_PROBLEM}\n\n{extra}\n"


def write_definition(
    dataset_dir: Path, *, toml: str | None = None, problem: str | None = None
) -> Path:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "dataset.toml").write_bytes((toml or MINIMAL_TOML).encode())
    (dataset_dir / "problem.py").write_bytes((problem or MINIMAL_PROBLEM).encode())
    return dataset_dir


def commit_definition(dataset_dir: Path, message: str = "a definition") -> None:
    """Commit the folder, which ``generate`` asks of a definition."""
    git = ["git", "-C", str(dataset_dir), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", message, "--allow-empty"], check=True)


# --- a solver whose results are read directly -----------------------------------

#: What the toy solver runs: ``python <script> run <case>``. A case with "hang" in
#: its id sleeps, and one with "fail" ends without the closing line.
TOY_SCRIPT = """\
import json, os, pathlib, sys, time
verb, job = sys.argv[1:3]
here = pathlib.Path.cwd()
assert verb == "run" and (here / f"{job}.toy").is_file()
if "hang" in job:
    time.sleep(60)
print("TOY 1.0, attempt", os.environ["TOY_ATTEMPT"])
(here / f"{job}.raw").write_text(json.dumps({"time": [0.0, 1.0], "shift": 0.5}))
if "fail" not in job:
    print("TOY FINISHED")
"""


@dataclass(frozen=True)
class ToyRunner:
    cleanup_commands: tuple[tuple[str, ...], ...] = ()
    default_executable: str = "toysolver"

    def deck_filename(self, case_id: str) -> str:
        return f"{case_id}.toy"

    def validate_case_id(self, case_id: str) -> str | None:
        return f"{case_id!r}: too long for a toy" if len(case_id) > 30 else None

    def validate_work_dir(self, path: Path) -> str | None:
        return None

    def resolve_executable(self, executable: str) -> str | None:
        return shutil.which(executable)

    def build_run_command(
        self, executable, case_dir, case_id, *, solver_args=(), attempt=1
    ) -> LaunchSpec:
        return LaunchSpec(
            command=(executable, *solver_args, "run", case_id),
            cwd=case_dir,
            env=(("TOY_ATTEMPT", str(attempt)),),
            cleanup_commands=self.cleanup_commands,
        )

    def build_terminate_command(
        self, executable, case_dir, case_id, *, launched=None
    ) -> tuple[LaunchSpec, ...]:
        return ()

    def is_stand_in_command(self, command) -> bool:
        return len(command) > 1 and command[1] != "run"


class ToyEvidenceReader:
    """The run's end, from what the solver printed."""

    def read_run_evidence(
        self, case_dir, *, source_units, include_ledger=True, archived=False
    ) -> RunEvidence:
        text = (case_dir / "runner.log").read_text(encoding="utf-8")
        ended = "normal" if "TOY FINISHED" in text else "error"
        return RunEvidence(
            termination=(TerminationRecord(status=ended),),
            identity=SolverIdentity(name="toysolver", version="1.0"),
        )


class ToyConverter:
    """One quad that the raw file shifts along x."""

    def is_convertible(self, case_dir, case_id=None) -> bool:
        return (case_dir / f"{case_id or case_dir.name}.raw").is_file()

    def convert_to_case(
        self,
        case_dir,
        *,
        source_units,
        dimension,
        case_id,
        dataset_id=None,
        generation_date="unknown",
    ) -> Case:
        raw = json.loads((case_dir / f"{case_id}.raw").read_text(encoding="utf-8"))
        square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        frames = len(raw["time"])
        moved = np.zeros((frames, 4, 2), np.float32)
        moved[1:, :, 0] = raw["shift"]
        return Case(
            metadata=Metadata(
                case_id=case_id,
                dimension=dimension,
                source_units=source_units,
                dataset_id=dataset_id,
            ),
            nodes=Nodes(coords=square, node_id=np.arange(1, 5)),
            elements={
                "solid": ElementBlock(
                    connectivity=np.array([[0, 1, 2, 3]]),
                    element_id=np.array([1]),
                    part_id=np.array([1]),
                )
            },
            materials=[Material(material_id=1, source_model="toy", source_params={})],
            response=Response(
                time=np.array(raw["time"]),
                node={"displacement": moved},
                element={},
                globals_={},
            ),
        )


class ToyArchiver:
    """Keeps the raw file, and gives it up only to a conversion receipt."""

    retained_artifact_label = "raw file"

    def archive_artifacts(self, case_dir, case_id) -> ArchivePlan:
        return ArchivePlan(
            run_files=tuple(p for p in [case_dir / "runner.log"] if p.is_file()),
            retained_files=(case_dir / f"{case_id}.raw",),
        )

    def redact_for_archive(self, path) -> bytes | None:
        return None

    def vouch_for_prune(
        self, sweep, case_id, artifacts, *, solver_status, allow_experimental=False
    ) -> str | None:
        if solver_status == "experimental" and not allow_experimental:
            return "the solver is experimental (ADR-0079)"
        receipt = json.loads((sweep / case_id / "convert_receipt.json").read_text())
        for path in artifacts:
            found = hashlib.sha256(path.read_bytes()).hexdigest()
            if receipt["source_hashes"].get(path.name) != found:
                return f"{path.name}: not the file that was converted"
        return None


@dataclass(frozen=True)
class ToyChecker:
    """A conformance check that returns ``result`` for whatever run it is given."""

    result: ConformanceProbeResult = ConformanceProbeResult(
        "assessed", terms=("total",), identity_residual=0.0
    )
    needs_separate_deck: bool = False

    def prepare_conformance_deck(self, deck_text: str) -> str:
        return deck_text

    def check_conformance(self, case_dir, *, source_units) -> ConformanceProbeResult:
        return self.result


#: Experimental, with every capability the stages need and no exporter.
TOY = Solver(
    name="toysolver",
    display_name="Toy",
    deck_extension=".toy",
    evidence_reader=ToyEvidenceReader(),
    converter=ToyConverter(),
    runner=ToyRunner(),
    conformance=ToyChecker(),
    archiver=ToyArchiver(),
)
TOY_ADMITTED = replace(TOY, status="admitted")


def write_toy_script(folder: Path) -> str:
    """The toy solver's script, as the one argument ``--solver-args`` takes."""
    path = folder / "toy_solver.py"
    path.write_text(TOY_SCRIPT, encoding="utf-8")
    return str(path)


def write_toy_case(
    sweep: Path, case_id: str, *, split: str = "train", solver: Solver = TOY
) -> Path:
    """One case as ``generate`` leaves it, without a definition behind it."""
    folder = sweep / case_id
    folder.mkdir(parents=True)
    deck = f"toy deck of {case_id}\n"
    (folder / solver.deck_filename(case_id)).write_bytes(deck.encode())
    record = {
        "format": "structbench-provenance/4",
        "solver": solver.name,
        "solver_status": solver.status,
        "dimension": 2,
        "split": split,
        "units": "t-mm-s",
        "deck_sha256": hashlib.sha256(deck.encode()).hexdigest(),
    }
    (folder / "provenance.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


#: The executable that takes a script as its first argument.
PYTHON = sys.executable
