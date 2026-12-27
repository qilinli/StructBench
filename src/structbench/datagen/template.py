"""Scaffold a dataset definition (``new``) and check one (``check``), ADR-0071.

``scaffold`` copies the shipped example and renames it; ``check_definition``
runs every contract check that needs no solver: the tables, the problem's
hooks, everything ``generate`` would refuse, a byte-stable deck (also in a
fresh interpreter with another hash seed, so a deck built from set or dict
order is caught), nesting mesh levels, and QoI names that match the
declaration. Problems come back as plain sentences, one per line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from structbench.core import (
    Case,
    ElementBlock,
    Metadata,
    Nodes,
    Response,
    Solver,
    SolverRegistry,
)
from structbench.datagen import card, generate
from structbench.datagen._wiring import default_registry
from structbench.datagen.definition import (
    Definition,
    DefinitionError,
    experimental_notice,
    load_definition,
    load_problem,
    require_datagen_solver,
)
from structbench.verification.dataset import declared_from_toml
from structbench.verification.quantities import CATALOGUE
from structbench.verification.temporal import response_until

EXAMPLES = resources.files("structbench.datagen.examples")

#: Run under another hash seed: prints the sha256 of one deck.
_FRESH_DECK = """\
import hashlib, json, sys
from pathlib import Path
from structbench.datagen.definition import load_problem
problem = load_problem(Path(sys.argv[1]))
variant = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
text = problem.input_deck(json.loads(sys.argv[2]), variant)
sys.stdout.write(hashlib.sha256(text.encode("utf-8")).hexdigest())
"""


def scaffold(target: Path, name: str, *, solver: Solver) -> list[Path]:
    """Write the solver's template into ``target`` (which must be empty or absent)."""
    if solver.template is None:
        raise DefinitionError(f"no template for solver {solver.name!r}")
    example = solver.template.example_name
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} is not empty")
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for filename in solver.template.files:
        if filename == card.CARD_FILE:
            # an empty card: the example's own is filled in for the example
            text = card.template_card(name)
        else:
            text = (EXAMPLES / example / filename).read_text(encoding="utf-8")
        text = text.replace(example, name).replace("\r\n", "\n")
        if filename == "README.md":
            body = text.split("\n", 2)[2]
            text = (
                f"# {name}\n\nStarted from the example definition; edit "
                "dataset.toml and problem.py, then run `structbench-datagen check`.\n\n"
            ) + body
        path = target / filename
        path.write_bytes(text.encode("utf-8"))
        written.append(path)
    return written


def mesh_nests(coarse: NDArray[np.float64], fine: NDArray[np.float64]) -> bool:
    """Every coarse node coincides with a fine node (to 1e-9 of the extent)."""
    from scipy.spatial import cKDTree

    scale = float(np.ptp(fine, axis=0).max()) or 1.0
    distance, _ = cKDTree(fine).query(coarse)
    return bool(distance.max() <= 1e-9 * scale)


def _synthetic_case(defn: Definition, grid: Any) -> Case:
    n, e = len(grid.node_labels), len(grid.element_labels)
    row_of = {int(label): row for row, label in enumerate(grid.node_labels)}
    connectivity = [[row_of[int(label)] for label in el] for el in grid.connectivity]
    return Case(
        metadata=Metadata(
            case_id="check", dimension=defn.dimension, source_units=defn.units
        ),
        nodes=Nodes(
            coords=np.asarray(grid.coords, float), node_id=np.asarray(grid.node_labels)
        ),
        elements={
            "solid": ElementBlock(
                connectivity=np.asarray(connectivity, np.int64),
                element_id=np.asarray(grid.element_labels),
                part_id=np.ones(e, np.int64),
            )
        },
        materials=[],
        response=Response(
            time=np.array([0.0, 1.0]),
            node={"displacement": np.zeros((2, n, defn.dimension), np.float32)},
            element={
                "solid": {"effective_plastic_strain": np.zeros((2, e), np.float32)}
            },
            globals_={},
        ),
    )


def deck_sha256_in_fresh_interpreter(
    dataset_dir: Path, params: dict[str, Any], variant: str | None = None
) -> str:
    """The deck's sha256 from a new interpreter whose hash seed differs from ours.

    Python randomises ``str`` hashes per process, so a deck that walks a set
    or an unordered dict is identical within one interpreter and different in
    the next; only a second process with another seed can show it.
    """
    seed = "2" if os.environ.get("PYTHONHASHSEED") == "1" else "1"
    command = [
        sys.executable,
        "-c",
        _FRESH_DECK,
        str(dataset_dir),
        json.dumps(params),
        json.dumps(variant),
    ]
    env = {**os.environ, "PYTHONHASHSEED": seed}
    proc = subprocess.run(command, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        detail = proc.stderr.strip().splitlines() or ["no output"]
        raise RuntimeError(detail[-1])
    return proc.stdout.strip()


def check_definition(dataset_dir: Path, *, registry: SolverRegistry) -> list[str]:
    """Every contract problem in plain words; an empty list means it passes."""
    try:
        defn = load_definition(dataset_dir, registry=registry)
        solver = require_datagen_solver(
            registry.require(defn.solver), "data generation"
        )
        problem = load_problem(dataset_dir)
    except DefinitionError as exc:
        return [str(exc)]
    try:
        specs = generate.plan_cases(defn, getattr(problem, "feasible", None))
        generate.check_case_ids((s.case_id for s in specs), solver)
    except (ValueError, KeyError) as exc:  # what generate would refuse
        return [str(exc.args[0] if exc.args else exc)]
    except Exception as exc:
        return [f"problem.feasible: raised {type(exc).__name__}: {exc}"]
    problems: list[str] = []
    # What verify would refuse after the runs are made (the same reader).
    try:
        declared_from_toml(defn.path)
    except ValueError as exc:
        problems.append(f"declaration: {exc}")
    pilots = {s.case_id for s in specs if s.split == defn.pilot.split}
    # An entry that names nothing is silently unused by the preflight: a
    # misspelt fine case never runs at the finest level, and a misspelt gap
    # accepts nothing.
    for fine in defn.pilot.fine_cases:
        if fine not in pilots:
            problems.append(
                f"pilot.fine_cases: {fine!r} is not a pilot case "
                f"(one of {', '.join(sorted(pilots))})"
            )
    rows = {q.name for q in CATALOGUE}
    for gap in defn.pilot.accepted_gaps:
        if gap not in rows:
            problems.append(
                f"pilot.accepted_gaps: {gap!r} is not a row of the verification "
                "catalogue (structbench.verification.quantities.CATALOGUE)"
            )
    for accepted in defn.pilot.accepted_increment:
        case_id = accepted.rpartition(".")[0]
        if case_id not in pilots:
            problems.append(
                f"pilot.accepted_increment: {accepted!r}: {case_id!r} is not a "
                f"pilot case (one of {', '.join(sorted(pilots))})"
            )
    base = next(dict(s.params) for s in specs if s.split == defn.pilot.split)
    key = defn.levels.refine_key

    params = {**base, key: defn.levels.production}
    try:
        first = problem.input_deck(dict(params), None)
        second = problem.input_deck(dict(params), None)
    except Exception as exc:  # a broken hook is a problem to report, not a crash
        return problems + [f"problem.input_deck: raised {type(exc).__name__}: {exc}"]
    if first != second:
        problems.append(
            "problem.input_deck: not byte-stable "
            "(two calls with the same parameters differ)"
        )
    else:
        try:
            fresh = deck_sha256_in_fresh_interpreter(dataset_dir, params)
        except RuntimeError as exc:
            return problems + [
                f"problem.input_deck: failed in a fresh interpreter: {exc}"
            ]
        if fresh != hashlib.sha256(first.encode("utf-8")).hexdigest():
            problems.append(
                "problem.input_deck: not byte-stable (a fresh interpreter with "
                "another hash seed gives a different deck: it depends on set or "
                "dict order)"
            )

    # Each level against the next finer: nesting is transitive, so the chain
    # puts every coarser level inside the finest, which converge compares with.
    grids: dict[str, Any] = {}
    coarser: tuple[str, NDArray[np.float64]] | None = None
    for level in defn.levels.pilot:
        try:
            grids[level] = problem.mesh({**base, key: level})
            coords = np.asarray(grids[level].coords, float)
        except Exception as exc:
            return problems + [f"problem.mesh: raised {type(exc).__name__}: {exc}"]
        if coords.ndim != 2 or coords.shape[1] != defn.dimension:
            return problems + [
                f"problem.mesh: coords of shape {coords.shape} for a definition of "
                f"dimension {defn.dimension}"
            ]
        if coarser is not None and not mesh_nests(coarser[1], coords):
            problems.append(
                f"problem.mesh: level {level} does not nest level {coarser[0]}"
            )
        coarser = (level, coords)

    try:
        synthetic = _synthetic_case(defn, grids[defn.levels.production])
    except (KeyError, ValueError) as exc:
        return problems + [
            f"problem.mesh: not a mesh of its own nodes: {type(exc).__name__}: {exc}"
        ]
    try:
        out = problem.qoi(synthetic)
    except Exception as exc:
        return problems + [f"problem.qoi: raised {type(exc).__name__}: {exc}"]
    # By name, in any order: every reader looks a quantity up by its name.
    if set(out) != set(defn.qoi.names):
        problems.append(
            f"problem.qoi: returns {sorted(out)} but qoi.names declares "
            f"{sorted(defn.qoi.names)}"
        )
    try:
        problem.qoi(response_until(synthetic, 0))
    except Exception as exc:
        problems.append(
            f"problem.qoi: raised {type(exc).__name__}: {exc} on a one-frame "
            "trajectory (the preflight evaluates it frame by frame)"
        )
    # The preflight's case ids carry a suffix; the plain ids fitting the job-name
    # rule does not mean the suffixed ones do.
    from structbench.datagen import preflight  # at call time: it imports this module

    try:
        preflight.preflight_cases(defn, solver)
    except ValueError as exc:
        problems.append(f"preflight: {exc}")
    return problems


def main_new(
    argv: list[str] | None = None, *, registry: SolverRegistry | None = None
) -> int:
    parser = argparse.ArgumentParser(
        prog="structbench-datagen new", description=scaffold.__doc__
    )
    parser.add_argument("target", type=Path)
    parser.add_argument(
        "--solver", default="abaqus", metavar="ID", help="whose template (abaqus)"
    )
    args = parser.parse_args(argv)
    registry = default_registry() if registry is None else registry
    # Resolved first: "." and "sub/.." have no name of their own.
    target = args.target.resolve()
    try:
        solver = registry.require(args.solver)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2
    try:
        written = scaffold(target, target.name, solver=solver)
    except (FileExistsError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    print("next: edit dataset.toml and problem.py, then `structbench-datagen check`")
    return 0


def main_check(
    argv: list[str] | None = None, *, registry: SolverRegistry | None = None
) -> int:
    parser = argparse.ArgumentParser(
        prog="structbench-datagen check", description=check_definition.__doc__
    )
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args(argv)
    registry = default_registry() if registry is None else registry
    problems = check_definition(args.dataset, registry=registry)
    for line in problems:
        print(line)
    if problems:
        return 1
    defn = load_definition(args.dataset, registry=registry)
    notice = experimental_notice(registry.require(defn.solver))
    if notice:
        print(f"note: {notice}")
    print(
        f"ok: {defn.name}: {len(defn.splits)} splits, {len(defn.variables)} "
        f"variables, pilot {defn.pilot.split!r} at levels {list(defn.levels.pilot)}"
    )
    return 0
