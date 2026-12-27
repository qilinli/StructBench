"""What a sweep's own records say of its solver, its decks and its dimension.

A sweep on disk may hold records of several ages, and all of them are read:

- ``<sweep>/sweep.json`` (``structbench-sweep/1``) and case provenance in
  ``structbench-provenance/4`` name their solver;
- ``abaqus-provenance/1`` to ``/3``, and the provenance without a ``format``
  that preceded them, are Abaqus's and describe 2D models.

``generate`` writes the first kind. For an Abaqus sweep it repeats the deck's
hash as ``inp_sha256``, and ``run`` the version as ``abaqus_version``, so that a
StructBench older than 0.6 still reads the sweep.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from structbench.core import Solver, SolverRegistry

SWEEP_FILE = "sweep.json"
SWEEP_FORMAT = "structbench-sweep/1"
PROVENANCE_FORMAT_V4 = "structbench-provenance/4"
_ABAQUS_FORMATS = tuple(f"abaqus-provenance/{n}" for n in (1, 2, 3))


def _load(path: Path) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(record, dict):
        raise ValueError(f"{path}: not a JSON object")
    return record


def _recorded_solver(path: Path) -> str:
    """The solver id one ``sweep.json`` or ``provenance.json`` establishes."""
    record = _load(path)
    written_as, named = record.get("format"), record.get("solver")
    if path.name == SWEEP_FILE:
        readable = written_as == SWEEP_FORMAT
    else:
        readable = written_as == PROVENANCE_FORMAT_V4
        deck = path.parent / f"{path.parent.name}.inp"
        abaquss = written_as in _ABAQUS_FORMATS or (
            written_as is None and deck.is_file()
        )
        if abaquss and named in (None, "abaqus"):
            return "abaqus"
    if not readable or not isinstance(named, str):
        raise ValueError(
            f"{path}: names no solver this version can read "
            f"(format {written_as!r}, solver {named!r})"
        )
    return named


def resolve_sweep_solver(
    sweep: Path, *, registry: SolverRegistry, solver_override: str | None = None
) -> Solver:
    """The one solver that ``sweep``'s records, and the caller, agree on.

    Parameters
    ----------
    sweep : Path
        The sweep folder; every ``*/provenance.json`` in it is read.
    registry : SolverRegistry
        The solvers a record may name, by canonical id.
    solver_override : str, optional
        The id the caller asks for. It decides for a sweep with no records
        and must agree with the records of any other.

    Raises
    ------
    ValueError
        When a record cannot be attributed, the records or the override
        disagree, nothing names a solver, or the one named is not registered.
    """
    sources: dict[str, str] = {}  # solver id -> the first source that names it
    if solver_override is not None:
        sources[solver_override] = "the solver asked for"
    for path in (*sweep.glob(SWEEP_FILE), *sorted(sweep.glob("*/provenance.json"))):
        sources.setdefault(_recorded_solver(path), path.relative_to(sweep).as_posix())
    if not sources:
        raise ValueError(f"{sweep}: no record names a solver; say which one ran it")
    if len(sources) > 1:
        said = ", ".join(f"{name!r} ({where})" for name, where in sources.items())
        raise ValueError(f"{sweep}: more than one solver: {said}")
    (name,) = sources
    try:
        return registry.require(name)
    except KeyError as exc:
        raise ValueError(f"{sweep}: {exc.args[0]}") from exc


def check_sweep_solver(sweep_dir: Path, solver: Solver) -> None:
    """Raise ``ValueError`` when the sweep's records name a solver other than this."""
    resolve_sweep_solver(
        sweep_dir, registry=SolverRegistry([solver]), solver_override=solver.name
    )


def read_provenance_deck_sha256(provenance: Mapping[str, Any]) -> str | None:
    """The deck's sha256: ``deck_sha256``, or ``inp_sha256`` before format 4."""
    return provenance.get("deck_sha256") or provenance.get("inp_sha256")


def read_provenance_dimension(provenance: Mapping[str, Any]) -> int:
    """The model's dimension; 2 for a record older than format 4 that has none.

    Raises
    ------
    ValueError
        When the dimension is neither 2 nor 3, or a format 4 record omits it.
    """
    dimension = provenance.get("dimension")
    if dimension is None and provenance.get("format") != PROVENANCE_FORMAT_V4:
        return 2
    if type(dimension) is not int or dimension not in (2, 3):
        raise ValueError(f"provenance: dimension {dimension!r} is not 2 or 3")
    return dimension
