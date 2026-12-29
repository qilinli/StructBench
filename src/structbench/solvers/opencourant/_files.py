"""The names of an OpenCourant job's files, and the one deck text that makes both.

A job reads a starter file and an engine file. StructBench stores one deck per
case: the starter deck with the engine deck after its ``/END``, where the starter
stops reading. The launch writes the engine file from it.
"""

from __future__ import annotations

from pathlib import Path

LOG_NAME = "runner.log"
STARTER_SUFFIX = "_0000.rad"
ENGINE_SUFFIX = "_0001.rad"
#: What ``/BEGIN`` and ``/RUN`` name. OpenCourant names files after the starter file.
RUN_NAME = "STRUCTBENCH"
#: The line that starts the engine deck.
ENGINE_HEADER = "#RADIOSS ENGINE"


def job_root(case_dir: Path) -> str | None:
    """The job's name, from the one starter deck in ``case_dir``."""
    decks = sorted(case_dir.glob(f"*{STARTER_SUFFIX}"))
    return decks[0].name.removesuffix(STARTER_SUFFIX) if len(decks) == 1 else None


def starter_out_path(case_dir: Path, root: str) -> Path:
    """The starter's listing."""
    return case_dir / f"{root}_0000.out"


def engine_out_path(case_dir: Path, root: str) -> Path:
    """The engine's listing."""
    return case_dir / f"{root}_0001.out"


def history_path(case_dir: Path, root: str) -> Path:
    """The binary time history."""
    return case_dir / f"{root}T01"


def animation_paths(case_dir: Path, root: str) -> tuple[Path, ...]:
    """The animation files in the order they were written."""
    stem = f"{root}A"
    found = []
    for p in case_dir.iterdir():
        if not p.name.startswith(stem):
            continue
        suffix = p.name.removeprefix(stem)
        if suffix.isascii() and suffix.isdigit() and p.is_file() and not p.is_symlink():
            found.append(p)
    return tuple(sorted(found, key=lambda p: int(p.name.removeprefix(stem))))


def join_decks(starter: str, engine: str) -> str:
    """The deck text of a case: the starter deck, then the engine deck."""
    text = starter + engine
    if (
        not engine
        or not starter.endswith("/END\n")
        or split_deck(text) != (starter, engine)
    ):
        raise ValueError(f"expected a deck ending in /END and one {ENGINE_HEADER!r}")
    return text


def split_deck(deck_text: str) -> tuple[str, str]:
    """``(starter, engine)``. The engine is empty when the text holds none."""
    lines = deck_text.splitlines(keepends=True)
    at = [i for i, line in enumerate(lines) if line.startswith(ENGINE_HEADER)]
    if len(at) != 1:
        return deck_text, ""
    return "".join(lines[: at[0]]), "".join(lines[at[0] :])
