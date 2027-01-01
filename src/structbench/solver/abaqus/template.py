"""ScaffoldTemplate: starter definition for ``structbench-datagen new``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AbaqusScaffoldTemplate:
    example_name: str = "abaqus_conformance"
    files: tuple[str, ...] = (
        "dataset.toml",
        "problem.py",
        "README.md",
        "DATA_CARD.md",
    )
