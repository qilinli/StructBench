"""ScaffoldTemplate: starter definition for ``structbench-datagen new``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpenCourantScaffoldTemplate:
    example_name: str = "opencourant_copper_rod"
    files: tuple[str, ...] = (
        "dataset.toml",
        "problem.py",
        "README.md",
        "DATA_CARD.md",
    )