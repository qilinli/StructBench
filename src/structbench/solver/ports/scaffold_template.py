"""ScaffoldTemplate port."""

from __future__ import annotations

from typing import Protocol


class ScaffoldTemplate(Protocol):
    """Optional starter definition for ``structbench-datagen new``."""

    @property
    def example_name(self) -> str: ...

    @property
    def files(self) -> tuple[str, ...]: ...