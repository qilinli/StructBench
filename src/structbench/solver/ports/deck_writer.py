"""DeckWriter port."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol


class DeckWriter(Protocol):
    """Writes the native deck the solver will read."""

    def write_deck(
        self,
        params: Mapping[str, object],
        variant: str | None = None,
    ) -> str: ...