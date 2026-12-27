"""Fixtures of the data-generation tests; what they share is ``_datagen_fixtures``."""

from pathlib import Path

import pytest

pytest.importorskip("scipy")

from _datagen_fixtures import write_definition  # noqa: E402


@pytest.fixture
def definition_dir(tmp_path: Path) -> Path:
    return write_definition(tmp_path / "toy")
