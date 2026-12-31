"""The OpenCourant runs the solver's tests share, as flat case folders.

All three are real output of OpenCourant ``cb760c206e34``: a 4x32 copper rod at
150 m/s as a two-degree wedge, in g, mm and ms. Each folder is named after its case.

``tied_wedge``
    Ended normally. ``T01`` and ``A001`` to ``A005`` hold t = 0 and four intervals
    of 2**-10 ms, at a fixed step of 2**-20 ms.
``truncated_crash``
    An earlier run of that rod, started on the wall and not 1 um above it. ``T01`` is
    cut inside its fourth sample and ``runner.log`` inside a line, as a killed run
    leaves them. It has no listing or animation.
``error_termination``
    The part names a material the deck lacks. The starter stops with three errors
    and the engine never starts.

The container's host name is replaced in the listings. Nothing else is edited.
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "opencourant"
UNITS = "g-mm-ms"


def unpack_fixture(name: str, tmp_path: Path) -> Path:
    """Copy a run to ``tmp_path / name``, with its gzipped files expanded."""
    target = tmp_path / name
    target.mkdir()
    for source in (FIXTURES / name).iterdir():
        if source.suffix == ".gz":
            (target / source.stem).write_bytes(gzip.decompress(source.read_bytes()))
        else:
            shutil.copy(source, target)
    return target
