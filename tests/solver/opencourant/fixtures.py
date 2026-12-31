"""The public copper-rod OpenCourant run shared by the adapter test.

Real output of OpenCourant ``cb760c206e34``: a 4×32 copper rod at 150 m/s as a
two-degree wedge, in g, mm and ms. ``T01`` and ``A001``–``A005`` cover t = 0 and
four intervals of 2**-10 ms at a fixed step of 2**-20 ms. The container's host
name is replaced in the listings; nothing else is edited.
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