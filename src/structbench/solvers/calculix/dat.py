"""Element results and the wall force from a CalculiX ``.dat`` file."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from structbench.core.io._common import reorder_voigt_xz_yz

_HEADER = re.compile(r" *(\S.*?) ?for ((?:slave )?set .+) and time +(\S+)\s*")
_STRESS = "stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz)"
_STRAIN = "equivalent plastic strain (elem, integ.pnt.,pe)"
_FORCE = "total force (fx,fy,fz)"
_CONTACT = "statistics"
_CONTACT_FORCE = "total surface force (fx,fy,fz)"
#: Columns of the per-point buffer each element block fills.
_COLUMNS = {_STRESS: slice(0, 6), _STRAIN: slice(6, 7)}


#: The element-set totals of ``ELSE`` and ``ELKE``, by ledger term.
_ENERGY = {"total internal energy": "internal", "total kinetic energy": "kinetic"}


def read_energy_totals(path: Path) -> dict[str, NDArray[np.float64]]:
    """The energies ``*EL PRINT, TOTALS=ONLY`` printed, one value per frame.

    Keyed by ledger term, for the wedge and in the file's units. A term the deck
    did not ask for is absent. The solver sums these over the elements, apart from
    the ledger it writes to its log.
    """
    totals: dict[str, list[float]] = {}
    term: str | None = None
    with path.open(encoding="ascii", errors="replace") as lines:
        for line in lines:
            if line.startswith(" total "):
                found = _HEADER.fullmatch(line)
                term = _ENERGY.get(found[1]) if found else None
            elif term is not None and line.strip():
                totals.setdefault(term, []).append(float(line))
                term = None
    return {name: np.array(values) for name, values in totals.items()}


@dataclass(frozen=True, eq=False)
class PrintedResults:
    """What the ``.dat`` file holds of the specimen, in the file's units.

    ``stress`` is ``(n_frames, n_elem, 6)`` in ``xx yy zz xy yz zx`` order and
    ``plastic_strain`` ``(n_frames, n_elem)``, both averaged over integration
    points; ``reaction`` is ``(n_frames, 3)``.
    """

    time: NDArray[np.float64]
    stress: NDArray[np.float64]
    plastic_strain: NDArray[np.float64]
    reaction: NDArray[np.float64]


def read_dat(
    path: Path,
    element_id: NDArray[np.int64],
    points: NDArray[np.int64],
    reaction: str,
) -> PrintedResults:
    """Stream the results of ``element_id``, each with ``points`` points.

    Frames are told apart by the time in each block's header: the increment
    counter prints as ``*****`` once it passes its field width. ``reaction``
    names the force block, for example ``"set WALL_NODES"``.

    Raises
    ------
    ValueError
        If the file is cut off, a value is missing or not finite, or time runs
        backwards.
    """
    position = {int(label): row for row, label in enumerate(element_id)}
    n_points = int(points.max())
    used = np.arange(n_points) < points[:, None]
    buffer = np.empty((len(position), n_points, 7))
    force = np.empty(3)
    times: list[float] = []
    means: list[NDArray[np.float64]] = []
    forces: list[NDArray[np.float64]] = []

    def close_frame() -> None:
        if not (np.isfinite(buffer[used]).all() and np.isfinite(force).all()):
            raise ValueError(
                f"{path.name}: missing or non-finite value at time {times[-1]:g}"
            )
        total = np.where(used[..., None], buffer, 0.0).sum(axis=1)
        means.append(total / points[:, None])
        forces.append(force.copy())

    block: str | None = None
    line = ""
    with path.open(encoding="ascii", errors="replace") as lines:
        for line in lines:
            words = line.split()
            if not words:
                continue
            if found := _HEADER.fullmatch(line) if " time " in line else None:
                kind, target, stamp = found.groups()
                block = kind
                if kind in (_FORCE, _CONTACT) and target != reaction:
                    block = None
                time = float(stamp)
                if not times or time != times[-1]:
                    if times:
                        close_frame()
                        if not time > times[-1]:
                            raise ValueError(f"{path.name}: time runs backwards")
                    times.append(time)
                    buffer.fill(np.nan)
                    force.fill(np.nan)
            elif block in _COLUMNS:
                if words[0] == "INCREMENT":
                    block = None
                    continue
                columns = _COLUMNS[block]
                if len(words) != 2 + columns.stop - columns.start:
                    raise ValueError(f"{path.name}: unreadable row {line.rstrip()!r}")
                row = position.get(int(words[0]))
                if row is not None:
                    values = [float(word) for word in words[2:]]
                    buffer[row, int(words[1]) - 1, columns] = values
            elif block == _CONTACT and _CONTACT_FORCE in line:
                block = _CONTACT_FORCE
            elif block in (_FORCE, _CONTACT_FORCE):
                if len(words) != (3 if block == _FORCE else 6):
                    raise ValueError(f"{path.name}: unreadable row {line.rstrip()!r}")
                force[:] = [float(word) for word in words[:3]]
                block = None
    if not times or not line.endswith("\n"):
        raise ValueError(f"{path.name}: empty or cut off")
    close_frame()
    mean = np.stack(means)
    return PrintedResults(
        time=np.array(times),
        stress=reorder_voigt_xz_yz(mean[..., :6]),
        plastic_strain=mean[..., 6],
        reaction=np.stack(forces),
    )
