#!/usr/bin/env python3
"""Reduce a CalculiX copper run's job.dat to history/history.csv.

The suite scores copper runs straight from the multi-hundred-MB job.dat and never
wrote a compact history. This reduces it to one line per printed frame, with the
same formulas as ccx_suite.score_gate2.

Usage: SOLVER_RUNS_DIR=<dir with run folders> copper_history.py <run_id> [...]

A cell is blank when the solver output does not hold a complete, finite value for it.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import ccx_suite as s
import numpy as np

HEADER = [
    "t",
    "ke",
    "ie",
    "con",
    "wext",
    "fwall",
    "length_all_nodes_mm",
    "length_axis_mm",
    "face_radius_mm",
    "max_peeq",
    "hoop_abs_max_mpa",
    "oop_shear_abs_max_mpa",
]
BLOCK = re.compile(r"^\s*(\w[\w ]*?)\s*\(.*for set (\S+) and time\s+(\S+)")
WANTED = {
    ("stresses", "ROD"),
    ("equivalent plastic strain", "ROD"),
    ("displacements", "ROD_NODES"),
    ("total force", "WALL_NODES"),
}


def frames(dat: Path) -> Iterator[tuple[float, dict[str, list[list[str]]]]]:
    """Yield (time, {quantity: rows}) while streaming the file."""
    t, frame, rows = None, {}, None
    with dat.open(errors="replace") as f:
        for line in f:
            m = BLOCK.match(line)
            if m:
                time = float(m.group(3))
                if t is not None and time != t:
                    yield t, frame
                    frame = {}
                t, rows = time, None
                if (m.group(1), m.group(2)) in WANTED:
                    rows = frame.setdefault(m.group(1), [])
            elif rows is not None and line.strip():
                rows.append(line.split())
    if t is not None:
        yield t, frame


def reduce_run(run_dir: Path) -> Path:
    meta = json.loads((run_dir / "input" / "meta.json").read_text())
    xyz = {int(k): np.array(v, float) for k, v in meta["nodes"].items()}
    axial = meta["axial_dof"] - 1
    is_2d = "elems" in meta
    if is_2d:
        n_ip = len(meta["elems"]) * meta["n_ip"]
    else:
        n_ip = (
            len(meta["elems_c3d8"]) * meta["n_ip_hex"]
            + len(meta["elems_c3d6"]) * meta["n_ip_wedge"]
        )
    axis = sorted(meta["axis"], key=lambda n: xyz[n][axial])

    stdout = (run_dir / "logs" / "job.stdout").read_text(errors="replace")
    energy = s.parse_stdout_energy(stdout)

    out = run_dir / "history" / "history.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, HEADER, restval="", lineterminator="\n")
        writer.writeheader()
        for t, frame in frames(run_dir / "logs" / "job.dat"):
            row: dict[str, float] = {"t": t}
            if energy["t"].size:
                j = int(np.argmin(np.abs(energy["t"] - t)))
                if abs(energy["t"][j] - t) < 0.01 * s.DT_OUT_G2:
                    for key in ("ke", "ie", "con", "wext"):
                        row[key] = float(energy[key][j])
            if frame.get("total force"):
                row["fwall"] = float(frame["total force"][0][axial])

            disp = {
                int(r[0]): np.array(r[1:4], float)
                for r in frame.get("displacements", [])
                if len(r) == 4
            }
            finite = all(np.isfinite(u).all() for u in disp.values())
            if finite and len(disp) == len(meta["rod_nodes"]):
                z = [xyz[n][axial] + disp[n][axial] for n in meta["rod_nodes"]]
                row["length_all_nodes_mm"] = max(z) - min(z)
                lo, hi = (xyz[n][axial] + disp[n][axial] for n in (axis[0], axis[-1]))
                row["length_axis_mm"] = hi - lo
                face = [xyz[n] + disp[n] for n in meta["face"]]
                row["face_radius_mm"] = max(
                    abs(p[0]) if is_2d else math.hypot(p[0], p[1]) for p in face
                )

            peeq = [float(r[2]) for r in frame.get("equivalent plastic strain", [])]
            if len(peeq) == n_ip:
                row["max_peeq"] = max(peeq)

            stress = frame.get("stresses", [])
            if len(stress) == n_ip and is_2d:
                voigt = np.array([r[2:8] for r in stress], float)
                row["hoop_abs_max_mpa"] = float(np.abs(voigt[:, 2]).max())
                row["oop_shear_abs_max_mpa"] = float(np.abs(voigt[:, 4:6]).max())
            elif len(stress) == n_ip and disp:
                ips = [
                    (int(r[0]), int(r[1]), [float(x) for x in r[2:8]]) for r in stress
                ]
                _, hoop, oop = s.project_wedge_stress_cyl(ips, meta, disp)
                row["hoop_abs_max_mpa"] = hoop
                row["oop_shear_abs_max_mpa"] = oop
            writer.writerow(
                {
                    k: v if k == "t" else f"{v:.9g}"
                    for k, v in row.items()
                    if math.isfinite(v)
                }
            )
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for run_id in sys.argv[1:]:
        print(reduce_run(s.ROOT / run_id), flush=True)
