#!/usr/bin/env python3
"""Plastic strain in the impact-face element row, ring by ring on the 12x96 grid, at 150 m/s.

One element-average number per ring for OpenCourant 2D, every scored OpenCourant 3D run and CalculiX C3.
Reads only; run score_matrix.py first. Writes face_strain_compare.json in
SOLVER_RUNS_DIR. CALCULIX_RUNS_DIR is the folder that holds the CalculiX C3 run with its job.dat.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import os
from pathlib import Path

import numpy as np

HERE = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()

import score_track_c as sc  # noqa: E402

CALCULIX = Path(os.environ.get("CALCULIX_RUNS_DIR", HERE)) / "C3_copper_3d2deg_12x96x1"
RING_VOLUME = (np.arange(12) + 1) ** 2 - np.arange(12) ** 2


def opencourant_2d() -> np.ndarray:
    v = sc.parse_vtk(sc.BASE / "C1_copper_2d_12x96_dt05" / "fields" / "RODA400.vtk")
    ids = v["cell_data"]["ELEMENT_ID"]
    peeq = np.empty(12 * 96)
    peeq[ids[ids > 0] - 1] = v["cell_data"]["2DELEM_Plastic_Strain"][ids > 0]
    return peeq.reshape(96, 12)[0]


def calculix_c3() -> tuple[np.ndarray, float]:
    """Face-row element means and the largest integration-point value, from the last PEEQ block."""
    block: list[list[float]] = []
    reading = False
    with (CALCULIX / "logs" / "job.dat").open() as f:
        for line in f:
            if "and time" in line:
                reading = line.startswith(" equivalent plastic strain")
                if reading:
                    block = []
            elif reading and line.strip():
                block.append([float(x) for x in line.split()])
    data = np.array(block)

    nodes: dict[int, list[float]] = {}
    elements: dict[int, list[int]] = {}
    target = None
    for line in (CALCULIX / "input" / "job.inp").read_text().splitlines():
        if line.startswith("**"):
            continue
        if line.startswith("*"):
            card = line.upper().split(",")[0].strip()
            target = {"*NODE": nodes, "*ELEMENT": elements}.get(card)
        elif target is nodes and target is not None:
            v = line.replace(",", " ").split()
            nodes[int(v[0])] = [float(x) for x in v[1:4]]
        elif target is elements and target is not None:
            v = line.replace(",", " ").split()
            elements[int(v[0])] = [int(x) for x in v[1:]]
    row = np.full(12, np.nan)
    for e in np.unique(data[:, 0]).astype(int):
        x, y, z = np.mean([nodes[n] for n in elements[e]], axis=0)
        if z < 40 / 96:
            row[min(int(np.hypot(x, y) / (5 / 12)), 11)] = data[data[:, 0] == e, 2].mean()
    if np.isnan(row).any():
        raise ValueError("CalculiX face row is incomplete")
    return row, float(data[:, 2].max())


def main() -> None:
    ccx, ccx_ip_peak = calculix_c3()
    rows = {"OpenCourant 2D C1 12x96": opencourant_2d(), "CalculiX C3 12x96": ccx}
    for p in sorted(HERE.glob("*/summary.json")):
        s = json.loads(p.read_text())
        if s.get("case") == "copper" and s["v0_m_s"] == 150.0:
            rows[f"{s['run_id']} (Icpre={s['icpre']})"] = np.array(s["face_level_plastic_strain_on_12x96"])
    out = {k: {"rings": [round(float(x), 4) for x in v], "volume_mean": float((v * RING_VOLUME).sum() / 144)}
           for k, v in rows.items()}
    out["CalculiX C3 12x96"]["integration_point_peak"] = ccx_ip_peak
    (HERE / "face_strain_compare.json").write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out.items():
        print(f"{k:58s} mean={v['volume_mean']:.3f}  " + " ".join(f"{x:.3f}" for x in v["rings"]))
    print(f"CalculiX largest integration-point value {ccx_ip_peak:.3f}")


if __name__ == "__main__":
    main()
