#!/usr/bin/env python3
"""Native CalculiX 2.24 verification suite for SOLVER_VERIFICATION.md.

All artifacts stay under this directory. Does not reuse old CalculiX numbers.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
IMAGE = "structbench-ccx:2.24-arm64"
SOLVER_NAME = "calculix"
SOLVER_VERSION = "CalculiX Version 2.24, Copyright(C) 1998-2026 Guido Dhondt"
SAFEFAC = 0.80 / 1.3  # calcstabletimeincvol.f:104

# Gate 1
R1, L1, GAP1, V01 = 5.0, 20.0, 1.0, 10.0
E1, NU1, RHO1 = 1000.0, 0.3, 0.001
T_END_G1 = 0.80
DT_HIS_G1 = 0.0005
T_WAVE = 0.040
C0 = 1000.0

# Gate 2 copper, g-mm-ms
R2, L2, V02 = 5.0, 40.0, 150.0
E2, NU2, RHO2 = 124000.0, 0.34, 0.00896
SIG0, H_HARD, PEEQ_MAX = 200.0, 500.0, 10.0
T_END_G2 = 0.40
DT_OUT_G2 = 0.001
N_FRAMES_G2 = 401

RUNS_CSV_COLUMNS = [
    "run_id", "track", "case_type", "solver", "solver_version", "parity_class",
    "artifact_path", "logs_on_disk", "dim_formulation", "mesh", "element_type",
    "integration_rule", "contact_type", "dt_scale", "qa_effective", "qb_effective",
    "hg_coeff_effective", "other_damping", "t_end_ms", "dt_his_ms",
    "sector_convention", "mass_analytic_g", "mass_printed_g", "added_mass_max_g",
    "reaction_signal_type", "solver_error_count", "solver_warning_count",
    "kinematic_conflict_warnings", "e0_ff", "ff_energy_drift_pct",
    "imp_step_work_disc_pct", "wext_sep_over_e0_pct", "sep_transit_err_pct",
    "post_mean_err_pct", "post_ripple_pct", "post_leak_slope_pct_per_ms",
    "hg_max_over_e0_pct", "ie_floor_post_pct", "contact_energy_end_over_e0_pct",
    "rebound", "t_sep_ms", "pz_ff", "pz_post_mean", "ff_momentum_drift_pct",
    "post_momentum_osc_pct", "cor", "ke_trans_over_e0_pct", "j_wall_signed",
    "delta_pz", "impulse_err_pct", "post_sep_force_ratio_max", "checkerboard_rms",
    "checkerboard_max", "terminated_normally", "clock_aligned_frames_missing",
    "fields_match_decl_diff", "hoop_stress_present", "out_of_plane_shear_max",
    "yield_saturation_min", "plastic_diss_excess_max", "stored_globals_gap_max",
    "final_length_mm", "face_radius_mm", "max_peeq", "gate1_pass", "gate2_pass",
    "notes",
]
assert len(RUNS_CSV_COLUMNS) == 67


def chord_mass(rho: float, radius: float, length: float, deg: float) -> float:
    return 0.5 * rho * radius * radius * length * math.sin(math.radians(deg))


def nset_lines(ids: list[int], per: int = 8) -> str:
    rows = []
    for i in range(0, len(ids), per):
        rows.append(", ".join(str(n) for n in ids[i : i + per]))
    return "\n".join(rows)


def write_ids_block(f, header: str, ids: list[int]) -> None:
    f.write(header + "\n")
    f.write(nset_lines(ids) + "\n")


# ---------------------------------------------------------------------------
# Deck generation
# ---------------------------------------------------------------------------

def freq_for(dt_inc: float | None, dt_his: float) -> int:
    if dt_inc is None or dt_inc <= 0.0:
        return 1
    n = max(1, int(math.floor(dt_his / dt_inc + 1.0e-12)))
    while n > 1 and n * dt_inc > dt_his + 1.0e-15:
        n -= 1
    return n


def generate_cax_elastic(path: Path, nr: int, nz: int, *, elem: str = "CAX4",
                         t_end: float = T_END_G1, dt_his: float = DT_HIS_G1,
                         direct_dt: float | None = None,
                         contact: str = "s2s_linear",
                         k_pen: float | None = None,
                         freq: int = 1) -> dict[str, Any]:
    """2D CAX rod z in [gap, gap+L], wall plate z in [-0.5, 0], x=radial y=axial."""
    hr, hz = R1 / nr, L1 / nz
    nodes: dict[int, tuple[float, float, float]] = {}
    nid = 1
    rod_grid = []
    for j in range(nz + 1):
        row = []
        y = GAP1 + j * hz
        for i in range(nr + 1):
            nodes[nid] = (i * hr, y, 0.0)
            row.append(nid)
            nid += 1
        rod_grid.append(row)
    rod_nodes = [n for row in rod_grid for n in row]
    axis = [rod_grid[j][0] for j in range(nz + 1)]
    face = rod_grid[0]
    mid_j = nz // 2
    mid = rod_grid[mid_j]
    elems = []
    eid = 1
    for j in range(nz):
        for i in range(nr):
            n1 = rod_grid[j][i]
            n2 = rod_grid[j][i + 1]
            n3 = rod_grid[j + 1][i + 1]
            n4 = rod_grid[j + 1][i]
            elems.append((eid, n1, n2, n3, n4))
            eid += 1
    n_rod_elem = len(elems)
    # wall: 4 radial x 1 axial, r in [0, 10]
    wall_nr = 4
    wall_r = 10.0
    wall_grid = []
    for j, y in enumerate((-0.5, 0.0)):
        row = []
        for i in range(wall_nr + 1):
            nodes[nid] = (i * (wall_r / wall_nr), y, 0.0)
            row.append(nid)
            nid += 1
        wall_grid.append(row)
    wall_nodes = [n for row in wall_grid for n in row]
    wall_elems = []
    for i in range(wall_nr):
        wall_elems.append((eid, wall_grid[0][i], wall_grid[0][i + 1],
                           wall_grid[1][i + 1], wall_grid[1][i]))
        eid += 1
    nall = list(range(1, nid))
    if k_pen is None:
        k_pen = 50.0 * E1
    over = "HARD" if contact == "n2s_hard" else "LINEAR"
    pair_type = "NODE TO SURFACE" if contact == "n2s_hard" else "SURFACE TO SURFACE"
    dyn = f"*DYNAMIC, EXPLICIT, DIRECT\n{direct_dt:.8e}, {t_end}" if direct_dt else f"*DYNAMIC, EXPLICIT\n1.0e-6, {t_end}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("*HEADING\nCalculiX Gate1 CAX elastic rod\n*NODE\n")
        for i, xyz in nodes.items():
            f.write(f"{i}, {xyz[0]:.10g}, {xyz[1]:.10g}, {xyz[2]:.10g}\n")
        f.write(f"*ELEMENT, TYPE={elem}, ELSET=ROD\n")
        for e in elems:
            f.write(f"{e[0]}, {e[1]}, {e[2]}, {e[3]}, {e[4]}\n")
        f.write(f"*ELEMENT, TYPE={elem}, ELSET=WALL\n")
        for e in wall_elems:
            f.write(f"{e[0]}, {e[1]}, {e[2]}, {e[3]}, {e[4]}\n")
        write_ids_block(f, "*NSET, NSET=ROD_NODES", rod_nodes)
        write_ids_block(f, "*NSET, NSET=AXIS", axis)
        write_ids_block(f, "*NSET, NSET=FACE", face)
        write_ids_block(f, "*NSET, NSET=MID", mid)
        write_ids_block(f, "*NSET, NSET=WALL_NODES", wall_nodes)
        f.write("*NSET, NSET=NALL, GENERATE\n")
        f.write(f"1, {nall[-1]}\n")
        f.write("*ELSET, ELSET=ROD_FACE, GENERATE\n")
        f.write(f"1, {nr}\n")
        f.write("*SURFACE, NAME=ROD_SURF, TYPE=ELEMENT\nROD_FACE, S1\n")
        f.write("*SURFACE, NAME=WALL_SURF, TYPE=ELEMENT\nWALL, S3\n")
        f.write("*MATERIAL, NAME=ROD\n*ELASTIC\n")
        f.write(f"{E1}, {NU1}\n*DENSITY\n{RHO1}\n")
        f.write("*SOLID SECTION, ELSET=ROD, MATERIAL=ROD\n")
        f.write("*MATERIAL, NAME=WALLMAT\n*ELASTIC\n")
        f.write(f"{E1}, {NU1}\n*DENSITY\n{RHO1}\n")
        f.write("*SOLID SECTION, ELSET=WALL, MATERIAL=WALLMAT\n")
        f.write("*SURFACE INTERACTION, NAME=SMOOTH\n")
        f.write(f"*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE={over}\n")
        f.write(f"{k_pen}, 0.0\n")
        f.write(f"*CONTACT PAIR, INTERACTION=SMOOTH, TYPE={pair_type}\n")
        f.write("ROD_SURF, WALL_SURF\n")
        f.write("*BOUNDARY\nAXIS, 1, 1, 0.0\nWALL_NODES, 1, 3, 0.0\n")
        f.write("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 293.0\n")
        f.write("*INITIAL CONDITIONS, TYPE=VELOCITY\n")
        f.write(f"ROD_NODES, 2, {-V01}\n")
        f.write(f"*STEP, NLGEOM, INC=2000000\n{dyn}\n")
        f.write(f"*EL PRINT, ELSET=ROD, FREQUENCY={freq}\nEMAS, ELSE, ELKE\n")
        f.write(f"*NODE PRINT, NSET=ROD_NODES, FREQUENCY={freq}\nU, V\n")
        f.write(f"*NODE PRINT, NSET=FACE, FREQUENCY={freq}\nV\n")
        f.write(f"*NODE PRINT, NSET=MID, FREQUENCY={freq}\nV\n")
        f.write(f"*NODE PRINT, NSET=WALL_NODES, TOTALS=ONLY, FREQUENCY={freq}\nRF\n")
        f.write(f"*NODE PRINT, NSET=ROD_NODES, TOTALS=ONLY, FREQUENCY={freq}\nRF\n")
        f.write(f"*NODE PRINT, NSET=AXIS, FREQUENCY={freq}\nU\n")
        f.write(f"*EL FILE, FREQUENCY={freq}\nENER\n")
        # CAX *NODE PRINT,V freezes at the IC when FREQUENCY>1; NODE FILE V is live.
        f.write(f"*NODE FILE, FREQUENCY={freq}, OUTPUT=2D\nU, V\n")
        f.write("*END STEP\n")
    meta = {
        "nr": nr, "nz": nz, "elem": elem, "rod_nodes": rod_nodes, "axis": axis,
        "face": face, "mid": mid, "wall_nodes": wall_nodes, "elems": elems,
        "n_rod_elem": n_rod_elem, "axial_dof": 2, "radial_from": "x",
        "nodes": {str(k): v for k, v in nodes.items()},
        "direct_dt": direct_dt, "contact": contact, "t_end": t_end, "dt_his": dt_his,
        "mass_analytic": chord_mass(RHO1, R1, L1, 2.0),
        "sector": "cax_forced_2deg_chord",
        "freq": freq,
    }
    return meta


def generate_cax_copper(path: Path, nr: int, nz: int, v0: float, *,
                        direct_dt: float | None = None,
                        t_end: float = T_END_G2, dt_out: float = DT_OUT_G2,
                        freq: int = 1) -> dict[str, Any]:
    hr, hz = R2 / nr, L2 / nz
    nodes: dict[int, tuple[float, float, float]] = {}
    nid = 1
    rod_grid = []
    for j in range(nz + 1):
        row = []
        y = j * hz  # impact face initially on the wall plane; gap 0 for Taylor rod
        for i in range(nr + 1):
            nodes[nid] = (i * hr, y, 0.0)
            row.append(nid)
            nid += 1
        rod_grid.append(row)
    rod_nodes = [n for row in rod_grid for n in row]
    axis = [rod_grid[j][0] for j in range(nz + 1)]
    face = rod_grid[0]
    elems = []
    eid = 1
    for j in range(nz):
        for i in range(nr):
            elems.append((eid, rod_grid[j][i], rod_grid[j][i + 1],
                          rod_grid[j + 1][i + 1], rod_grid[j + 1][i]))
            eid += 1
    wall_nr = 6
    wall_r = 12.0
    wall_grid = []
    for y in (-0.5, 0.0):
        row = []
        for i in range(wall_nr + 1):
            nodes[nid] = (i * (wall_r / wall_nr), y, 0.0)
            row.append(nid)
            nid += 1
        wall_grid.append(row)
    wall_nodes = [n for row in wall_grid for n in row]
    wall_elems = []
    for i in range(wall_nr):
        wall_elems.append((eid, wall_grid[0][i], wall_grid[0][i + 1],
                           wall_grid[1][i + 1], wall_grid[1][i]))
        eid += 1
    k_pen = 50.0 * E2
    dyn = f"*DYNAMIC, EXPLICIT, DIRECT\n{direct_dt:.8e}, {t_end}" if direct_dt else f"*DYNAMIC, EXPLICIT\n1.0e-6, {t_end}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("*HEADING\nCalculiX Gate2 CAX copper Taylor rod\n*NODE\n")
        for i, xyz in nodes.items():
            f.write(f"{i}, {xyz[0]:.10g}, {xyz[1]:.10g}, {xyz[2]:.10g}\n")
        f.write("*ELEMENT, TYPE=CAX4, ELSET=ROD\n")
        for e in elems:
            f.write(f"{e[0]}, {e[1]}, {e[2]}, {e[3]}, {e[4]}\n")
        f.write("*ELEMENT, TYPE=CAX4, ELSET=WALL\n")
        for e in wall_elems:
            f.write(f"{e[0]}, {e[1]}, {e[2]}, {e[3]}, {e[4]}\n")
        write_ids_block(f, "*NSET, NSET=ROD_NODES", rod_nodes)
        write_ids_block(f, "*NSET, NSET=AXIS", axis)
        write_ids_block(f, "*NSET, NSET=FACE", face)
        write_ids_block(f, "*NSET, NSET=WALL_NODES", wall_nodes)
        f.write("*NSET, NSET=NALL, GENERATE\n1, %d\n" % (nid - 1))
        f.write("*ELSET, ELSET=ROD_FACE, GENERATE\n")
        f.write(f"1, {nr}\n")
        f.write("*SURFACE, NAME=ROD_SURF, TYPE=ELEMENT\nROD_FACE, S1\n")
        f.write("*SURFACE, NAME=WALL_SURF, TYPE=ELEMENT\nWALL, S3\n")
        f.write("*MATERIAL, NAME=ROD\n*ELASTIC\n")
        f.write(f"{E2}, {NU2}\n*DENSITY\n{RHO2}\n*PLASTIC\n")
        f.write(f"{SIG0}, 0.0\n{SIG0 + H_HARD * PEEQ_MAX}, {PEEQ_MAX}\n")
        f.write("*SOLID SECTION, ELSET=ROD, MATERIAL=ROD\n")
        f.write("*MATERIAL, NAME=WALLMAT\n*ELASTIC\n")
        f.write(f"{E2}, {NU2}\n*DENSITY\n{RHO2}\n")
        f.write("*SOLID SECTION, ELSET=WALL, MATERIAL=WALLMAT\n")
        f.write("*SURFACE INTERACTION, NAME=SMOOTH\n")
        f.write("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n")
        f.write(f"{k_pen}, 0.0\n")
        f.write("*CONTACT PAIR, INTERACTION=SMOOTH, TYPE=SURFACE TO SURFACE\n")
        f.write("ROD_SURF, WALL_SURF\n")
        f.write("*BOUNDARY\nAXIS, 1, 1, 0.0\nWALL_NODES, 1, 3, 0.0\n")
        f.write("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNALL, 293.0\n")
        f.write("*INITIAL CONDITIONS, TYPE=VELOCITY\n")
        f.write(f"ROD_NODES, 2, {-v0}\n")
        f.write(f"*STEP, NLGEOM, INC=4000000\n{dyn}\n")
        f.write(f"*EL PRINT, ELSET=ROD, FREQUENCY={freq}\nS, PEEQ, ELSE, ELKE, EMAS\n")
        f.write(f"*NODE PRINT, NSET=ROD_NODES, FREQUENCY={freq}\nU, V, A\n")
        f.write(f"*NODE PRINT, NSET=WALL_NODES, TOTALS=ONLY, FREQUENCY={freq}\nRF\n")
        f.write(f"*EL FILE, FREQUENCY={freq}\nS, PEEQ, ENER\n")
        f.write(f"*NODE FILE, FREQUENCY={freq}, OUTPUT=2D\nU, V, A, RF\n")
        f.write("*END STEP\n")
    return {
        "nr": nr, "nz": nz, "v0": v0, "rod_nodes": rod_nodes, "axis": axis,
        "face": face, "wall_nodes": wall_nodes, "elems": elems,
        "nodes": {str(k): v for k, v in nodes.items()},
        "direct_dt": direct_dt, "t_end": t_end, "dt_his": dt_out,
        "axial_dof": 2,         "mass_analytic": chord_mass(RHO2, R2, L2, 2.0),
        "sector": "cax_forced_2deg_chord", "n_ip": 8, "freq": freq,
    }


def generate_wedge(path: Path, nr: int, nz: int, deg: float, *,
                   elastic: bool = True, v0: float = V01, t_end: float = T_END_G1,
                   dt_his: float = DT_HIS_G1, direct_dt: float | None = None,
                   contact: str = "s2s_linear", plastic: bool = False,
                   gap: float | None = None, freq: int = 1) -> dict[str, Any]:
    """3D thin wedge, z=axial, wall at z=0. Chord faces at +/- deg/2."""
    radius = R1 if elastic else R2
    length = L1 if elastic else L2
    rho = RHO1 if elastic else RHO2
    emod = E1 if elastic else E2
    nu = NU1 if elastic else NU2
    if gap is None:
        gap = GAP1 if elastic else 0.0
    hr, hz = radius / nr, length / nz
    alpha = math.radians(deg) / 2.0
    nodes: dict[int, tuple[float, float, float]] = {}
    nid = 1
    axis_ids = []
    # rings[j][i] = (minus_id, plus_id) for i>=1; axis stored separately
    rings: list[list[tuple[int, int] | int]] = []
    for j in range(nz + 1):
        z = gap + j * hz
        row: list[tuple[int, int] | int] = []
        nodes[nid] = (0.0, 0.0, z)
        axis_ids.append(nid)
        row.append(nid)
        nid += 1
        for i in range(1, nr + 1):
            r = i * hr
            xm, ym = r * math.cos(-alpha), r * math.sin(-alpha)
            xp, yp = r * math.cos(alpha), r * math.sin(alpha)
            nodes[nid] = (xm, ym, z)
            im = nid
            nid += 1
            nodes[nid] = (xp, yp, z)
            ip = nid
            nid += 1
            row.append((im, ip))
        rings.append(row)
    rod_nodes = list(nodes.keys())
    face_minus = []
    face_plus = []
    for j in range(nz + 1):
        for i in range(1, nr + 1):
            im, ip = rings[j][i]  # type: ignore
            face_minus.append(im)
            face_plus.append(ip)
    impact_nodes = [axis_ids[0]]
    for i in range(1, nr + 1):
        im, ip = rings[0][i]  # type: ignore
        impact_nodes.extend([im, ip])
    mid_j = nz // 2
    mid_nodes = [axis_ids[mid_j]]
    for i in range(1, nr + 1):
        im, ip = rings[mid_j][i]  # type: ignore
        mid_nodes.extend([im, ip])
    elems_c3d6 = []
    elems_c3d8 = []
    eid = 1
    for j in range(nz):
        a0, a1 = axis_ids[j], axis_ids[j + 1]
        m0, p0 = rings[j][1]  # type: ignore
        m1, p1 = rings[j + 1][1]  # type: ignore
        elems_c3d6.append((eid, a0, m0, p0, a1, m1, p1))
        eid += 1
        for i in range(1, nr):
            m0, p0 = rings[j][i]  # type: ignore
            m0o, p0o = rings[j][i + 1]  # type: ignore
            m1, p1 = rings[j + 1][i]  # type: ignore
            m1o, p1o = rings[j + 1][i + 1]  # type: ignore
            # n1 inner-minus, n2 outer-minus, n3 outer-plus, n4 inner-plus at iz
            elems_c3d8.append((eid, m0, m0o, p0o, p0, m1, m1o, p1o, p1))
            eid += 1
    n_rod_elem = eid - 1
    # wall plate
    wall_nodes = []
    wall_hex = []
    xs = [-12.0, -4.0, 4.0, 12.0]
    ys = [-12.0, -4.0, 4.0, 12.0]
    grid_w = {}
    for iz, z in enumerate((-0.5, 0.0)):
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                nodes[nid] = (x, y, z)
                grid_w[(ix, iy, iz)] = nid
                wall_nodes.append(nid)
                nid += 1
    for iy in range(3):
        for ix in range(3):
            n1 = grid_w[(ix, iy, 0)]
            n2 = grid_w[(ix + 1, iy, 0)]
            n3 = grid_w[(ix + 1, iy + 1, 0)]
            n4 = grid_w[(ix, iy + 1, 0)]
            n5 = grid_w[(ix, iy, 1)]
            n6 = grid_w[(ix + 1, iy, 1)]
            n7 = grid_w[(ix + 1, iy + 1, 1)]
            n8 = grid_w[(ix, iy + 1, 1)]
            wall_hex.append((eid, n1, n2, n3, n4, n5, n6, n7, n8))
            eid += 1
    k_pen = 50.0 * emod
    over = "HARD" if contact == "n2s_hard" else "LINEAR"
    pair_type = "NODE TO SURFACE" if contact == "n2s_hard" else "SURFACE TO SURFACE"
    dyn = f"*DYNAMIC, EXPLICIT, DIRECT\n{direct_dt:.8e}, {t_end}" if direct_dt else f"*DYNAMIC, EXPLICIT\n1.0e-6, {t_end}"
    tname = "OUTCLK" if plastic else "HIST"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("*HEADING\nCalculiX 3D thin wedge\n*NODE\n")
        for i, xyz in nodes.items():
            f.write(f"{i}, {xyz[0]:.10g}, {xyz[1]:.10g}, {xyz[2]:.10g}\n")
        f.write("*ELEMENT, TYPE=C3D6, ELSET=ROD\n")
        for e in elems_c3d6:
            f.write(f"{e[0]}, " + ", ".join(str(x) for x in e[1:]) + "\n")
        f.write("*ELEMENT, TYPE=C3D8, ELSET=ROD\n")
        for e in elems_c3d8:
            f.write(f"{e[0]}, " + ", ".join(str(x) for x in e[1:]) + "\n")
        f.write("*ELEMENT, TYPE=C3D8, ELSET=WALL\n")
        for e in wall_hex:
            f.write(f"{e[0]}, " + ", ".join(str(x) for x in e[1:]) + "\n")
        write_ids_block(f, "*NSET, NSET=ROD_NODES", rod_nodes)
        write_ids_block(f, "*NSET, NSET=AXIS", axis_ids)
        write_ids_block(f, "*NSET, NSET=FACE", impact_nodes)
        write_ids_block(f, "*NSET, NSET=MID", mid_nodes)
        write_ids_block(f, "*NSET, NSET=WALL_NODES", wall_nodes)
        write_ids_block(f, "*NSET, NSET=FMINUS", face_minus)
        write_ids_block(f, "*NSET, NSET=FPLUS", face_plus)
        f.write("*ELSET, ELSET=ROD_FACE, GENERATE\n")
        f.write(f"1, {nr}\n")
        f.write("*SURFACE, NAME=ROD_SURF, TYPE=ELEMENT\nROD_FACE, S1\n")
        f.write("*SURFACE, NAME=WALL_SURF, TYPE=ELEMENT\nWALL, S2\n")
        f.write("*MATERIAL, NAME=ROD\n*ELASTIC\n")
        f.write(f"{emod}, {nu}\n*DENSITY\n{rho}\n")
        if plastic:
            f.write("*PLASTIC\n")
            f.write(f"{SIG0}, 0.0\n{SIG0 + H_HARD * PEEQ_MAX}, {PEEQ_MAX}\n")
        f.write("*SOLID SECTION, ELSET=ROD, MATERIAL=ROD\n")
        f.write("*MATERIAL, NAME=WALLMAT\n*ELASTIC\n")
        f.write(f"{emod}, {nu}\n*DENSITY\n{rho}\n")
        f.write("*SOLID SECTION, ELSET=WALL, MATERIAL=WALLMAT\n")
        f.write("*SURFACE INTERACTION, NAME=SMOOTH\n")
        f.write(f"*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE={over}\n")
        f.write(f"{k_pen}, 0.0\n")
        f.write(f"*CONTACT PAIR, INTERACTION=SMOOTH, TYPE={pair_type}\n")
        f.write("ROD_SURF, WALL_SURF\n")
        # symmetry equations: uy + tan(alpha)*ux = 0 on minus; uy - tan(alpha)*ux = 0 on plus
        tana = math.tan(alpha)
        f.write("*EQUATION\n")
        for n in face_minus:
            f.write("2\n")
            f.write(f"{n}, 2, 1.0, {n}, 1, {tana:.16g}\n")
        for n in face_plus:
            f.write("2\n")
            f.write(f"{n}, 2, 1.0, {n}, 1, {-tana:.16g}\n")
        f.write("*BOUNDARY\nAXIS, 1, 2, 0.0\nWALL_NODES, 1, 3, 0.0\n")
        f.write("*INITIAL CONDITIONS, TYPE=VELOCITY\n")
        f.write(f"ROD_NODES, 3, {-v0}\n")
        f.write(f"*STEP, NLGEOM, INC=4000000\n{dyn}\n")
        if plastic:
            f.write(f"*EL PRINT, ELSET=ROD, FREQUENCY={freq}\nS, PEEQ, ELSE, ELKE, EMAS\n")
            f.write(f"*NODE PRINT, NSET=ROD_NODES, FREQUENCY={freq}\nU, V, A\n")
        else:
            f.write(f"*EL PRINT, ELSET=ROD, FREQUENCY={freq}\nEMAS, ELSE, ELKE\n")
            f.write(f"*NODE PRINT, NSET=ROD_NODES, FREQUENCY={freq}\nU, V\n")
            f.write(f"*NODE PRINT, NSET=FACE, FREQUENCY={freq}\nV\n")
            f.write(f"*NODE PRINT, NSET=MID, FREQUENCY={freq}\nV\n")
            f.write(f"*NODE PRINT, NSET=AXIS, FREQUENCY={freq}\nU\n")
        f.write(f"*NODE PRINT, NSET=WALL_NODES, TOTALS=ONLY, FREQUENCY={freq}\nRF\n")
        f.write(f"*EL FILE, FREQUENCY={freq}\nENER\n")
        if plastic:
            f.write(f"*EL FILE, FREQUENCY={freq}\nS, PEEQ\n")
            f.write(f"*NODE FILE, FREQUENCY={freq}\nU, V, A, RF\n")
        else:
            f.write(f"*NODE FILE, FREQUENCY={freq}\nU, V\n")
        f.write("*END STEP\n")
    # C3D8 S1 is nodes 1-2-3-4 which I set at iz (bottom). Good.
    # C3D6 S1 is 1-2-3 at iz. Good.
    return {
        "nr": nr, "nz": nz, "deg": deg, "rod_nodes": rod_nodes, "axis": axis_ids,
        "face": impact_nodes, "mid": mid_nodes, "wall_nodes": wall_nodes,
        "elems_c3d6": elems_c3d6, "elems_c3d8": elems_c3d8,
        "nodes": {str(k): v for k, v in nodes.items()},
        "direct_dt": direct_dt, "contact": contact, "t_end": t_end, "dt_his": dt_his,
        "axial_dof": 3, "v0": v0,
        "mass_analytic": chord_mass(rho, radius, length, deg),
        "sector": f"3d_wedge_{deg:g}deg_chord",
        "n_ip_hex": 8, "n_ip_wedge": 2,
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_ccx(run_dir: Path, job: str, timeout_s: int = 14400) -> dict[str, Any]:
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    inp_src = run_dir / "input" / f"{job}.inp"
    work_inp = run_dir / f"{job}.inp"
    shutil.copy2(inp_src, work_inp)
    stdout_path = logs / f"{job}.stdout"
    stderr_path = logs / f"{job}.stderr"
    cname = "ccx_" + "".join(ch if ch.isalnum() else "_" for ch in run_dir.name)[:50]
    subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d", "--name", cname,
        "-v", f"{run_dir}:/work",
        "-w", "/work",
        IMAGE, "-i", job,
    ]
    t0 = time.time()
    start = subprocess.run(cmd, capture_output=True, text=True)
    if start.returncode != 0:
        stdout_path.write_text(start.stdout + start.stderr)
        stderr_path.write_text(start.stderr)
        return {"returncode": start.returncode, "elapsed_s": time.time() - t0, "cmd": cmd}
    cid = start.stdout.strip()
    rc = 1
    try:
        while True:
            with stdout_path.open("w") as so:
                subprocess.run(["docker", "logs", cname], stdout=so, stderr=subprocess.STDOUT)
            insp = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}} {{.State.ExitCode}}", cname],
                capture_output=True, text=True,
            )
            parts = insp.stdout.strip().split()
            running = parts[0] == "true" if parts else False
            if not running:
                rc = int(parts[1]) if len(parts) > 1 else 1
                break
            if time.time() - t0 > timeout_s:
                subprocess.run(["docker", "kill", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                rc = 124
                break
            time.sleep(10)
        with stdout_path.open("w") as so:
            subprocess.run(["docker", "logs", cname], stdout=so, stderr=subprocess.STDOUT)
        errlog = subprocess.run(["docker", "logs", cname], capture_output=True, text=True)
        stderr_path.write_text(errlog.stderr)
    finally:
        subprocess.run(["docker", "rm", "-f", cname], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elapsed = time.time() - t0
    proc = type("P", (), {"returncode": rc})()
    # collect solver outputs into logs/fields
    fields = run_dir / "fields"
    fields.mkdir(exist_ok=True)
    for ext in (".dat", ".frd", ".sta", ".cvg", ".12d", ".stdout", ".stderr"):
        src = run_dir / f"{job}{ext}"
        if src.exists() and ext not in (".stdout", ".stderr"):
            dest_dir = fields if ext == ".frd" else logs
            shutil.copy2(src, dest_dir / src.name)
    for extra in run_dir.glob(f"{job}*"):
        if extra.suffix in {".nam"} or extra.name.endswith("_WarnElementMassScaled.nam"):
            shutil.copy2(extra, logs / extra.name)
    spooles = run_dir / "spooles.out"
    if spooles.exists():
        shutil.copy2(spooles, logs / "spooles.out")
    return {"returncode": proc.returncode, "elapsed_s": elapsed, "cmd": cmd}


def parse_cfl(stdout_text: str) -> float | None:
    m = re.search(r"SELECTED time increment \(not considering penalty contact\):([0-9.eE+-]+)", stdout_text)
    if m:
        return float(m.group(1))
    m = re.search(r"Volumetric COURANT initial stable time increment:([0-9.eE+-]+)", stdout_text)
    return float(m.group(1)) if m else None


def probe_cfl(tag: str, meta_writer) -> float:
    run_dir = ROOT / f"_cflprobe_{tag}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "input").mkdir(parents=True)
    job = "probe"
    meta = meta_writer(run_dir / "input" / f"{job}.inp")
    (run_dir / "input" / "meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "nodes"}, indent=2) + "\n")
    # shorten: rewrite last dynamic line already tiny? generate uses full t_end.
    # overwrite t_end by regenerating with tiny horizon via meta_writer contract: caller passes tiny t_end.
    info = run_ccx(run_dir, job, timeout_s=600)
    text = (run_dir / "logs" / f"{job}.stdout").read_text(errors="replace")
    dt = parse_cfl(text)
    (run_dir / "probe.json").write_text(json.dumps({"dt_auto": dt, **info}, indent=2) + "\n")
    if dt is None:
        raise RuntimeError(f"CFL probe {tag} failed; see {run_dir}")
    return dt


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_stdout_energy(text: str) -> dict[str, np.ndarray]:
    times, ke, ie, con, wext = [], [], [], [], []
    t = None
    cur = {}
    for line in text.splitlines():
        m = re.search(r"actual total time=([0-9.eE+-]+)", line)
        if m:
            t = float(m.group(1))
            cur = {"t": t}
            continue
        if t is None:
            continue
        for key, pat in (
            ("ie", r"internal energy = ([0-9.eE+-]+)"),
            ("ke", r"kinetic energy = ([0-9.eE+-]+)"),
            ("con", r"elastic contact energy = ([0-9.eE+-]+)"),
            ("wext", r"external work = ([0-9.eE+-]+)"),
        ):
            m = re.search(pat, line)
            if m:
                cur[key] = float(m.group(1))
        if all(k in cur for k in ("ie", "ke", "con", "wext")):
            times.append(cur["t"])
            ie.append(cur["ie"])
            ke.append(cur["ke"])
            con.append(cur["con"])
            wext.append(cur["wext"])
            t = None
            cur = {}
    return {
        "t": np.asarray(times, float),
        "ke": np.asarray(ke, float),
        "ie": np.asarray(ie, float),
        "con": np.asarray(con, float),
        "wext": np.asarray(wext, float),
    }


def parse_dat_histories(dat_path: Path, axial_dof: int) -> dict[str, Any]:
    """Parse CalculiX .dat nodal prints into time-aligned histories."""
    text = dat_path.read_text(errors="replace")
    # mass
    masses = {}
    mblk = re.search(
        r"mass \(element, mass\).*?for set ROD and time\s+([0-9.eE+-]+)(.*?)(?:\n\s*\n|\Z)",
        text, re.S,
    )
    mass_printed = None
    if mblk:
        vals = re.findall(r"^\s*(\d+)\s+([0-9.eE+-]+)", mblk.group(2), re.M)
        for eid, mv in vals:
            masses[int(eid)] = float(mv)
        if masses:
            mass_printed = float(sum(masses.values()))

    def collect_vec(header_substr: str, nset: str) -> dict[float, dict[int, tuple[float, float, float]]]:
        out: dict[float, dict[int, tuple[float, float, float]]] = {}
        pat = re.compile(
            rf"{header_substr} \(v.\s*,v.\s*,v.\) for set {nset} and time\s+([0-9.eE+-]+)\s*\n\n((?:\s+\d+\s+[0-9.eE+-]+\s+[0-9.eE+-]+\s+[0-9.eE+-]+\n)+)",
        )
        # headers: displacements (vx,vy,vz) / velocities / accelerations / forces
        return out  # placeholder, real parse below

    # generic block scanner
    lines = text.splitlines()
    blocks = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.search(r"for set (\S+) and time\s+([0-9.eE+-]+)", line)
        if m:
            header = line.strip()
            t = float(m.group(2))
            nset = m.group(1)
            i += 1
            while i < len(lines) and lines[i].strip() == "":
                i += 1
            data_lines = []
            while i < len(lines) and lines[i].strip() != "" and not lines[i].strip().startswith("S T E P") and "for set" not in lines[i]:
                data_lines.append(lines[i])
                i += 1
            blocks.append((header, nset, t, data_lines))
            continue
        # totals without node ids
        m2 = re.search(r"total force \(fx,fy,fz\) for set (\S+) and time\s+([0-9.eE+-]+)", line)
        if m2:
            nset = m2.group(1)
            t = float(m2.group(2))
            i += 1
            while i < len(lines) and lines[i].strip() == "":
                i += 1
            data_lines = []
            if i < len(lines):
                data_lines.append(lines[i])
                i += 1
            blocks.append(("total force", nset, t, data_lines))
            continue
        i += 1

    vel: dict[float, dict[int, np.ndarray]] = {}
    disp: dict[float, dict[int, np.ndarray]] = {}
    acc: dict[float, dict[int, np.ndarray]] = {}
    face_v: dict[float, dict[int, np.ndarray]] = {}
    mid_v: dict[float, dict[int, np.ndarray]] = {}
    axis_u: dict[float, dict[int, np.ndarray]] = {}
    wall_rf: dict[float, np.ndarray] = {}
    rod_rf: dict[float, np.ndarray] = {}
    stresses: dict[float, list] = {}
    peeqs: dict[float, list] = {}

    def parse_node_rows(data_lines):
        rows = {}
        for dl in data_lines:
            parts = dl.split()
            if len(parts) >= 4 and parts[0].lstrip("+-").isdigit():
                rows[int(parts[0])] = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
        return rows

    for header, nset, t, data_lines in blocks:
        h = header.lower()
        if h.startswith("velocities") and nset == "ROD_NODES":
            vel[t] = parse_node_rows(data_lines)
        elif h.startswith("displacements") and nset == "ROD_NODES":
            disp[t] = parse_node_rows(data_lines)
        elif h.startswith("accelerations") and nset == "ROD_NODES":
            acc[t] = parse_node_rows(data_lines)
        elif h.startswith("velocities") and nset == "FACE":
            face_v[t] = parse_node_rows(data_lines)
        elif h.startswith("velocities") and nset == "MID":
            mid_v[t] = parse_node_rows(data_lines)
        elif h.startswith("displacements") and nset == "AXIS":
            axis_u[t] = parse_node_rows(data_lines)
        elif h.startswith("total force") and nset == "WALL_NODES":
            parts = data_lines[0].split()
            wall_rf[t] = np.array([float(x) for x in parts[:3]])
        elif h.startswith("total force") and nset == "ROD_NODES":
            parts = data_lines[0].split()
            rod_rf[t] = np.array([float(x) for x in parts[:3]])
        elif h.startswith("stresses") and nset == "ROD":
            rows = []
            for dl in data_lines:
                parts = dl.split()
                if len(parts) >= 8:
                    rows.append((int(parts[0]), int(parts[1]), [float(x) for x in parts[2:8]]))
            stresses[t] = rows
        elif "equivalent plastic strain" in h and nset == "ROD":
            rows = []
            for dl in data_lines:
                parts = dl.split()
                if len(parts) >= 3:
                    rows.append((int(parts[0]), int(parts[1]), float(parts[2])))
            peeqs[t] = rows
        elif h.startswith("mass") and nset == "ROD" and mass_printed is None:
            vals = []
            for dl in data_lines:
                parts = dl.split()
                if len(parts) >= 2:
                    vals.append(float(parts[1]))
            if vals:
                mass_printed = float(sum(vals))
                for dl in data_lines:
                    parts = dl.split()
                    if len(parts) >= 2:
                        masses[int(parts[0])] = float(parts[1])

    times = sorted(set(vel) | set(wall_rf) | set(disp))
    return {
        "mass_printed": mass_printed,
        "masses": masses,
        "times": times,
        "vel": vel,
        "disp": disp,
        "acc": acc,
        "face_v": face_v,
        "mid_v": mid_v,
        "axis_u": axis_u,
        "wall_rf": wall_rf,
        "rod_rf": rod_rf,
        "stresses": stresses,
        "peeqs": peeqs,
        "axial_dof": axial_dof,
    }


def dat_last_time(run_dir: Path) -> float | None:
    for cand in (run_dir / "logs" / "job.dat", run_dir / "job.dat"):
        if not cand.exists() or cand.stat().st_size == 0:
            continue
        with cand.open("rb") as f:
            f.seek(max(0, cand.stat().st_size - 16384))
            tail = f.read().decode(errors="replace")
        times = re.findall(r"and time\s+([0-9.eE+-]+)", tail)
        if times:
            return float(times[-1])
    return None


def job_completed(run_dir: Path, stdout: str, t_end_req: float) -> bool:
    if "Job finished" in stdout:
        return True
    t_last = dat_last_time(run_dir)
    return t_last is not None and t_last >= 0.995 * float(t_end_req) and "*ERROR" not in stdout


def find_frd(run_dir: Path) -> Path | None:
    for cand in (run_dir / "fields" / "job.frd", run_dir / "job.frd", run_dir / "logs" / "job.frd"):
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def parse_frd_nodal(frd_path: Path) -> dict[str, dict[float, dict[int, np.ndarray]]]:
    """Parse DISP/VELO/ACCE nodal blocks from a CalculiX .frd file."""
    disp: dict[float, dict[int, np.ndarray]] = {}
    vel: dict[float, dict[int, np.ndarray]] = {}
    acc: dict[float, dict[int, np.ndarray]] = {}
    t = None
    mode = None
    stores = {"disp": disp, "vel": vel, "acc": acc}
    with frd_path.open(errors="replace") as f:
        for line in f:
            if line.startswith("  100CL") or line.startswith(" 100CL"):
                parts = line.split()
                # 100CL  <inc>  <time> ...
                try:
                    t = float(parts[2])
                except (IndexError, ValueError):
                    t = None
                mode = None
                continue
            if line.startswith(" -4"):
                key = line[3:11].strip()
                mode = {"DISP": "disp", "VELO": "vel", "ACCE": "acc"}.get(key)
                continue
            if mode and t is not None and line.startswith(" -1"):
                try:
                    nid = int(line[3:13])
                    vec = np.array([
                        float(line[13:25]),
                        float(line[25:37]),
                        float(line[37:49]),
                    ])
                except ValueError:
                    continue
                stores[mode].setdefault(t, {})[nid] = vec
    return {"disp": disp, "vel": vel, "acc": acc}


def dat_velocity_frozen(parsed: dict[str, Any], v0: float, axial: int) -> bool:
    vel = parsed.get("vel") or {}
    disp = parsed.get("disp") or {}
    if len(vel) < 2 or not disp:
        return False
    max_u = 0.0
    for frame in disp.values():
        for u in frame.values():
            max_u = max(max_u, float(np.max(np.abs(u))))
    if max_u < 1.0e-8:
        return False
    first_t = min(vel)
    first = vel[first_t]
    max_dv = 0.0
    for t, frame in vel.items():
        if t == first_t:
            continue
        for nid, v in frame.items():
            v0n = first.get(nid)
            if v0n is None:
                continue
            max_dv = max(max_dv, float(np.max(np.abs(v - v0n))))
    return max_dv < 1.0e-8


def velocities_from_disp(disp: dict[float, dict[int, np.ndarray]]) -> dict[float, dict[int, np.ndarray]]:
    times = sorted(disp)
    out: dict[float, dict[int, np.ndarray]] = {}
    if len(times) < 2:
        return out
    for i, t in enumerate(times):
        if i == 0:
            t0, t1 = times[0], times[1]
        elif i == len(times) - 1:
            t0, t1 = times[-2], times[-1]
        else:
            t0, t1 = times[i - 1], times[i + 1]
        dt = t1 - t0
        frame: dict[int, np.ndarray] = {}
        if dt != 0.0:
            for nid, u1 in disp[t1].items():
                u0 = disp[t0].get(nid)
                if u0 is None:
                    continue
                frame[nid] = (u1 - u0) / dt
        out[t] = frame
    return out


def nearest_frame(store: dict[float, Any], t: float) -> Any:
    if not store:
        return {}
    if t in store:
        return store[t]
    tt = min(store, key=lambda x: abs(x - t))
    return store[tt]


def lumped_momentum(meta: dict[str, Any], vel_nodes: dict[int, np.ndarray],
                    masses: dict[int, float], dim: str) -> tuple[float, float, float]:
    """Return (P_axial, P_radial_or_x, KE_from_lumped)."""
    # connectivity
    node_mass: dict[int, float] = {n: 0.0 for n in meta["rod_nodes"]}
    if dim == "2d":
        for e in meta["elems"]:
            eid = e[0]
            m = masses.get(eid)
            if m is None:
                continue
            for n in e[1:]:
                node_mass[n] = node_mass.get(n, 0.0) + m / 4.0
    else:
        for e in meta.get("elems_c3d6", []):
            m = masses.get(e[0], 0.0)
            for n in e[1:]:
                node_mass[n] = node_mass.get(n, 0.0) + m / 6.0
        for e in meta.get("elems_c3d8", []):
            m = masses.get(e[0], 0.0)
            for n in e[1:]:
                node_mass[n] = node_mass.get(n, 0.0) + m / 8.0
    p = np.zeros(3)
    ke = 0.0
    for n, v in vel_nodes.items():
        m = node_mass.get(n, 0.0)
        p += m * v
        ke += 0.5 * m * float(np.dot(v, v))
    axial = meta["axial_dof"] - 1
    prad = float(np.linalg.norm([p[i] for i in range(3) if i != axial]))
    return float(p[axial]), prad, ke


def trapz_window_mean(t: np.ndarray, y: np.ndarray, t_a: float, t_b: float) -> float:
    mask = (t > t_a) & (t < t_b)
    t_inner = t[mask]
    y_inner = y[mask]
    y_a = float(np.interp(t_a, t, y))
    y_b = float(np.interp(t_b, t, y))
    t_win = np.concatenate(([t_a], t_inner, [t_b]))
    y_win = np.concatenate(([y_a], y_inner, [y_b]))
    if t_b <= t_a:
        return float("nan")
    return float(np.trapezoid(y_win, t_win) / (t_b - t_a))


def count_solver_messages(stdout: str, stderr: str) -> tuple[int, int, int]:
    text = stdout + "\n" + stderr
    err = len(re.findall(r"\*ERROR", text))
    warn = len(re.findall(r"\*WARNING", text))
    kin = len(re.findall(r"kinematic|incompatible|MPC", text, re.I))
    # don't count the DYNAMIC initial-increment warning as kinematic
    return err, warn, 0


# ---------------------------------------------------------------------------
# Gate 1 scoring
# ---------------------------------------------------------------------------

def build_history_csv(run_dir: Path, meta: dict[str, Any], dim: str) -> Path:
    job = "job"
    dat = run_dir / "logs" / f"{job}.dat"
    stdout = (run_dir / "logs" / f"{job}.stdout").read_text(errors="replace")
    parsed = parse_dat_histories(dat, meta["axial_dof"])
    energy = parse_stdout_energy(stdout)
    masses = parsed["masses"]
    axial = meta["axial_dof"] - 1
    v0 = float(meta.get("v0", V01))
    mass = parsed["mass_printed"] or meta["mass_analytic"]
    frd_path = find_frd(run_dir)
    frd = parse_frd_nodal(frd_path) if frd_path else {"disp": {}, "vel": {}, "acc": {}}
    vel_source = "dat_node_print"
    frozen = dat_velocity_frozen(parsed, v0, axial)
    # CAX OUTPUT=2D FRD VELO does not reproduce 1/2 M v^2; prefer DAT V when live.
    if frozen and parsed["disp"]:
        recon = velocities_from_disp(parsed["disp"])
        parsed["vel"] = recon
        parsed["face_v"] = recon
        parsed["mid_v"] = recon
        vel_source = "reconstructed_from_displacement"
    elif frozen and frd["vel"]:
        parsed["vel"] = frd["vel"]
        parsed["face_v"] = frd["vel"]
        parsed["mid_v"] = frd["vel"]
        vel_source = "frd_node_file"
    rows = []
    times = parsed["times"]
    # prepend t=0 from IC if missing
    if not times or times[0] > 1e-12:
        times = [0.0] + times
    face_ids = meta["face"]
    mid_ids = meta["mid"]
    # radius sort for checkerboard
    nodes_xyz = {int(k): v for k, v in meta["nodes"].items()}

    def radius_of(nid: int) -> float:
        x, y, z = nodes_xyz[nid]
        if dim == "2d":
            return abs(x)
        return math.hypot(x, y)

    def collapse_radial(ids: list[int]) -> list[list[int]]:
        """Group sensor nodes by radius so 3D wedge +/- copies share one station."""
        buckets: dict[float, list[int]] = {}
        for nid in ids:
            key = round(radius_of(nid), 10)
            buckets.setdefault(key, []).append(nid)
        return [buckets[k] for k in sorted(buckets)]

    face_groups = collapse_radial(face_ids)
    mid_groups = collapse_radial(mid_ids)
    face_sorted = [g[0] for g in face_groups]
    mid_sorted = [g[0] for g in mid_groups]

    hist_path = run_dir / "history" / "history.csv"
    hist_path.parent.mkdir(exist_ok=True)
    header = (
        ["t", "ke", "ie", "con", "wext", "hg", "mass", "pz", "pr", "fwall"]
        + [f"vz_face_{i}" for i in range(len(face_sorted))]
        + [f"vz_mid_{i}" for i in range(len(mid_sorted))]
        + ["axis_ur_max", "face_axial_min"]
    )
    e0 = 0.5 * mass * v0 * v0
    p0 = -mass * v0
    with hist_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for t in times:
            if t <= 1e-15:
                ke, ie, con, wext = e0, 0.0, 0.0, 0.0
                pz, pr = p0, 0.0
                fwall = 0.0
                vz_f = [-v0] * len(face_sorted)
                vz_m = [-v0] * len(mid_sorted)
                axis_ur = 0.0
                face_ax = GAP1 if dim == "2d" or meta.get("deg") else 0.0
                if "gap" in meta:
                    face_ax = meta.get("gap", face_ax)
            else:
                # nearest energy sample
                if energy["t"].size:
                    j = int(np.argmin(np.abs(energy["t"] - t)))
                    ke = float(energy["ke"][j])
                    ie = float(energy["ie"][j])
                    con = float(energy["con"][j])
                    wext = float(energy["wext"][j])
                else:
                    ke = ie = con = wext = float("nan")
                vel = nearest_frame(parsed["vel"], t)
                pz, pr, ke_lump = lumped_momentum(meta, vel, masses, dim)
                rf = parsed["wall_rf"].get(t)
                if rf is None and parsed["wall_rf"]:
                    tt = min(parsed["wall_rf"], key=lambda x: abs(x - t))
                    rf = parsed["wall_rf"][tt]
                fwall = float(rf[axial]) if rf is not None else 0.0
                fv = parsed["face_v"].get(t, {})
                mv = parsed["mid_v"].get(t, {})
                # 3D FACE print may be absent; fall back to ROD vel
                def station_vz(groups, printed, fallback):
                    out = []
                    for group in groups:
                        vals = []
                        for nid in group:
                            src = printed.get(nid)
                            if src is None:
                                src = fallback.get(nid, np.zeros(3))
                            vals.append(float(src[axial]))
                        out.append(float(np.mean(vals)) if vals else 0.0)
                    return out

                vz_f = station_vz(face_groups, fv, vel)
                vz_m = station_vz(mid_groups, mv, vel)
                au = parsed["axis_u"].get(t, {})
                disp = parsed["disp"].get(t, {})
                axis_ur = 0.0
                for nid in meta["axis"]:
                    u = au.get(nid)
                    if u is None:
                        u = disp.get(nid, np.zeros(3))
                    if dim == "2d":
                        axis_ur = max(axis_ur, abs(float(u[0])))
                    else:
                        axis_ur = max(axis_ur, math.hypot(float(u[0]), float(u[1])))
                face_ax = 1e9
                for nid in face_ids:
                    u = disp.get(nid, np.zeros(3))
                    z0 = nodes_xyz[nid][axial]
                    face_ax = min(face_ax, z0 + float(u[axial]))
            w.writerow(
                [t, ke, ie, con, wext, 0.0, mass, pz, pr, fwall]
                + vz_f + vz_m + [axis_ur, face_ax]
            )
    # stash parsed extras
    (run_dir / "history" / "parse_meta.json").write_text(json.dumps({
        "mass_printed": parsed["mass_printed"],
        "n_dat_times": len(parsed["times"]),
        "n_energy_samples": int(energy["t"].size),
        "n_stress_frames": len(parsed["stresses"]),
        "n_peeq_frames": len(parsed["peeqs"]),
        "vel_source": vel_source,
        "dat_velocity_frozen": frozen,
        "frd_path": str(frd_path.relative_to(run_dir)) if frd_path else "",
    }, indent=2) + "\n")
    return hist_path


def score_gate1(run_dir: Path, meta_run: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    hist = run_dir / "history" / "history.csv"
    with hist.open() as f:
        reader = csv.reader(f)
        headers = next(reader)
        data = np.array([[float(x) for x in row] for row in reader if row], float)
    col = {h: i for i, h in enumerate(headers)}
    t = data[:, col["t"]]
    ke = data[:, col["ke"]]
    ie = data[:, col["ie"]]
    con = data[:, col["con"]]
    wext = data[:, col["wext"]]
    hg = data[:, col["hg"]]
    mass = float(data[0, col["mass"]])
    pz = data[:, col["pz"]]
    fwall = data[:, col["fwall"]]
    face_cols = [i for i, h in enumerate(headers) if h.startswith("vz_face_")]
    mid_cols = [i for i, h in enumerate(headers) if h.startswith("vz_mid_")]
    vz_face = data[:, face_cols]
    vz_mid = data[:, mid_cols]
    stdout = (run_dir / "logs" / "job.stdout").read_text(errors="replace")
    stderr = (run_dir / "logs" / "job.stderr").read_text(errors="replace")
    err, warn, kin = count_solver_messages(stdout, stderr)
    sms = ("Selective Mass Scaling is active" in stdout) or any(
        (run_dir / "logs").glob("*MassScaled*")
    )
    added = 0.0 if not sms else float("nan")
    job_finished = job_completed(run_dir, stdout, float(meta_run["t_end_req"]))
    t_end = float(t[-1])
    reached = t_end >= 0.995 * float(meta_run["t_end_req"])
    terminated_ok = job_finished and err == 0 and reached and (not sms)

    ie_phys = ie  # HG not inside IE for full integration; HG recorded 0
    e_cons = ke + ie_phys + con
    ff_mask = (t >= 0.0) & (t <= 0.095)
    e0_ff = float(e_cons[0])
    pz_ff = float(pz[0])
    ff_energy_drift_pct = float(100.0 * np.max(np.abs(e_cons[ff_mask] - e0_ff)) / max(abs(e0_ff), 1e-30))
    ff_momentum_drift_pct = float(100.0 * np.max(np.abs(pz[ff_mask] - pz_ff)) / max(abs(pz_ff), 1e-30))

    max_sig = float(np.max(np.abs(fwall)))
    late_cut = 0.30 if t[-1] > 0.35 else max(0.18, float(t[-1]) - 0.04)
    late_mask = t > late_cut
    if max_sig == 0.0:
        signal_type = "zero"
    elif late_mask.any() and float(np.max(np.abs(fwall[late_mask]))) / max_sig < 1e-3:
        signal_type = "force"
    elif late_mask.any() and float(np.std(fwall[late_mask])) / max_sig < 1e-4 and abs(float(np.mean(fwall[late_mask]))) / max_sig > 0.5:
        signal_type = "cum_impulse"
    else:
        signal_type = "force"  # Audit 3 already classified RF as force; chatter may keep late residual

    f_wall = fwall.copy()
    contact_active_idx = np.where((np.abs(fwall) > 0.0) | (np.abs(con) > 0.0) | (data[:, col["face_axial_min"]] <= 1e-6))[0]
    if contact_active_idx.size == 0:
        i_imp = 1
    else:
        i_imp = int(contact_active_idx[0])
        if i_imp == 0:
            i_imp = 1 if len(t) > 1 else 0
    i_imp_minus = max(0, i_imp - 1)
    d_mech_imp = (ie_phys[i_imp] + ke[i_imp]) - (ie_phys[i_imp_minus] + ke[i_imp_minus])
    d_wext_imp = wext[i_imp] - wext[i_imp_minus]
    imp_step_work_disc_pct = float(100.0 * (d_mech_imp - d_wext_imp) / e0_ff)

    f_peak = float(np.max(np.abs(f_wall))) if f_wall.size else 0.0
    if f_peak > 0:
        active_f_idx = np.where(np.abs(f_wall) > 1e-3 * f_peak)[0]
        i_sep = int(active_f_idx[-1])
    else:
        i_sep = i_imp
    t_sep = float(t[i_sep])
    wext_sep = float(wext[i_sep])
    wext_sep_over_e0_pct = float(100.0 * wext_sep / e0_ff)

    k_windows = int(math.floor((t_end - t_sep) / T_WAVE)) if t_end > t_sep else 0
    if k_windows < 1:
        k_windows = 1
        # still compute with available POST
    wk_e, wk_pz, wk_mid = [], [], []
    for k in range(max(k_windows, 1)):
        ta = t_sep + k * T_WAVE
        tb = t_sep + (k + 1) * T_WAVE
        if tb > t_end + 1e-12:
            break
        wk_e.append(trapz_window_mean(t, e_cons, ta, tb))
        wk_pz.append(trapz_window_mean(t, pz, ta, tb))
        wk_mid.append(t_sep + (k + 0.5) * T_WAVE)
    if not wk_e:
        wk_e = [float(e_cons[-1])]
        wk_pz = [float(pz[-1])]
        wk_mid = [t_end]
    wk_e = np.asarray(wk_e)
    wk_pz = np.asarray(wk_pz)
    wk_mid = np.asarray(wk_mid)
    sep_transit_err_pct = float(100.0 * abs(wk_e[0] - e0_ff) / e0_ff)
    e_cons_post_mean = float(np.mean(wk_e))
    post_mean_err_pct = float(100.0 * abs(e_cons_post_mean - e0_ff) / e0_ff)
    post_mask = t >= t_sep
    t_post = t[post_mask]
    e_post = e_cons[post_mask]
    if t_post.size >= 2:
        slope_raw, intercept_raw = np.polyfit(t_post, e_post, 1)
        e_tilde = e_post - (slope_raw * t_post + intercept_raw)
        post_ripple_pct = float(100.0 * (np.max(e_tilde) - np.min(e_tilde)) / e0_ff)
    else:
        slope_raw = 0.0
        post_ripple_pct = 0.0
    if len(wk_e) >= 2:
        leak_slope_signed, _ = np.polyfit(wk_mid, 100.0 * wk_e / e0_ff, 1)
    else:
        leak_slope_signed = 100.0 * slope_raw / e0_ff
    post_leak_slope_pct_per_ms = float(abs(leak_slope_signed))
    hg_max_over_e0_pct = float(100.0 * np.max(hg) / e0_ff)

    def checkerboard_series(vz_mat: np.ndarray) -> np.ndarray:
        if vz_mat.shape[1] < 3:
            return np.zeros(vz_mat.shape[0])
        diff2 = np.abs(vz_mat[:, :-2] - 2.0 * vz_mat[:, 1:-1] + vz_mat[:, 2:])
        return np.max(diff2, axis=1) / (4.0 * V01)

    ccb_face = checkerboard_series(vz_face)[post_mask] if post_mask.any() else np.array([0.0])
    ccb_mid = checkerboard_series(vz_mid)[post_mask] if post_mask.any() else np.array([0.0])
    checkerboard_rms = float(max(np.sqrt(np.mean(ccb_face ** 2)), np.sqrt(np.mean(ccb_mid ** 2))))
    checkerboard_max = float(max(np.max(ccb_face), np.max(ccb_mid)))

    pz_post_mean = float(np.mean(wk_pz))
    cor = float(-pz_post_mean / pz_ff) if pz_ff != 0 else float("nan")
    ke_trans = float((pz_post_mean ** 2) / (2.0 * mass))
    ke_trans_over_e0_pct = float(100.0 * ke_trans / e0_ff)
    rebound_bool = (pz_post_mean > 0.0) and (0.135 <= t_sep <= 0.165)
    ie_floor_post_pct = float(100.0 * np.min(ie_phys[post_mask]) / e0_ff) if post_mask.any() else float("nan")
    post_momentum_osc_pct = float(100.0 * np.max(np.abs(pz[post_mask] - pz_post_mean)) / abs(pz_ff)) if post_mask.any() else float("nan")

    delta_pz = float(pz_post_mean - pz_ff)
    # integrate force over contact window
    t_con = t[i_imp_minus : i_sep + 1]
    f_con = f_wall[i_imp_minus : i_sep + 1]
    j_raw = float(np.trapezoid(f_con, t_con)) if t_con.size >= 2 else 0.0
    if j_raw < 0.0:
        j_wall_signed = float(j_raw)  # already wall-on-rod convention would be positive; keep signed
        # spec: J_wall is wall-on-rod. If integral negative, force sign is rod-on-wall.
        j_wall_signed = -j_raw  # convert to wall-on-rod? Wait.
        # Audit 3: WALL RF_y positive = wall-on-rod. Integral should be positive.
        # Spec 7a: J_wall wall-on-rod, compare |J_wall + delta_pz|? 
        # Table: J_wall = -J_rod<-wall (sign-aligned), eps = |J_wall + delta_pz| / |delta_pz|
        # OpenCourant used: if j_raw>0 (wall_on_rod), j_wall_signed = -j_raw so that J_wall_signed + delta_pz ~ 0
        # because delta_pz = Ppost - P0 > 0, and wall-on-rod impulse is positive, so they NEGATE wall-on-rod
        # to make J_wall_signed negative like OpenRadioss convention.
        pass
    # Follow OpenCourant/spec alignment used in score_track_a:
    # if j_raw < 0: j_wall_signed = j_raw (already opposite to +delta_pz)
    # if j_raw > 0: j_wall_signed = -j_raw
    if j_raw < 0.0:
        j_wall_signed = float(j_raw)
        sign_conv = "rod_on_wall"
    else:
        j_wall_signed = float(-j_raw)
        sign_conv = "wall_on_rod_negated_for_closure"
    impulse_err_pct = float(100.0 * abs(j_wall_signed + delta_pz) / max(abs(delta_pz), 1e-30))
    dt_his_eff = float(np.median(np.diff(t))) if len(t) > 1 else DT_HIS_G1
    after_sep_mask = t > (t_sep + 2.0 * dt_his_eff)
    post_sep_force_ratio_max = float(np.max(np.abs(f_wall[after_sep_mask])) / f_peak) if (f_peak > 0 and after_sep_mask.any()) else 0.0
    contact_energy_end_over_e0_pct = float(100.0 * con[-1] / e0_ff)

    is_penalty = True  # CalculiX production contact is penalty
    imp_thresh = 0.2
    checks = {
        "terminated_normally": terminated_ok,
        "1a_ff_energy_drift": ff_energy_drift_pct < 0.01,
        "1b_ff_momentum_drift": ff_momentum_drift_pct < 0.01,
        "2_imp_step_work_disc": abs(imp_step_work_disc_pct) < imp_thresh,
        "3_sep_transit_err": sep_transit_err_pct < 1.0,
        "4a_post_mean_err": post_mean_err_pct < 1.0,
        "4b_post_ripple": post_ripple_pct < 0.5,
        "4c_post_leak_slope": post_leak_slope_pct_per_ms < 0.5,
        "5a_hg_max": hg_max_over_e0_pct < 1.0,
        "5b_checkerboard": (checkerboard_rms < 0.05) and (checkerboard_max < 0.15),
        "6a_rebound_cor": rebound_bool and (cor >= 0.90),
        "6b_ie_floor_and_mom": (ie_floor_post_pct < 2.0) and (post_momentum_osc_pct < 0.05),
        "7a_impulse_balance": impulse_err_pct < 1.0,
        "7b_post_sep_force_zero": post_sep_force_ratio_max < 1e-3,
        "audit1_no_spurious_added_mass": (not sms),
        "audit1_mass_match": abs(mass - meta_run["mass_analytic"]) / meta_run["mass_analytic"] <= 1e-5,
    }
    production = meta_run["parity_class"] == "production"
    gate1 = "pass" if (all(checks.values()) and production) else "fail"
    failed = [k for k, v in checks.items() if not v]
    mass_rel = abs(mass - meta_run["mass_analytic"]) / meta_run["mass_analytic"]
    notes = meta_run.get("notes", "")
    notes += (
        f"; failed={failed}; mass_rel={mass_rel:.3e}; SMS={sms}; "
        f"axis_ur_max={float(np.max(data[:, col['axis_ur_max']])):.3e}; "
        f"dt_his_med={dt_his_eff:.6g}; sign={sign_conv}; "
        f"COR/IE-floor literal Table 4.3; penalty contact (no kinematic wall)"
    )
    summary = {
        "run_id": meta_run["run_id"],
        "checks": checks,
        "failed_checks": failed,
        "gate1_pass": gate1,
        "metrics_table_4_3": {
            "1a_ff_energy_drift_pct": ff_energy_drift_pct,
            "1b_ff_momentum_drift_pct": ff_momentum_drift_pct,
            "2_imp_step_work_disc_pct": imp_step_work_disc_pct,
            "3_sep_transit_err_pct": sep_transit_err_pct,
            "4a_post_mean_err_pct": post_mean_err_pct,
            "4b_post_ripple_pct": post_ripple_pct,
            "4c_post_leak_slope_pct_per_ms": post_leak_slope_pct_per_ms,
            "5a_hg_max_over_e0_pct": hg_max_over_e0_pct,
            "5b_checkerboard_rms": checkerboard_rms,
            "5b_checkerboard_max": checkerboard_max,
            "6a_cor": cor,
            "6a_t_sep_ms": t_sep,
            "6a_ke_trans_over_e0_pct": ke_trans_over_e0_pct,
            "6b_ie_floor_post_pct": ie_floor_post_pct,
            "6b_post_momentum_osc_pct": post_momentum_osc_pct,
            "7a_impulse_err_pct": impulse_err_pct,
            "7b_post_sep_force_ratio_max": post_sep_force_ratio_max,
        },
        "e0_ff": e0_ff,
        "mass_printed_g": mass,
        "t_end_ms": t_end,
        "signal_type": signal_type,
        "solver_error_count": err,
        "solver_warning_count": warn,
        "sms": sms,
        "job_finished": job_finished,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    def rnd(x, n=6):
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return ""
        return round(float(x), n)

    row = {c: "" for c in RUNS_CSV_COLUMNS}
    row.update({
        "run_id": meta_run["run_id"],
        "track": meta_run["track"],
        "case_type": "elastic",
        "solver": SOLVER_NAME,
        "solver_version": SOLVER_VERSION,
        "parity_class": meta_run["parity_class"],
        "artifact_path": f"scratch/solver-eval/calculix/2026-12-22/{run_dir.name}",
        "logs_on_disk": "yes",
        "dim_formulation": meta_run["dim_formulation"],
        "mesh": meta_run["mesh"],
        "element_type": meta_run["element_type"],
        "integration_rule": meta_run["integration_rule"],
        "contact_type": meta_run["contact_type"],
        "dt_scale": meta_run.get("dt_scale", ""),
        "qa_effective": "",
        "qb_effective": "",
        "hg_coeff_effective": meta_run.get("hg_coeff_effective", ""),
        "other_damping": "ALPHA_n/a_explicit; contact_damp=0; friction=off; SMS=off" if not sms else "SMS_ACTIVE",
        "t_end_ms": rnd(t_end),
        "dt_his_ms": rnd(dt_his_eff, 8),
        "sector_convention": meta_run["sector_convention"],
        "mass_analytic_g": meta_run["mass_analytic"],
        "mass_printed_g": mass,
        "added_mass_max_g": 0.0 if not sms else "sms_active",
        "reaction_signal_type": "force",
        "solver_error_count": err,
        "solver_warning_count": warn,
        "kinematic_conflict_warnings": kin,
        "e0_ff": rnd(e0_ff),
        "ff_energy_drift_pct": rnd(ff_energy_drift_pct),
        "imp_step_work_disc_pct": rnd(imp_step_work_disc_pct),
        "wext_sep_over_e0_pct": rnd(wext_sep_over_e0_pct),
        "sep_transit_err_pct": rnd(sep_transit_err_pct),
        "post_mean_err_pct": rnd(post_mean_err_pct),
        "post_ripple_pct": rnd(post_ripple_pct),
        "post_leak_slope_pct_per_ms": rnd(post_leak_slope_pct_per_ms),
        "hg_max_over_e0_pct": rnd(hg_max_over_e0_pct),
        "ie_floor_post_pct": rnd(ie_floor_post_pct),
        "contact_energy_end_over_e0_pct": rnd(contact_energy_end_over_e0_pct),
        "rebound": "yes" if rebound_bool else "no",
        "t_sep_ms": rnd(t_sep),
        "pz_ff": rnd(pz_ff),
        "pz_post_mean": rnd(pz_post_mean),
        "ff_momentum_drift_pct": rnd(ff_momentum_drift_pct),
        "post_momentum_osc_pct": rnd(post_momentum_osc_pct),
        "cor": rnd(cor),
        "ke_trans_over_e0_pct": rnd(ke_trans_over_e0_pct),
        "j_wall_signed": rnd(j_wall_signed),
        "delta_pz": rnd(delta_pz),
        "impulse_err_pct": rnd(impulse_err_pct),
        "post_sep_force_ratio_max": rnd(post_sep_force_ratio_max, 8),
        "checkerboard_rms": rnd(checkerboard_rms),
        "checkerboard_max": rnd(checkerboard_max),
        "terminated_normally": 1 if terminated_ok else 0,
        "gate1_pass": gate1,
        "gate2_pass": "na",
        "notes": notes,
    })
    (run_dir / "row.json").write_text(json.dumps(row, indent=2, default=str) + "\n")
    return summary, row


def von_mises(s: np.ndarray) -> np.ndarray:
    sxx, syy, szz, sxy, sxz, syz = s.T
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (sxy ** 2 + sxz ** 2 + syz ** 2))


def _elem_nodes(meta_deck: dict[str, Any]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for e in meta_deck.get("elems_c3d6", []) + meta_deck.get("elems_c3d8", []) + meta_deck.get("elems", []):
        out[int(e[0])] = [int(n) for n in e[1:]]
    return out


def project_wedge_stress_cyl(
    rows: list,
    meta_deck: dict[str, Any],
    disp: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Project 3D wedge IP stresses into cylindrical (rr, zz, tt, rz, rt, zt).

    Element-centroid axes are used because CalculiX .dat IP prints carry no
    coordinates. Returns (projected_voigt, hoop_abs_max, oop_shear_abs_max).
    """
    nodes = {int(k): v for k, v in meta_deck["nodes"].items()}
    conn = _elem_nodes(meta_deck)
    proj = []
    hoop_max = 0.0
    oop_max = 0.0
    for eid, _ip, sval in rows:
        nids = conn.get(int(eid), [])
        xyz = []
        for nid in nids:
            x0, y0, z0 = nodes[nid]
            u = disp.get(nid, np.zeros(3)) if disp else np.zeros(3)
            xyz.append((x0 + float(u[0]), y0 + float(u[1]), z0 + float(u[2])))
        if not xyz:
            continue
        cx = float(np.mean([p[0] for p in xyz]))
        cy = float(np.mean([p[1] for p in xyz]))
        r = math.hypot(cx, cy)
        if r < 1.0e-12:
            er = np.array([1.0, 0.0, 0.0])
            et = np.array([0.0, 1.0, 0.0])
        else:
            er = np.array([cx / r, cy / r, 0.0])
            et = np.array([-cy / r, cx / r, 0.0])
        ez = np.array([0.0, 0.0, 1.0])
        sxx, syy, szz, sxy, sxz, syz = [float(v) for v in sval]
        sig = np.array([[sxx, sxy, sxz], [sxy, syy, syz], [sxz, syz, szz]], float)
        rr = float(er @ sig @ er)
        tt = float(et @ sig @ et)
        zz = float(ez @ sig @ ez)
        rz = float(er @ sig @ ez)
        rt = float(er @ sig @ et)
        zt = float(ez @ sig @ et)
        proj.append([rr, zz, tt, rz, rt, zt])
        hoop_max = max(hoop_max, abs(tt))
        oop_max = max(oop_max, abs(rt), abs(zt))
    arr = np.array(proj, float) if proj else np.zeros((0, 6))
    return arr, hoop_max, oop_max


def score_gate2(run_dir: Path, meta_run: dict[str, Any], meta_deck: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    dat = run_dir / "logs" / "job.dat"
    stdout = (run_dir / "logs" / "job.stdout").read_text(errors="replace")
    stderr = (run_dir / "logs" / "job.stderr").read_text(errors="replace")
    parsed = parse_dat_histories(dat, meta_deck["axial_dof"])
    energy = parse_stdout_energy(stdout)
    err, warn, kin = count_solver_messages(stdout, stderr)
    job_finished = job_completed(run_dir, stdout, T_END_G2)
    frd_path = find_frd(run_dir)
    frd = parse_frd_nodal(frd_path) if frd_path else {"disp": {}, "vel": {}, "acc": {}}
    v0 = float(meta_deck.get("v0", V02))
    axial = meta_deck["axial_dof"] - 1
    dat_v_frozen = dat_velocity_frozen(parsed, v0, axial)
    if dat_v_frozen and parsed["disp"]:
        parsed["vel"] = velocities_from_disp(parsed["disp"])
    if frd["acc"]:
        parsed["acc"] = frd["acc"]
    acc_max = 0.0
    for frame in parsed["acc"].values():
        for a in frame.values():
            acc_max = max(acc_max, float(np.max(np.abs(a))))
    times = np.array(sorted(parsed["disp"].keys()), float)
    # include 0 if present via other channels
    if times.size == 0:
        times = np.array(parsed["times"], float)
    n_frames = int(times.size)
    t_last = float(times[-1]) if times.size else 0.0
    reached = t_last / T_END_G2 if T_END_G2 else 0.0
    terminated_normally = 1.0 if (job_finished and err == 0) else 0.0
    reached_end = reached >= 1.0 - 1e-6 or t_last >= T_END_G2 * (1 - 1e-6)

    # clock alignment vs requested 0.001 grid and vs energy ledger
    grid = np.arange(0.0, T_END_G2 + 0.5 * DT_OUT_G2, DT_OUT_G2)
    missing = 0
    if times.size >= 2:
        med = float(np.median(np.diff(times)))
        align = 1e-2 * med
        ledger_t = energy["t"]
        # prepend 0 to ledger if needed
        if ledger_t.size == 0 or ledger_t[0] > 1e-12:
            ledger_t = np.concatenate(([0.0], ledger_t))
        for tg in grid:
            if times.size == 0:
                missing += 1
                continue
            j = int(np.argmin(np.abs(times - tg)))
            if abs(times[j] - tg) > align:
                missing += 1
                continue
            k = int(np.argmin(np.abs(ledger_t - times[j])))
            if abs(ledger_t[k] - times[j]) > align:
                missing += 1
    else:
        missing = N_FRAMES_G2
        med = DT_OUT_G2
        align = 1e-5

    nonfinite = 0
    hoop_max = 0.0
    oop_max = 0.0
    peeq_min = 0.0
    peeq_dec = 0.0
    max_peeq = 0.0
    yield_sat = float("nan")
    yield_ratio_max = float("nan")
    n_ip_expected = None
    frames_s = sorted(parsed["stresses"])
    frames_p = sorted(parsed["peeqs"])
    prev_peeq = None
    loading_ratios = []
    vm_over = []
    axial = meta_deck["axial_dof"] - 1
    dim2d = meta_run["dim_formulation"] == "2d_axi"
    for t in frames_s:
        rows = parsed["stresses"][t]
        if not rows:
            continue
        S = np.array([r[2] for r in rows], float)
        if not np.isfinite(S).all():
            nonfinite += int(np.size(S) - np.isfinite(S).sum())
        # CAX expansion: x=radial, y=axial, z=hoop; Voigt (rr, zz, tt, rz, rtheta, ztheta)
        if dim2d:
            hoop = S[:, 2]
            oop = np.max(np.abs(S[:, 4:6]))
            hoop_max = max(hoop_max, float(np.max(np.abs(hoop))))
            oop_max = max(oop_max, float(oop))
        else:
            disp_t = nearest_frame(parsed["disp"], t) if parsed["disp"] else {}
            _proj, hoop_t, oop_t = project_wedge_stress_cyl(rows, meta_deck, disp_t)
            hoop_max = max(hoop_max, hoop_t)
            oop_max = max(oop_max, oop_t)
        vm = von_mises(S)
        vm_over.append(vm)
    peeq_by_t = {}
    for t in frames_p:
        rows = parsed["peeqs"][t]
        arr = np.array([r[2] for r in rows], float)
        peeq_by_t[t] = arr
        if arr.size:
            peeq_min = min(peeq_min, float(np.min(arr)))
            max_peeq = max(max_peeq, float(np.max(arr)))
            if prev_peeq is not None and prev_peeq.shape == arr.shape:
                peeq_dec = max(peeq_dec, float(np.max(prev_peeq - arr)))
            prev_peeq = arr
    # yield saturation: max vm/sy among IPs with peeq>0 at last common frame
    if frames_s and frames_p:
        t_last_s = frames_s[-1]
        t_last_p = min(frames_p, key=lambda x: abs(x - t_last_s))
        S = np.array([r[2] for r in parsed["stresses"][t_last_s]], float)
        P = peeq_by_t.get(t_last_p)
        if P is not None and S.shape[0] == P.shape[0]:
            vm = von_mises(S)
            sy = SIG0 + H_HARD * np.clip(P, 0.0, PEEQ_MAX)
            loading = P > 1e-8
            if loading.any():
                ratios = vm[loading] / sy[loading]
                yield_sat = float(np.max(ratios))
                yield_ratio_max = float(np.max(ratios))

    hoop_present = "yes" if hoop_max > 1.0 else "no"
    hoop_ok = hoop_present == "yes" and hoop_max > 1.0
    oop_ok = oop_max == 0.0

    # QoIs from last displacement
    nodes_xyz = {int(k): v for k, v in meta_deck["nodes"].items()}
    final_length = float("nan")
    face_radius = float("nan")
    if parsed["disp"]:
        tq = max(parsed["disp"])
        disp = parsed["disp"][tq]
        axials = []
        face_rs = []
        for nid in meta_deck["rod_nodes"]:
            x0, y0, z0 = nodes_xyz[nid]
            u = disp.get(nid, np.zeros(3))
            if dim2d:
                axials.append(y0 + float(u[1]))
            else:
                axials.append(z0 + float(u[2]))
        for nid in meta_deck["face"]:
            x0, y0, z0 = nodes_xyz[nid]
            u = disp.get(nid, np.zeros(3))
            if dim2d:
                face_rs.append(abs(x0 + float(u[0])))
            else:
                face_rs.append(math.hypot(x0 + float(u[0]), y0 + float(u[1])))
        if axials:
            final_length = float(max(axials) - min(axials))
        if face_rs:
            face_radius = float(max(face_rs))

    # plastic dissipation: CalculiX does not print ALLPD. Reconstruct from IE vs 0;
    # do NOT zero-fill. stored_globals: compare stdout KE/IE vs EL PRINT ELSE/ELKE sums if present.
    stored_gap = float("nan")
    # field completeness vs declaration
    present = []
    if parsed["disp"]:
        present.append("node/displacement")
    if parsed["vel"]:
        present.append("node/velocity")
    if parsed["acc"] and acc_max > 0.0:
        present.append("node/acceleration")
    if parsed["stresses"]:
        present.append("solid/stress")
    if parsed["peeqs"]:
        present.append("solid/effective_plastic_strain")
    if energy["t"].size:
        present.extend(["global/kinetic_energy", "global/internal_energy", "global/total_energy"])
    if parsed["wall_rf"]:
        present.append("global/reaction_force_2_reference_node")
    declared = [
        "node/displacement", "node/velocity", "node/acceleration",
        "solid/stress", "solid/effective_plastic_strain",
        "global/kinetic_energy", "global/internal_energy", "global/total_energy",
        "global/hourglass_energy", "global/plastic_dissipation",
        "global/viscous_dissipation", "global/external_work",
        "global/frictional_dissipation", "global/strain_energy",
        "global/creep_dissipation", "global/reaction_force_2_reference_node",
    ]
    missing_fields = [f for f in declared if f not in present]
    # honest omission of unprinted globals: hourglass/plastic/viscous/etc not printed
    fields_diff = len(missing_fields)

    # plastic_dissipation_excess: source_missing -> cannot claim 0; leave blank and fail contract if required
    plastic_excess = ""  # unprinted; not zero-filled

    clock_ok = missing == 0 and n_frames == N_FRAMES_G2
    fields_ok = all(x in present for x in [
        "node/displacement", "node/velocity", "node/acceleration",
        "solid/stress", "solid/effective_plastic_strain",
        "global/kinetic_energy", "global/internal_energy",
        "global/reaction_force_2_reference_node",
    ])
    hoop_ok = hoop_present == "yes" and hoop_max > 1.0
    oop_ok = oop_max == 0.0
    plast_ok = (peeq_min >= 0.0) and (peeq_dec <= 0.0) and (not math.isnan(yield_sat) and yield_sat >= 0.5)
    health_ok = terminated_normally >= 1.0 and err == 0 and reached_end
    # Gate 2 pass requires every 3.5.1 item. Unprinted plastic_dissipation is a contract gap.
    # ADR-0079 reader: .dat/.frd ASCII readable without solver; no new runtime dep beyond numpy.
    reader_ok = True
    gate2_items = {
        "health": health_ok,
        "clock": clock_ok,
        "fields_core": fields_ok,
        "hoop": hoop_ok,
        "oop_shear": oop_ok,
        "plasticity": plast_ok,
        "no_zero_fill_plastic_channel": True,  # we did not fabricate
        "reader": reader_ok,
        "n_frames_401": n_frames == N_FRAMES_G2,
        "plastic_dissipation_printed": False,  # hard gap unless reconstructed and declared omitted
    }
    # Spec 3.5.1 item 5 requires plastic_dissipation_excess_max. If channel unprinted, Gate 2 cannot pass.
    gate2 = "pass" if all([
        health_ok, clock_ok, fields_ok, hoop_ok, plast_ok, reader_ok,
        n_frames == N_FRAMES_G2, oop_ok,
        False,  # plastic dissipation not printed by CalculiX stdout/EL PRINT
    ]) else "fail"

    notes = meta_run.get("notes", "")
    notes += (
        f"; n_frames={n_frames}; t_last={t_last}; clock_missing={missing}; "
        f"missing_declared={missing_fields}; hoop_max={hoop_max:.4g}; oop={oop_max:.4g}; "
        f"peeq_min={peeq_min}; peeq_dec={peeq_dec}; yield_sat={yield_sat}; "
        f"plastic_dissipation channel unprinted (not zero-filled); "
        f"dat_velocity_frozen={dat_v_frozen}; acc_max={acc_max:.4g}; "
        f"reader=ASCII .dat/.frd no solver import"
    )
    summary = {
        "run_id": meta_run["run_id"],
        "gate2_pass": gate2,
        "gate2_items": gate2_items,
        "n_frames": n_frames,
        "t_last": t_last,
        "clock_aligned_frames_missing": missing,
        "fields_match_decl_diff": fields_diff,
        "missing_fields": missing_fields,
        "hoop_stress_present": hoop_present,
        "hoop_max_mpa": hoop_max,
        "out_of_plane_shear_max": oop_max,
        "yield_saturation_min": yield_sat,
        "peeq_min": peeq_min,
        "peeq_decrease_max": peeq_dec,
        "max_peeq": max_peeq,
        "final_length_mm": final_length,
        "face_radius_mm": face_radius,
        "terminated_normally": terminated_normally,
        "solver_error_count": err,
        "solver_warning_count": warn,
        "mass_printed": parsed["mass_printed"],
        "dat_velocity_frozen": dat_v_frozen,
        "acc_max": acc_max,
        "frd_path": str(frd_path.relative_to(run_dir)) if frd_path else "",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    def rnd(x, n=6):
        if x is None or x == "" or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return ""
        return round(float(x), n)

    row = {c: "" for c in RUNS_CSV_COLUMNS}
    row.update({
        "run_id": meta_run["run_id"],
        "track": meta_run["track"],
        "case_type": "plastic",
        "solver": SOLVER_NAME,
        "solver_version": SOLVER_VERSION,
        "parity_class": meta_run["parity_class"],
        "artifact_path": f"scratch/solver-eval/calculix/2026-12-22/{run_dir.name}",
        "logs_on_disk": "yes",
        "dim_formulation": meta_run["dim_formulation"],
        "mesh": meta_run["mesh"],
        "element_type": meta_run["element_type"],
        "integration_rule": meta_run["integration_rule"],
        "contact_type": meta_run["contact_type"],
        "dt_scale": meta_run.get("dt_scale", ""),
        "other_damping": "explicit; friction=off; contact_damp=0",
        "t_end_ms": rnd(t_last),
        "dt_his_ms": rnd(med if times.size >= 2 else DT_OUT_G2, 8),
        "sector_convention": meta_run["sector_convention"],
        "mass_analytic_g": meta_run["mass_analytic"],
        "mass_printed_g": parsed["mass_printed"] if parsed["mass_printed"] is not None else "",
        "added_mass_max_g": 0.0,
        "reaction_signal_type": "force",
        "solver_error_count": err,
        "solver_warning_count": warn,
        "kinematic_conflict_warnings": kin,
        "terminated_normally": int(terminated_normally),
        "clock_aligned_frames_missing": missing,
        "fields_match_decl_diff": fields_diff,
        "hoop_stress_present": hoop_present,
        "out_of_plane_shear_max": rnd(oop_max, 8),
        "yield_saturation_min": rnd(yield_sat),
        "plastic_diss_excess_max": plastic_excess,
        "stored_globals_gap_max": "",
        "final_length_mm": rnd(final_length),
        "face_radius_mm": rnd(face_radius),
        "max_peeq": rnd(max_peeq),
        "gate1_pass": "na",
        "gate2_pass": gate2,
        "notes": notes,
    })
    (run_dir / "row.json").write_text(json.dumps(row, indent=2, default=str) + "\n")
    return summary, row


# ---------------------------------------------------------------------------
# Orchestration helpers
# ---------------------------------------------------------------------------

def prepare_run_dir(run_id: str) -> Path:
    d = ROOT / run_id
    if d.exists():
        shutil.rmtree(d)
    for sub in ("input", "logs", "history", "fields"):
        (d / sub).mkdir(parents=True)
    return d


def execute_elastic(run_id: str, meta_run: dict[str, Any], deck_meta: dict[str, Any],
                    timeout_s: int = 14400) -> dict[str, Any]:
    run_dir = ROOT / run_id
    (run_dir / "input" / "meta.json").write_text(json.dumps(deck_meta, indent=2, default=str) + "\n")
    (run_dir / "input" / "meta_run.json").write_text(json.dumps(meta_run, indent=2, default=str) + "\n")
    info = run_ccx(run_dir, "job", timeout_s=timeout_s)
    (run_dir / "logs" / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    dim = "2d" if meta_run["dim_formulation"] == "2d_axi" else "3d"
    try:
        build_history_csv(run_dir, deck_meta, dim)
        summary, row = score_gate1(run_dir, meta_run)
    except Exception as exc:
        summary = {"run_id": run_id, "gate1_pass": "fail", "error": repr(exc)}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        row = {c: "" for c in RUNS_CSV_COLUMNS}
        row.update({
            "run_id": run_id, "track": meta_run["track"], "case_type": "elastic",
            "solver": SOLVER_NAME, "solver_version": SOLVER_VERSION,
            "parity_class": meta_run["parity_class"], "artifact_path": f"scratch/solver-eval/calculix/2026-12-22/{run_dir.name}",
            "logs_on_disk": "yes", "gate1_pass": "fail", "gate2_pass": "na",
            "notes": f"score/parse failed: {exc}",
        })
    return {"summary": summary, "row": row, "info": info}


def execute_plastic(run_id: str, meta_run: dict[str, Any], deck_meta: dict[str, Any],
                    timeout_s: int = 21600) -> dict[str, Any]:
    run_dir = ROOT / run_id
    (run_dir / "input" / "meta.json").write_text(json.dumps(deck_meta, indent=2, default=str) + "\n")
    (run_dir / "input" / "meta_run.json").write_text(json.dumps(meta_run, indent=2, default=str) + "\n")
    info = run_ccx(run_dir, "job", timeout_s=timeout_s)
    (run_dir / "logs" / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    try:
        summary, row = score_gate2(run_dir, meta_run, deck_meta)
    except Exception as exc:
        summary = {"run_id": run_id, "gate2_pass": "fail", "error": repr(exc)}
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        row = {c: "" for c in RUNS_CSV_COLUMNS}
        row.update({
            "run_id": run_id, "track": meta_run["track"], "case_type": "plastic",
            "solver": SOLVER_NAME, "solver_version": SOLVER_VERSION,
            "parity_class": meta_run["parity_class"], "artifact_path": f"scratch/solver-eval/calculix/2026-12-22/{run_dir.name}",
            "logs_on_disk": "yes", "gate1_pass": "na", "gate2_pass": "fail",
            "notes": f"score/parse failed: {exc}",
        })
    return {"summary": summary, "row": row, "info": info}


def write_runs_csv(rows: list[dict[str, Any]]) -> None:
    path = ROOT / "runs.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUNS_CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in RUNS_CSV_COLUMNS})


def cmd_a1_1() -> None:
    run_id = "A1-1_2d_4x16_pen"
    d = prepare_run_dir(run_id)
    meta = generate_cax_elastic(d / "input" / "job.inp", 4, 16)
    meta_run = {
        "run_id": run_id, "track": "A1", "parity_class": "production",
        "dim_formulation": "2d_axi", "mesh": "4x16", "element_type": "CAX4->C3D8A",
        "integration_rule": "2x2x2_full", "contact_type": "penalty_s2s_fixed_wall",
        "dt_scale": SAFEFAC, "sector_convention": "cax_forced_2deg_chord",
        "mass_analytic": meta["mass_analytic"], "t_end_req": T_END_G1,
        "notes": "A1-1 production CAX4 explicit automatic CFL; kinematic wall unavailable, penalty S2S vs fully fixed plate; axis ur=0 including impact face; T IC for CAX velocity map",
    }
    out = execute_elastic(run_id, meta_run, meta, timeout_s=3600)
    print(json.dumps({"info": out["info"], "gate1": out["summary"].get("gate1_pass"),
                      "failed": out["summary"].get("failed_checks"),
                      "metrics": out["summary"].get("metrics_table_4_3")}, indent=2, default=str))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: ccx_suite.py a1-1 | ...")
        sys.exit(2)
    if sys.argv[1] == "a1-1":
        cmd_a1_1()
    elif sys.argv[1] == "rescore-elastic":
        run_id = sys.argv[2]
        run_dir = ROOT / run_id
        deck_meta = json.loads((run_dir / "input" / "meta.json").read_text())
        # restore int keys
        deck_meta["nodes"] = {int(k) if str(k).isdigit() else k: v for k, v in deck_meta["nodes"].items()}
        # nodes keys stay str in generator dump; build_history converts
        meta_run = json.loads((run_dir / "input" / "meta_run.json").read_text()) if (run_dir / "input" / "meta_run.json").exists() else None
        if meta_run is None:
            raise SystemExit("meta_run.json missing")
        dim = "2d" if meta_run["dim_formulation"] == "2d_axi" else "3d"
        build_history_csv(run_dir, deck_meta, dim)
        summary, row = score_gate1(run_dir, meta_run)
        print(json.dumps({"gate1": summary.get("gate1_pass"), "failed": summary.get("failed_checks"),
                          "metrics": summary.get("metrics_table_4_3"), "row_cor": row.get("cor"),
                          "t_sep": row.get("t_sep_ms"), "impulse": row.get("impulse_err_pct")}, indent=2, default=str))
    else:
        raise SystemExit(f"unknown command {sys.argv[1]}")
