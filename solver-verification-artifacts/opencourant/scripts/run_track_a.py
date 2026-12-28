#!/usr/bin/env python3
"""Generate decks and execute Track A (2D Axisymmetric Elastic Screening Suite) on OpenCourant."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
DOCKER_IMAGE = "ghcr.io/opencourant/opencourant:latest"

# Canonical Gate 1 elastic rod parameters (g-mm-ms)
R_ROD = 5.0
L_ROD = 20.0
GAP_0 = 1.0
V0 = 10.0
E_MOD = 1000.0
NU = 0.3
RHO = 0.001
T_END = 0.80
DT_HIS = 0.0005


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    track: str
    parity_class: str  # "production" or "diagnostic"
    nr: int
    nz: int
    isolid: int = 2
    iframe: int = 1
    qa: float = 1.1
    qb: float = 0.05
    h: float = 0.1
    icontrol: int = 0
    dt_scale: float = 0.9
    tmin: float = 0.0
    contact_type: str = "rwall_plane"  # "rwall_plane" or "inter_type5"
    notes: str = ""


FAST_PATH_SPECS: list[RunSpec] = [
    RunSpec(
        run_id="A1-1_2d_4x16_kin",
        track="A1",
        parity_class="production",
        nr=4,
        nz=16,
        notes="Fast-path mesh ladder coarse (4x16), production defaults, kinematic RWALL, node 1 axis BC restored",
    ),
    RunSpec(
        run_id="A1-2_2d_8x32_kin",
        track="A1",
        parity_class="production",
        nr=8,
        nz=32,
        notes="Fast-path mesh ladder medium (8x32), production defaults, kinematic RWALL",
    ),
    RunSpec(
        run_id="A1-3_2d_16x64_kin",
        track="A1",
        parity_class="production",
        nr=16,
        nz=64,
        notes="Fast-path mesh ladder fine (16x64), production defaults, kinematic RWALL",
    ),
]

A1_4_SPEC = RunSpec(
    run_id="A1-4_2d_32x128_kin",
    track="A1",
    parity_class="production",
    nr=32,
    nz=128,
    notes="Mesh ladder finest (32x128), production defaults, kinematic RWALL",
)

DIAGNOSTIC_SPECS: list[RunSpec] = [
    RunSpec(
        run_id="A2-1_2d_4x16_nobv",
        track="A2",
        parity_class="diagnostic",
        nr=4,
        nz=16,
        qa=1.0e-6,
        qb=1.0e-6,
        notes="Bulk viscosity isolation (4x16, qa=qb=1e-6); diagnostic only",
    ),
    RunSpec(
        run_id="A2-2_2d_16x64_nobv",
        track="A2",
        parity_class="diagnostic",
        nr=16,
        nz=64,
        qa=1.0e-6,
        qb=1.0e-6,
        notes="Bulk viscosity isolation (16x64, qa=qb=1e-6); diagnostic only",
    ),
    RunSpec(
        run_id="A3-1_2d_16x64_h005",
        track="A3",
        parity_class="production",
        nr=16,
        nz=64,
        h=0.05,
        icontrol=0,
        notes="Reduced hourglass viscosity (16x64, h=0.05, Icontrol=0)",
    ),
    RunSpec(
        run_id="A3-2_2d_16x64_h1e6",
        track="A3",
        parity_class="diagnostic",
        nr=16,
        nz=64,
        h=1.0e-6,
        icontrol=0,
        tmin=1.0e-7,
        notes="Near-zero hourglass viscosity (16x64, h=1e-6, Icontrol=0, TMIN=1e-7 guard); diagnostic only, inspect C_cb and instability",
    ),
    RunSpec(
        run_id="A3-3_2d_4x16_iframe2",
        track="A3",
        parity_class="production",
        nr=4,
        nz=16,
        iframe=2,
        notes="Corotational frame (4x16, Iframe=2)",
    ),
    RunSpec(
        run_id="A4-2_2d_4x16_dt05",
        track="A4",
        parity_class="production",
        nr=4,
        nz=16,
        dt_scale=0.5,
        notes="CFL time-step scale sensitivity (4x16, DT SCALE=0.5)",
    ),
    RunSpec(
        run_id="A5-3_2d_4x16_type5",
        track="A5",
        parity_class="production",
        nr=4,
        nz=16,
        contact_type="inter_type5",
        notes="Penalty node-to-surface /INTER/TYPE5 against fixed rigid QUAD wall (Z in [-1.25, 0]); verifies r-weighted impulse in N2D3D=1",
    ),
]

ALL_SPECS = {s.run_id: s for s in (FAST_PATH_SPECS + [A1_4_SPEC] + DIAGNOSTIC_SPECS)}


def fmt_int_list(ids: list[int], per_line: int = 10) -> str:
    lines = []
    for k in range(0, len(ids), per_line):
        chunk = ids[k : k + per_line]
        lines.append("".join(f"{nid:10d}" for nid in chunk))
    return "\n".join(lines)


def fmt_f20(val: float) -> str:
    if val == 0.0:
        return f"{0.0:20.1f}"
    if abs(val) < 1e-3 or abs(val) >= 1e6:
        return f"{val:20.6e}"
    return f"{val:20.10g}"


def generate_starter_deck(spec: RunSpec) -> str:
    nr, nz = spec.nr, spec.nz
    dr = R_ROD / nr
    dz = L_ROD / nz

    def rod_nid(i: int, j: int) -> int:
        return j * (nr + 1) + i + 1

    n_rod_nodes = (nr + 1) * (nz + 1)
    n_rod_elems = nr * nz

    lines: list[str] = [
        "#RADIOSS STARTER",
        f"# Track A run: {spec.run_id} ({nr}x{nz}, {spec.contact_type})",
        "# Units: g, mm, ms. Y = radial r, Z = axial z.",
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/BEGIN",
        "ROD                                                                             ",
        "      2022         0",
        "                   g                  mm                  ms",
        "                   g                  mm                  ms",
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/TITLE",
        f"Elastic rod bounce {spec.run_id}",
        "/ANALY",
        "#    N2D3D             IPARITH      ISUB",
        "         1                   0         0",
        "/SPMD",
        "#   DOMDEC     Nproc              Dkword             Nthread",
        "         0         0                   0                   1",
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/MAT/ELAST/1",
        "rubbery",
        "#              RHO             RHO_ref",
        f"{fmt_f20(RHO)}{fmt_f20(0.0)}",
        "#                  E                  nu",
        f"{fmt_f20(E_MOD)}{fmt_f20(NU)}",
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/PROP/SOLID/1",
        "rod",
        "#   Isolid    Ismstr      Iale     Icpre  Itetra10     Inpts   Itetra4    Iframe                  Dn",
        f"{spec.isolid:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{spec.iframe:10d}{fmt_f20(0.0)}",
        "#                 qa                  qb                   h              Lambda                  Mu",
        f"{fmt_f20(spec.qa)}{fmt_f20(spec.qb)}{fmt_f20(spec.h)}{fmt_f20(0.0)}{fmt_f20(0.0)}",
        "#         deltaT_min   Istrain      Ihkt",
        f"{fmt_f20(0.0)}{0:10d}{0:10d}",
    ]

    if spec.contact_type == "inter_type5":
        # Fixed rigid QUAD wall plate: Z in [-1.25, 0.0], r in [0.0, 6.25] (5 quads of 1.25 x 1.25)
        lines += [
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/MAT/ELAST/2",
            "wall_mat",
            "#              RHO             RHO_ref",
            f"{fmt_f20(RHO)}{fmt_f20(0.0)}",
            "#                  E                  nu",
            f"{fmt_f20(E_MOD)}{fmt_f20(NU)}",
            "/PROP/SOLID/2",
            "wall_prop",
            "#   Isolid    Ismstr      Iale     Icpre  Itetra10     Inpts   Itetra4    Iframe                  Dn",
            f"{2:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{1:10d}{fmt_f20(0.0)}",
            "#                 qa                  qb                   h              Lambda                  Mu",
            f"{fmt_f20(1.1)}{fmt_f20(0.05)}{fmt_f20(0.1)}{fmt_f20(0.0)}{fmt_f20(0.0)}",
            "#         deltaT_min   Istrain      Ihkt",
            f"{fmt_f20(0.0)}{0:10d}{0:10d}",
        ]

    # Nodes
    lines += [
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/NODE",
    ]
    for j in range(nz + 1):
        z = GAP_0 + j * dz
        for i in range(nr + 1):
            y = i * dr
            nid = rod_nid(i, j)
            lines.append(f"{nid:10d}{0.0:20.10g}{y:20.10g}{z:20.10g}")

    wall_nodes_bot: list[int] = []
    wall_nodes_top: list[int] = []
    wall_all_nodes: list[int] = []
    if spec.contact_type == "inter_type5":
        n_wall_r = 5  # y = 0, 1.25, 2.5, 3.75, 5.0, 6.25 (wider than rod R=5.0)
        dy_w = 1.25
        next_nid = n_rod_nodes + 1
        # Bottom row z = -1.25
        for i in range(n_wall_r + 1):
            nid = next_nid
            next_nid += 1
            wall_nodes_bot.append(nid)
            wall_all_nodes.append(nid)
            lines.append(f"{nid:10d}{0.0:20.10g}{i * dy_w:20.10g}{-1.25:20.10g}")
        # Top row z = 0.0
        for i in range(n_wall_r + 1):
            nid = next_nid
            next_nid += 1
            wall_nodes_top.append(nid)
            wall_all_nodes.append(nid)
            lines.append(f"{nid:10d}{0.0:20.10g}{i * dy_w:20.10g}{0.0:20.10g}")

    # Rod part & quads
    lines += [
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/PART/1",
        "rod",
        "         1         1         0",
        "/QUAD/1",
    ]
    eid = 1
    for j in range(nz):
        for i in range(nr):
            n1 = rod_nid(i, j)
            n2 = rod_nid(i + 1, j)
            n3 = rod_nid(i + 1, j + 1)
            n4 = rod_nid(i, j + 1)
            lines.append(f"{eid:10d}{n1:10d}{n2:10d}{n3:10d}{n4:10d}")
            eid += 1

    if spec.contact_type == "inter_type5":
        lines += [
            "/PART/2",
            "rigid_wall",
            "         2         2         0",
            "/QUAD/2",
        ]
        for i in range(len(wall_nodes_bot) - 1):
            n1 = wall_nodes_bot[i]
            n2 = wall_nodes_bot[i + 1]
            n3 = wall_nodes_top[i + 1]
            n4 = wall_nodes_top[i]
            lines.append(f"{eid:10d}{n1:10d}{n2:10d}{n3:10d}{n4:10d}")
            eid += 1

    # Node groups & BCs (Audit 4: ALL axis nodes r=0 including node 1 constrained u_r = 0!)
    axis_nodes = [rod_nid(0, j) for j in range(nz + 1)]
    all_rod_nodes = list(range(1, n_rod_nodes + 1))
    face_nodes = [rod_nid(i, 0) for i in range(nr + 1)]
    mid_j = nz // 2
    mid_nodes = [rod_nid(i, mid_j) for i in range(nr + 1)]

    lines += [
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/GRNOD/NODE/1",
        "center line (all axis nodes including impact face node 1)",
        fmt_int_list(axis_nodes),
        "/GRNOD/NODE/2",
        "whole rod",
        fmt_int_list(all_rod_nodes),
        "/GRNOD/NODE/3",
        "impact face nodes",
        fmt_int_list(face_nodes),
        "/BCS/1",
        "hold the center line (u_r = 0 on all r=0 including node 1)",
        "#  Tra rot   skew_ID  grnod_ID",
        "   010 000         0         1",
        "/BCS/2",
        "keep the slice flat (u_x = 0)",
        "#  Tra rot   skew_ID  grnod_ID",
        "   100 000         0         2",
        "/INIVEL/TRA/1",
        "throw at the wall",
        "#                 Vx                  Vy                  Vz   Gnod_id   Skew_id",
        f"{fmt_f20(0.0)}{fmt_f20(0.0)}{fmt_f20(-V0)}{2:10d}{0:10d}",
    ]

    if spec.contact_type == "rwall_plane":
        # D_search = 1.1 captures ONLY row j=0 (z=1.0) for all meshes up to 32x128 (row j=1 >= 1.15625)
        lines += [
            "/RWALL/PLANE/1",
            "wall",
            "#  node_ID     Slide grnod_ID1 grnod_ID2",
            "         0         0         0         0",
            "#           D_search                fric            Diameter                ffac       ifq",
            f"{fmt_f20(1.1)}{fmt_f20(0.0)}{fmt_f20(0.0)}{fmt_f20(0.0)}{0:10d}",
            "#                 XM                  YM                  ZM",
            f"{fmt_f20(0.0)}{fmt_f20(0.0)}{fmt_f20(0.0)}",
            "#                XM1                 YM1                 ZM1",
            f"{fmt_f20(0.0)}{fmt_f20(0.0)}{fmt_f20(1.0)}",
        ]
    elif spec.contact_type == "inter_type5":
        # Fix all wall nodes with /BCS 111 111
        # In 2D (N2D3D=1), /INTER/TYPE5 main surface uses /LINE/SEG or /SURF/SEG with 2-node edges along Z=0
        seg_lines = []
        for i in range(len(wall_nodes_top) - 1):
            seg_lines.append(f"{i + 1:10d}{wall_nodes_top[i]:10d}{wall_nodes_top[i + 1]:10d}")
        lines += [
            "/GRNOD/NODE/4",
            "fixed rigid wall nodes",
            fmt_int_list(wall_all_nodes),
            "/BCS/3",
            "fix rigid wall completely",
            "#  Tra rot   skew_ID  grnod_ID",
            "   111 111         0         4",
            "/SURF/SEG/1",
            "wall_top_segments",
            *seg_lines,
            "/INTER/TYPE5/1",
            "rod_to_wall_type5",
            "# grnd_IDs  surf_IDm                                              Ibag      Idel",
            f"{3:10d}{1:10d}{'':40s}{0:10d}{0:10d}",
            "#              Stfac                Fric                 Gap              Tstart               Tstop",
            f"{fmt_f20(1.0)}{fmt_f20(0.0)}{fmt_f20(0.0)}{fmt_f20(0.0)}{fmt_f20(0.0)}",
            "#      IBC                 IRm    Inacti",
            f"{'':7s}000{'':10s}{0:10d}{0:10d}",
            "#    Ifric    Ifiltr               Xfreq             sens_ID               Ptlim",
            f"{0:10d}{0:10d}{fmt_f20(0.0)}{'':10s}{0:10d}{fmt_f20(0.0)}",
        ]
    else:
        raise ValueError(f"Unsupported contact_type: {spec.contact_type}")

    # Mandatory Section 3.1 time histories
    lines += [
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/TH/NODE/1",
        "face_vz",
        "#     var1",
        "VZ        ",
        "#  node_ID   skew_ID node_name",
    ]
    for i, nid in enumerate(face_nodes):
        lines.append(f"{nid:10d}{0:10d}face_r{i:02d}")

    lines += [
        "/TH/NODE/2",
        "mid_vz",
        "#     var1",
        "VZ        ",
        "#  node_ID   skew_ID node_name",
    ]
    for i, nid in enumerate(mid_nodes):
        lines.append(f"{nid:10d}{0:10d}mid_r{i:02d}")

    # Audit 4 node-1 DOF verification sensor (checks if Warning 312 dropped u_r=0 or u_x=0 on node 1)
    lines += [
        "/TH/NODE/3",
        "axis_chk",
        "#     var1      var2      var3",
        "DY        VY        DX        ",
        "#  node_ID   skew_ID node_name",
        f"{1:10d}{0:10d}axis_n1",
    ]

    # Part history
    lines += [
        "/TH/PART/4",
        "rod energy",
        "#     var1      var2      var3",
        "IE        KE        MASS      ",
        "#     Obj1",
        "         1",
    ]

    # Wall / interface history
    if spec.contact_type == "rwall_plane":
        lines += [
            "/TH/RWALL/5",
            "wall push",
            "#     var1",
            "FNZ       ",
            "#     Obj1",
            "         1",
        ]
    else:
        lines += [
            "/TH/INTER/5",
            "wall inter",
            "#     var1",
            "FNZ       ",
            "#     Obj1",
            "         1",
        ]

    lines.append("/END")
    return "\n".join(lines) + "\n"


def generate_engine_deck(spec: RunSpec) -> str:
    return "\n".join(
        [
            "#RADIOSS ENGINE",
            f"# Track A run: {spec.run_id}",
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/RUN/ROD/1",
            f"{T_END:20.6f}",
            "/TFILE",
            "#            dT_HIS",
            f"{DT_HIS:20.6f}",
            "/ANIM/DT",
            "#   TSTART     TFREQ",
            "       0.0      0.20",
            "/DT",
            "#   SCALE      TMIN",
            f"{spec.dt_scale:10.4f}{spec.tmin:10.3e}" if spec.tmin > 0 else f"{spec.dt_scale:10.4f}       0.0",
            "/PRINT/-100",
            "/VERS/2022",
            "",
        ]
    )


def execute_run(spec: RunSpec) -> dict:
    run_dir = BASE_DIR / spec.run_id
    input_dir = run_dir / "input"
    logs_dir = run_dir / "logs"
    hist_dir = run_dir / "history"
    work_dir = run_dir / "_work"

    for d in (input_dir, logs_dir, hist_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Clean stale artifacts in _work
    for p in work_dir.iterdir():
        if p.is_file():
            p.unlink()

    starter_rad = generate_starter_deck(spec)
    engine_rad = generate_engine_deck(spec)

    (input_dir / "ROD_0000.rad").write_text(starter_rad)
    (input_dir / "ROD_0001.rad").write_text(engine_rad)
    (work_dir / "ROD_0000.rad").write_text(starter_rad)
    (work_dir / "ROD_0001.rad").write_text(engine_rad)

    cmd = [
        "docker",
        "run",
        "--rm",
        "-e",
        "OMP_NUM_THREADS=1",
        "-v",
        f"{work_dir}:/work",
        "-w",
        "/work",
        "--entrypoint",
        "/bin/bash",
        DOCKER_IMAGE,
        "-c",
        (
            "set -uo pipefail; "
            "starter -i ROD_0000.rad -nt 1 > starter.stdout 2> starter.stderr; "
            "s_rc=$?; if [ $s_rc -ne 0 ]; then exit $s_rc; fi; "
            "engine -i ROD_0001.rad -nt 1 > engine.stdout 2> engine.stderr; "
            "e_rc=$?; "
            "if [ -f RODT01 ]; then th_to_csv_linuxa64 RODT01 > th_to_csv.stdout 2> th_to_csv.stderr; fi; "
            "exit $e_rc"
        ),
    ]

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    elapsed = time.monotonic() - t0

    # Copy outputs to canonical directories
    for fname in ("ROD_0000.out", "ROD_0001.out", "starter.stdout", "starter.stderr", "engine.stdout", "engine.stderr", "th_to_csv.stdout", "th_to_csv.stderr"):
        src = work_dir / fname
        if src.exists():
            shutil.copy2(src, logs_dir / fname)

    for fname in ("RODT01", "RODT01.csv"):
        src = work_dir / fname
        if src.exists():
            shutil.copy2(src, hist_dir / fname)

    # Remove scratch _work directory (all inputs, logs, and history are permanently archived)
    shutil.rmtree(work_dir, ignore_errors=True)

    result = {
        "run_id": spec.run_id,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed, 3),
        "stderr": proc.stderr.strip(),
        "stdout": proc.stdout.strip(),
    }
    print(f"[{spec.run_id}] rc={proc.returncode} elapsed={elapsed:.2f}s", flush=True)
    if proc.returncode != 0:
        print(f"  STDERR: {proc.stderr}", file=sys.stderr, flush=True)
        for lf in ("starter.stderr", "engine.stderr", "th_to_csv.stderr"):
            p = logs_dir / lf
            if p.exists() and p.read_text().strip():
                print(f"  {lf}: {p.read_text().strip()[:600]}", file=sys.stderr, flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Run IDs or presets: fast_path, diagnostics, a1_4, all")
    args = parser.parse_args()

    selected: list[RunSpec] = []
    for token in args.runs:
        if token == "fast_path":
            selected.extend(FAST_PATH_SPECS)
        elif token == "diagnostics":
            selected.extend(DIAGNOSTIC_SPECS)
        elif token == "a1_4":
            selected.append(A1_4_SPEC)
        elif token == "all":
            selected.extend(FAST_PATH_SPECS + [A1_4_SPEC] + DIAGNOSTIC_SPECS)
        elif token in ALL_SPECS:
            selected.append(ALL_SPECS[token])
        else:
            raise SystemExit(f"Unknown run token: {token}")

    for spec in selected:
        execute_run(spec)


if __name__ == "__main__":
    main()
