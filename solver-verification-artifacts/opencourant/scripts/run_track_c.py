#!/usr/bin/env python3
"""Generate and execute Track C (C1, C2-1) OpenCourant 2D axisymmetric copper Taylor-rod runs."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

BASE = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
DOCKER_IMAGE = "ghcr.io/opencourant/opencourant:latest"


def write_copper_2d_starter(path: Path, nr: int = 12, nz: int = 96, R: float = 5.0, L: float = 40.0) -> None:
    """Write 2D axisymmetric copper Taylor-rod starter deck (g, mm, ms).

    Matches dataset.toml / problem.py and review-only/copper-rod/ROD_0000.rad:
      - E = 124,000 MPa, nu = 0.34, rho = 8.96e-3 g/mm^3
      - J2 linear hardening: sigma0 = 200 MPa, H = 500 MPa (n = 1.0)
      - v0 = 150 mm/ms in -Z
      - ALL axis nodes (r = 0), INCLUDING node 1 at impact face z = 0, radially constrained (u_y = 0)
      - Frictionless rigid wall /RWALL/PLANE/1 at z = 0, normal +Z
      - Time history: /TH/PART/1 (IE, KE, MASS), /TH/RWALL/2 (FNX, FNY, FNZ, FTZ),
        and /TH/NODE/3 on 3 monitor nodes (node 1 axis face, node 13 rim face, node 1249 rear axis)
    """
    lines: list[str] = []
    lines.append("#RADIOSS STARTER")
    lines.append("# Track C canonical 2D axisymmetric copper Taylor rod (12x96)")
    lines.append("# Units: g, mm, ms -> N, MPa, mJ. Y = radial r, Z = axial z.")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/BEGIN")
    lines.append("ROD                                                                             ")
    lines.append("      2022         0")
    lines.append("                   g                  mm                  ms")
    lines.append("                   g                  mm                  ms")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/TITLE")
    lines.append("Track C copper Taylor rod 12x96 2D axisymmetric")
    lines.append("/ANALY")
    lines.append("#    N2D3D             IPARITH      ISUB")
    lines.append("         1                   0         0")
    lines.append("/SPMD")
    lines.append("#   DOMDEC     Nproc              Dkword             Nthread")
    lines.append("         0         0                   0                   1")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/MAT/PLAS_JOHNS/1")
    lines.append("copper")
    lines.append("#              RHO_I")
    lines.append(f"{0.00896:20.8f}{0.0:20.8f}")
    lines.append("#                  E                  Nu     Iflag")
    lines.append(f"{124000.0:20.8f}{0.34:20.8f}{0:10d}")
    lines.append("#                  a                   b                   n           EPS_p_max            SIG_max0")
    lines.append(f"{200.0:20.8f}{500.0:20.8f}{1.0:20.8f}{0.0:20.8f}{0.0:20.8f}")
    lines.append("#                  c           EPS_DOT_0       ICC   Fsmooth               F_cut               Chard")
    lines.append(f"{0.0:20.8f}{0.0:20.8f}{0:10d}{0:10d}{0.0:20.8f}{0.0:20.8f}")
    lines.append("#                  m              T_melt              rhoC_p                 T_r")
    lines.append(f"{0.0:20.8f}{0.0:20.8f}{0.0:20.8f}{0.0:20.8f}")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/PROP/SOLID/1")
    lines.append("rod")
    lines.append("#   Isolid    Ismstr               Icpre               Inpts              Iframe                  dn")
    lines.append("         0         0          0.00000000          0.00000000          0.00000000          0.00000000")
    lines.append("#                q_a                 q_b                   h")
    lines.append("          0.00000000          0.00000000          0.00000000")
    lines.append("#             dt_min")
    lines.append("          0.00000000")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/NODE")
    nid = 0
    for j in range(nz + 1):
        z = L * j / nz
        for i in range(nr + 1):
            r = R * i / nr
            nid += 1
            lines.append(f"{nid:10d}{0.0:20.8f}{r:20.8f}{z:20.8f}")

    n_nodes = (nr + 1) * (nz + 1)
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/PART/1")
    lines.append("rod")
    lines.append("         1         1         0")
    lines.append("/QUAD/1")
    eid = 0
    for j in range(nz):
        for i in range(nr):
            eid += 1
            n1 = j * (nr + 1) + i + 1
            n2 = n1 + 1
            n3 = n2 + (nr + 1)
            n4 = n1 + (nr + 1)
            lines.append(f"{eid:10d}{n1:10d}{n2:10d}{n3:10d}{n4:10d}")

    def emit_grnod(gid: int, title: str, nodes: list[int]) -> None:
        lines.append(f"/GRNOD/NODE/{gid}")
        lines.append(title)
        for k in range(0, len(nodes), 10):
            lines.append("".join(f"{n:10d}" for n in nodes[k : k + 10]))

    axis_nodes = [j * (nr + 1) + 1 for j in range(nz + 1)]
    all_nodes = list(range(1, n_nodes + 1))

    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    emit_grnod(1, "center line including impact face node 1", axis_nodes)
    emit_grnod(2, "whole rod", all_nodes)

    lines.append("/BCS/1")
    lines.append("hold center line u_r = 0")
    lines.append("#  Tra rot   skew_ID  grnod_ID")
    lines.append("   010 000         0         1")
    lines.append("/BCS/2")
    lines.append("keep 2D slice flat u_x = 0")
    lines.append("#  Tra rot   skew_ID  grnod_ID")
    lines.append("   100 000         0         2")
    lines.append("/INIVEL/TRA/1")
    lines.append("impact velocity -150 mm/ms")
    lines.append("#                 Vx                  Vy                  Vz   Gnod_id   Skew_id")
    lines.append(f"{0.0:20.8f}{0.0:20.8f}{-150.0:20.8f}{2:10d}{0:10d}")
    lines.append("/RWALL/PLANE/1")
    lines.append("wall")
    lines.append("#  node_ID     Slide grnod_ID1 grnod_ID2")
    lines.append("         0         0         0         0")
    lines.append("#           D_search                fric            Diameter                ffac       ifq")
    lines.append("          0.20000000          0.00000000          0.00000000          0.00000000         0")
    lines.append("#                 XM                  YM                  ZM")
    lines.append("          0.00000000          0.00000000          0.00000000")
    lines.append("#                XM1                 YM1                 ZM1")
    lines.append("          0.00000000          0.00000000          1.00000000")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/TH/PART/1")
    lines.append("rod energy")
    lines.append("#     var1      var2      var3")
    lines.append("IE        KE        MASS      ")
    lines.append("#     Obj1")
    lines.append("         1")
    lines.append("/TH/RWALL/2")
    lines.append("wall reaction")
    lines.append("#     var1      var2      var3      var4")
    lines.append("FNX       FNY       FNZ       FTZ       ")
    lines.append("#     Obj1")
    lines.append("         1")
    lines.append("/TH/NODE/3")
    lines.append("key nodes")
    lines.append("#     var1      var2      var3      var4      var5      var6")
    lines.append("Y         Z         DY        DZ        VY        VZ        ")
    lines.append("#    NODid     Iskew")
    # Node 1: axis impact face; Node nr+1 (13): outer rim impact face; Node nz*(nr+1)+1 (1249): rear axis; Node n_nodes (1261): rear rim
    for mn in (1, nr + 1, nz * (nr + 1) + 1, n_nodes):
        lines.append(f"{mn:10d}{0:10d}")
    lines.append("/END")
    path.write_text("\n".join(lines) + "\n")


def write_copper_2d_engine(path: Path, dt_scale: float = 0.5, t_end: float = 0.40, dt_out: float = 0.001) -> None:
    """Write engine deck requesting full StructBench contract cadence in T01, ANIM, and H3D."""
    text = f"""#RADIOSS ENGINE
# Track C canonical contract cadence: t_end={t_end} ms, dt_out={dt_out} ms, dt_scale={dt_scale}
#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|
/RUN/ROD/1
{t_end:20.6f}
/TFILE
#            dT_HIS
{dt_out:20.6f}
/ANIM/DT
#   TSTART     TFREQ
{0.0:10.4f}{dt_out:10.6f}
/ANIM/VECT/DISP
/ANIM/VECT/VEL
/ANIM/VECT/ACC
/ANIM/ELEM/EPSP
/ANIM/ELEM/VONM
/ANIM/ELEM/P
/ANIM/ELEM/SIGX
/ANIM/ELEM/SIGY
/ANIM/ELEM/SIGZ
/ANIM/ELEM/SIGXY
/ANIM/ELEM/SIGYZ
/ANIM/ELEM/SIGZX
/H3D/DT
#   TSTART     TFREQ
{0.0:10.4f}{dt_out:10.6f}
/H3D/NODA/DIS
/H3D/NODA/VEL
/H3D/NODA/ACC
/H3D/QUAD/EPSP
/H3D/QUAD/VONM
/H3D/QUAD/P
/H3D/QUAD/SIGX
/H3D/QUAD/SIGY
/H3D/QUAD/SIGZ
/H3D/QUAD/SIGXY
/H3D/QUAD/TENS/STRESS
/DT
#   SCALE      TMIN
{dt_scale:10.4f}{0.0:10.4f}
/PRINT/-500
/VERS/2022
"""
    path.write_text(text)


def run_case(run_id: str, dt_scale: float) -> None:
    run_dir = BASE / run_id
    input_dir = run_dir / "input"
    logs_dir = run_dir / "logs"
    history_dir = run_dir / "history"
    fields_dir = run_dir / "fields"
    work_dir = run_dir / "_work"

    for d in (input_dir, logs_dir, history_dir, fields_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    write_copper_2d_starter(input_dir / "ROD_0000.rad")
    write_copper_2d_engine(input_dir / "ROD_0001.rad", dt_scale=dt_scale)

    shutil.copy2(input_dir / "ROD_0000.rad", work_dir / "ROD_0000.rad")
    shutil.copy2(input_dir / "ROD_0001.rad", work_dir / "ROD_0001.rad")

    cmd_in_container = (
        "set -e; "
        "export OMP_NUM_THREADS=2; "
        "/opt/OpenCourant/exec/starter_linuxa64_gf -i ROD_0000.rad -nt 2 > starter.stdout 2> starter.stderr; "
        "/opt/OpenCourant/exec/engine_linuxa64_gf -i ROD_0001.rad -nt 2 > engine.stdout 2> engine.stderr; "
        "/opt/OpenCourant/exec/th_to_csv_linuxa64 RODT01 > th_to_csv.stdout 2> th_to_csv.stderr; "
        "for f in RODA001 RODA050 RODA100 RODA200 RODA400 RODA401; do "
        "  if [ -f \"$f\" ]; then /opt/OpenCourant/exec/anim_to_vtk_linuxa64 \"$f\" > \"${f}.vtk\"; fi; "
        "done"
    )
    t0 = time.monotonic()
    res = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{work_dir}:/work",
            "-w",
            "/work",
            DOCKER_IMAGE,
            "bash",
            "-c",
            cmd_in_container,
        ],
        capture_output=True,
        text=True,
    )
    elapsed = time.monotonic() - t0
    print(f"[{run_id}] docker exit={res.returncode} elapsed={elapsed:.2f}s")
    if res.stdout:
        print("STDOUT:", res.stdout[:1000])
    if res.stderr:
        print("STDERR:", res.stderr[:1000])

    # Organize outputs into canonical layout
    for name in ("ROD_0000.out", "ROD_0001.out", "starter.stdout", "starter.stderr", "engine.stdout", "engine.stderr", "th_to_csv.stdout", "th_to_csv.stderr"):
        p = work_dir / name
        if p.exists():
            shutil.move(str(p), str(logs_dir / name))

    for name in ("RODT01", "RODT01.csv"):
        p = work_dir / name
        if p.exists():
            shutil.move(str(p), str(history_dir / name))

    # Move field files (RODA*, *.vtk, *.h3d)
    for p in sorted(work_dir.iterdir()):
        if p.name.startswith("RODA") or p.suffix in (".h3d", ".vtk"):
            shutil.move(str(p), str(fields_dir / p.name))

    # Clean up restart files and copies of rad decks inside _work
    shutil.rmtree(work_dir, ignore_errors=True)

    # Print summary of created files
    anim_files = sorted(p for p in fields_dir.iterdir() if p.name.startswith("RODA") and p.suffix == "")
    vtk_files = sorted(p for p in fields_dir.iterdir() if p.suffix == ".vtk")
    h3d_files = sorted(p for p in fields_dir.iterdir() if p.suffix == ".h3d")
    total_fields_mb = sum(p.stat().st_size for p in fields_dir.iterdir()) / (1024 * 1024)
    print(
        f"[{run_id}] anim_count={len(anim_files)} (first={anim_files[0].name if anim_files else None}, last={anim_files[-1].name if anim_files else None}), "
        f"vtk_count={len(vtk_files)}, h3d_files={[p.name + f' ({p.stat().st_size/1048576:.2f}MB)' for p in h3d_files]}, "
        f"total_fields={total_fields_mb:.2f}MB"
    )


if __name__ == "__main__":
    run_case("C1_copper_2d_12x96_dt05", dt_scale=0.5)
    run_case("C2-1_copper_2d_12x96_dt025", dt_scale=0.25)
