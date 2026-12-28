#!/usr/bin/env python3
"""Generate and execute Track C optional C3 3D 2-degree thin-wedge copper Taylor-rod parity check."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
from pathlib import Path

BASE = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
DOCKER_IMAGE = "ghcr.io/opencourant/opencourant:latest"


def write_copper_3d_wedge_starter(
    path: Path, nr: int = 12, nz: int = 96, R: float = 5.0, L: float = 40.0, angle_deg: float = 2.0
) -> None:
    """Write 3D thin-wedge (angle_deg) copper Taylor-rod starter deck (g, mm, ms).

    Geometry:
      - Axis at X = Y = 0, Z in [0, L]
      - Wedge theta in [0, angle_deg]:
          plane 0: theta = 0  (Y = 0, normal +Y)
          plane 1: theta = angle_deg (normal (-sin(a), cos(a), 0))
      - Inner ring (i=0): /PENTA6 (96 elements)
      - Outer rings (i=1..nr-1): /BRICK (11*96 = 1056 elements)
      - Property: /PROP/SOLID/1 with Isolid = 24 (HEPH, required for /PENTA6)
    """
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    lines: list[str] = []
    lines.append("#RADIOSS STARTER")
    lines.append(f"# Track C C3 3D {angle_deg:.1f}-deg wedge copper Taylor rod ({nr}x{nz}x1, Isolid=24)")
    lines.append("# Units: g, mm, ms -> N, MPa, mJ.")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/BEGIN")
    lines.append("ROD                                                                             ")
    lines.append("      2022         0")
    lines.append("                   g                  mm                  ms")
    lines.append("                   g                  mm                  ms")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/TITLE")
    lines.append(f"Track C copper Taylor rod 3D {angle_deg:.1f}deg wedge {nr}x{nz}x1")
    lines.append("/ANALY")
    lines.append("#    N2D3D             IPARITH      ISUB")
    lines.append("         0                   0         0")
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
    lines.append("rod_heph")
    lines.append("#   Isolid    Ismstr               Icpre               Inpts              Iframe                  dn")
    lines.append("        24         4                   0                   0                   1          0.00000000")
    lines.append("#                q_a                 q_b                   h")
    lines.append("          0.00000000          0.00000000          0.00000000")
    lines.append("#             dt_min")
    lines.append("          0.00000000")
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    # Local skew for theta = angle_deg symmetry plane:
    #   local X along radial (cos a, sin a, 0)
    #   local Y along normal (-sin a, cos a, 0)  -> constrain local Y (010 000)!
    lines.append("/SKEW/FIX/1")
    lines.append("wedge_face_theta")
    lines.append("#                 OX                  OY                  OZ")
    lines.append(f"{0.0:20.10f}{0.0:20.10f}{0.0:20.10f}")
    lines.append("#                 X1                  Y1                  Z1")
    lines.append(f"{ca:20.12f}{sa:20.12f}{0.0:20.12f}")
    lines.append("#                 X2                  Y2                  Z2")
    lines.append(f"{-sa:20.12f}{ca:20.12f}{0.0:20.12f}")

    # Node indexing:
    # Per axial level j in 0..nz:
    #   axis node:          node_axis(j)
    #   theta=0 nodes:      node_p0(j, i) for i in 1..nr
    #   theta=angle nodes:  node_p1(j, i) for i in 1..nr
    per_level = 1 + 2 * nr

    def n_axis(j: int) -> int:
        return j * per_level + 1

    def n_p0(j: int, i: int) -> int:
        return j * per_level + 1 + i

    def n_p1(j: int, i: int) -> int:
        return j * per_level + 1 + nr + i

    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/NODE")
    for j in range(nz + 1):
        z = L * j / nz
        lines.append(f"{n_axis(j):10d}{0.0:20.10f}{0.0:20.10f}{z:20.10f}")
        for i in range(1, nr + 1):
            r = R * i / nr
            lines.append(f"{n_p0(j, i):10d}{r:20.10f}{0.0:20.10f}{z:20.10f}")
        for i in range(1, nr + 1):
            r = R * i / nr
            lines.append(f"{n_p1(j, i):10d}{r * ca:20.10f}{r * sa:20.10f}{z:20.10f}")

    n_nodes = (nz + 1) * per_level
    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/PART/1")
    lines.append("rod")
    lines.append("         1         1         0")

    lines.append("/PENTA6/1")
    eid = 0
    for j in range(nz):
        eid += 1
        c = (n_axis(j), n_p0(j, 1), n_p1(j, 1), n_axis(j + 1), n_p0(j + 1, 1), n_p1(j + 1, 1))
        lines.append(f"{eid:10d}" + "".join(f"{n:10d}" for n in c))

    lines.append("/BRICK/1")
    for j in range(nz):
        for i in range(1, nr):
            eid += 1
            c = (
                n_p0(j, i),
                n_p0(j, i + 1),
                n_p1(j, i + 1),
                n_p1(j, i),
                n_p0(j + 1, i),
                n_p0(j + 1, i + 1),
                n_p1(j + 1, i + 1),
                n_p1(j + 1, i),
            )
            lines.append(f"{eid:10d}" + "".join(f"{n:10d}" for n in c))

    def emit_grnod(gid: int, title: str, nodes: list[int]) -> None:
        lines.append(f"/GRNOD/NODE/{gid}")
        lines.append(title)
        for k in range(0, len(nodes), 10):
            lines.append("".join(f"{n:10d}" for n in nodes[k : k + 10]))

    axis_nodes = [n_axis(j) for j in range(nz + 1)]
    p0_nodes = [n_p0(j, i) for j in range(nz + 1) for i in range(1, nr + 1)]
    p1_nodes = [n_p1(j, i) for j in range(nz + 1) for i in range(1, nr + 1)]
    all_nodes = list(range(1, n_nodes + 1))

    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    emit_grnod(1, "axis nodes r=0 including face node 1", axis_nodes)
    emit_grnod(2, "theta=0 symmetry plane nodes", p0_nodes)
    emit_grnod(3, "theta=angle symmetry plane nodes", p1_nodes)
    emit_grnod(4, "all nodes", all_nodes)

    lines.append("/BCS/1")
    lines.append("axis u_x = u_y = 0")
    lines.append("#  Tra rot   skew_ID  grnod_ID")
    lines.append("   110 000         0         1")
    lines.append("/BCS/2")
    lines.append("theta=0 plane u_y = 0")
    lines.append("#  Tra rot   skew_ID  grnod_ID")
    lines.append("   010 000         0         2")
    lines.append("/BCS/3")
    lines.append("theta=angle plane u_n = 0 (local Z in skew 1)")
    lines.append("#  Tra rot   skew_ID  grnod_ID")
    lines.append("   001 000         1         3")
    lines.append("/INIVEL/TRA/1")
    lines.append("impact velocity -150 mm/ms")
    lines.append("#                 Vx                  Vy                  Vz   Gnod_id   Skew_id")
    lines.append(f"{0.0:20.8f}{0.0:20.8f}{-150.0:20.8f}{4:10d}{0:10d}")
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
    lines.append("X         Y         Z         DX        DZ        VZ        ")
    lines.append("#    NODid     Iskew")
    for mn in (n_axis(0), n_p0(0, nr), n_axis(nz), n_p0(nz, nr)):
        lines.append(f"{mn:10d}{0:10d}")
    lines.append("/END")
    path.write_text("\n".join(lines) + "\n")


def write_copper_3d_wedge_engine(
    path: Path, dt_scale: float = 0.5, t_end: float = 0.40, dt_his: float = 0.001, dt_field: float = 0.01
) -> None:
    text = f"""#RADIOSS ENGINE
# Track C C3 3D 2-deg wedge parity check: t_end={t_end}, dt_his={dt_his}, dt_field={dt_field}, dt_scale={dt_scale}
#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|
/RUN/ROD/1
{t_end:20.6f}
/TFILE
#            dT_HIS
{dt_his:20.6f}
/ANIM/DT
#   TSTART     TFREQ
{0.0:10.4f}{dt_field:10.6f}
/ANIM/VECT/DISP
/ANIM/VECT/VEL
/ANIM/VECT/ACC
/ANIM/ELEM/EPSP
/ANIM/ELEM/VONM
/ANIM/ELEM/P
/ANIM/BRICK/TENS/STRESS
/H3D/DT
#   TSTART     TFREQ
{0.0:10.4f}{dt_field:10.6f}
/H3D/NODA/DIS
/H3D/NODA/VEL
/H3D/NODA/ACC
/H3D/SOLID/EPSP
/H3D/SOLID/VONM
/H3D/SOLID/P
/H3D/SOLID/TENS/STRESS
/DT
#   SCALE      TMIN
{dt_scale:10.4f}{0.0:10.4f}
/PRINT/-5000
/VERS/2022
"""
    path.write_text(text)


def main() -> None:
    run_id = "C3_copper_3d2deg_12x96x1_dt05"
    run_dir = BASE / run_id
    input_dir = run_dir / "input"
    logs_dir = run_dir / "logs"
    history_dir = run_dir / "history"
    fields_dir = run_dir / "fields"
    work_dir = run_dir / "_work"
    for d in (input_dir, logs_dir, history_dir, fields_dir, work_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    write_copper_3d_wedge_starter(input_dir / "ROD_0000.rad", angle_deg=2.0)
    write_copper_3d_wedge_engine(input_dir / "ROD_0001.rad", dt_scale=0.5, dt_his=0.001, dt_field=0.01)

    shutil.copy2(input_dir / "ROD_0000.rad", work_dir / "ROD_0000.rad")
    shutil.copy2(input_dir / "ROD_0001.rad", work_dir / "ROD_0001.rad")

    # Step A: run starter first to check zero errors and inspect initial critical timestep
    t0 = time.monotonic()
    res_s = subprocess.run(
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
            "export OMP_NUM_THREADS=4; /opt/OpenCourant/exec/starter_linuxa64_gf -i ROD_0000.rad -nt 4 > starter.stdout 2> starter.stderr",
        ],
        capture_output=True,
        text=True,
    )
    print(f"[{run_id}] starter exit={res_s.returncode} elapsed={time.monotonic()-t0:.2f}s")
    out0 = (work_dir / "ROD_0000.out").read_text() if (work_dir / "ROD_0000.out").exists() else ""
    for line in out0.splitlines():
        if any(k in line for k in ("ERROR", "WARNING", "MASS ", "TIME STEP", "RIGID WALL", "NUMBER OF NODES")):
            if "0000E" not in line and not line.strip().startswith("6.") and not line.strip().startswith("1.") and not line.strip().startswith("2."):
                print("  S:", line)
    if res_s.returncode != 0 or "0 ERROR(S)" not in out0:
        shutil.copy2(work_dir / "ROD_0000.out", logs_dir / "ROD_0000.out")
        raise SystemExit("Starter failed or reported errors; inspect logs/ROD_0000.out")

    # Step B: run engine (4 threads, 110s timeout per < 2 min guard)
    t1 = time.monotonic()
    cmd_e = (
        "set -e; "
        "export OMP_NUM_THREADS=2; "
        "/opt/OpenCourant/exec/engine_linuxa64_gf -i ROD_0001.rad -nt 2 > engine.stdout 2> engine.stderr; "
        "/opt/OpenCourant/exec/th_to_csv_linuxa64 RODT01 > th_to_csv.stdout 2> th_to_csv.stderr; "
        "for f in RODA001 RODA006 RODA011 RODA040 RODA041; do "
        "  if [ -f \"$f\" ]; then /opt/OpenCourant/exec/anim_to_vtk_linuxa64 \"$f\" > \"${f}.vtk\"; fi; "
        "done"
    )
    res_e = subprocess.run(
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
            cmd_e,
        ],
        capture_output=True,
        text=True,
        timeout=200,
    )
    print(f"[{run_id}] engine exit={res_e.returncode} elapsed={time.monotonic()-t1:.2f}s")
    if res_e.stderr:
        print("STDERR:", res_e.stderr[:1000])

    for name in ("ROD_0000.out", "ROD_0001.out", "starter.stdout", "starter.stderr", "engine.stdout", "engine.stderr", "th_to_csv.stdout", "th_to_csv.stderr"):
        p = work_dir / name
        if p.exists():
            shutil.move(str(p), str(logs_dir / name))
    for name in ("RODT01", "RODT01.csv"):
        p = work_dir / name
        if p.exists():
            shutil.move(str(p), str(history_dir / name))
    for p in sorted(work_dir.iterdir()):
        if p.name.startswith("RODA") or p.suffix in (".h3d", ".vtk"):
            shutil.move(str(p), str(fields_dir / p.name))
    shutil.rmtree(work_dir, ignore_errors=True)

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
    main()
