#!/usr/bin/env python3
"""Generate and execute OpenCourant Track B (3D Thin Axisymmetric Wedge) runs."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
DOCKER_IMAGE = "ghcr.io/opencourant/opencourant:latest"

# Problem constants (Section 1.1 of SOLVER_VERIFICATION.md, g-mm-ms)
R_MM = 5.0
L_MM = 20.0
Z0_MM = 1.0
V0_MM_MS = 10.0
E_MPA = 1000.0
NU = 0.3
RHO_G_MM3 = 0.001
T_END_MS = 0.80
DT_HIS_MS = 0.0005


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    angle_deg: float
    nr: int
    nz: int
    contact: str  # "rwall" or "type7"
    qa: float = 1.1
    qb: float = 0.05
    dn: float = 0.01
    dt_scale: float = 0.9
    vis_s: float = 1.0e-10
    stfac: float = 1.0
    gapmin: float = 0.02
    plate_rho: float = 0.0078
    plate_e: float = 210000.0
    plate_thick: float = 0.04
    parity_class: str = "production"
    notes: str = ""


def fmt_int(val: int) -> str:
    return f"{val:10d}"


def fmt_flt(val: float) -> str:
    if val == 0.0:
        return f"{'0':>20s}"
    s = f"{val:.12g}"
    if len(s) > 20:
        s = f"{val:.10e}"
    return f"{s:>20s}"


def fmt_grnod_lines(node_ids: list[int]) -> list[str]:
    lines = []
    for k in range(0, len(node_ids), 10):
        chunk = node_ids[k : k + 10]
        lines.append("".join(fmt_int(n) for n in chunk))
    return lines


def build_decks(spec: RunSpec) -> tuple[str, str, dict]:
    """Build ROD_0000.rad and ROD_0001.rad for a 3D thin axisymmetric wedge."""
    nr = spec.nr
    nz = spec.nz
    dtheta = math.radians(spec.angle_deg)
    c_th = math.cos(dtheta)
    s_th = math.sin(dtheta)

    dr = R_MM / nr
    dz = L_MM / nz

    # Node indexing:
    # For each axial station j in 0..nz (z = Z0 + j * dz):
    #   i = 0 (axis, r = 0): single node O(j)
    #   i = 1..nr:
    #     face A (theta = 0):      A(i, j) = (r_i, 0, z_j)
    #     face B (theta = dtheta): B(i, j) = (r_i * cos, r_i * sin, z_j)
    nodes: list[tuple[int, float, float, float]] = []
    axis_id: dict[int, int] = {}
    face_a_id: dict[tuple[int, int], int] = {}
    face_b_id: dict[tuple[int, int], int] = {}

    nid = 1
    for j in range(nz + 1):
        z = Z0_MM + j * dz
        axis_id[j] = nid
        nodes.append((nid, 0.0, 0.0, z))
        nid += 1
        for i in range(1, nr + 1):
            r = i * dr
            face_a_id[(i, j)] = nid
            nodes.append((nid, r, 0.0, z))
            nid += 1
            face_b_id[(i, j)] = nid
            nodes.append((nid, r * c_th, r * s_th, z))
            nid += 1

    rod_node_ids = [n[0] for n in nodes]
    axis_nodes = [axis_id[j] for j in range(nz + 1)]
    face_a_nodes = [face_a_id[(i, j)] for j in range(nz + 1) for i in range(1, nr + 1)]
    face_b_nodes = [face_b_id[(i, j)] for j in range(nz + 1) for i in range(1, nr + 1)]

    # Impact face nodes (j = 0)
    impact_face_nodes = [axis_id[0]]
    for i in range(1, nr + 1):
        impact_face_nodes.append(face_a_id[(i, 0)])
        impact_face_nodes.append(face_b_id[(i, 0)])

    # Sensor nodes along theta = 0 face at impact face (j = 0) and mid-rod (j = nz // 2)
    j_mid = nz // 2
    assert abs((Z0_MM + j_mid * dz) - (Z0_MM + 0.5 * L_MM)) < 1.0e-12
    face_sensor_nodes = [axis_id[0]] + [face_a_id[(i, 0)] for i in range(1, nr + 1)]
    mid_sensor_nodes = [axis_id[j_mid]] + [face_a_id[(i, j_mid)] for i in range(1, nr + 1)]

    # Elements:
    # Inner ring (i = 0 -> 1): /PENTA6 with CCW bottom face (O, A1, B1) -> +Z top face
    penta_elems: list[tuple[int, int, int, int, int, int, int]] = []
    # Outer rings (i = 1..nr-1): /BRICK with CCW bottom face (A_i, A_{i+1}, B_{i+1}, B_i) -> +Z top face
    brick_elems: list[tuple[int, int, int, int, int, int, int, int, int]] = []

    eid = 1
    for j in range(nz):
        n1 = axis_id[j]
        n2 = face_a_id[(1, j)]
        n3 = face_b_id[(1, j)]
        n4 = axis_id[j + 1]
        n5 = face_a_id[(1, j + 1)]
        n6 = face_b_id[(1, j + 1)]
        penta_elems.append((eid, n1, n2, n3, n4, n5, n6))
        eid += 1

        for i in range(1, nr):
            b1 = face_a_id[(i, j)]
            b2 = face_a_id[(i + 1, j)]
            b3 = face_b_id[(i + 1, j)]
            b4 = face_b_id[(i, j)]
            b5 = face_a_id[(i, j + 1)]
            b6 = face_a_id[(i + 1, j + 1)]
            b7 = face_b_id[(i + 1, j + 1)]
            b8 = face_b_id[(i, j + 1)]
            brick_elems.append((eid, b1, b2, b3, b4, b5, b6, b7, b8))
            eid += 1

    # Optional fixed rigid shell plate for TYPE7
    plate_nodes: list[tuple[int, float, float, float]] = []
    plate_shell_id = eid
    plate_master_id = 0
    if spec.contact == "type7":
        z_plate = -spec.gapmin
        p_base = ((nid + 99) // 100) * 100 + 1
        plate_nodes = [
            (p_base + 0, -2.0, -2.0, z_plate),
            (p_base + 1, 10.0, -2.0, z_plate),
            (p_base + 2, 10.0, 10.0, z_plate),
            (p_base + 3, -2.0, 10.0, z_plate),
            (p_base + 4, 4.0, 4.0, z_plate),
        ]
        plate_master_id = p_base + 4

    lines: list[str] = []
    lines.extend(
        [
            "#RADIOSS STARTER",
            f"# Track B 3D thin axisymmetric wedge: {spec.run_id}",
            f"# angle={spec.angle_deg} deg, mesh={nr}x{nz}x1, contact={spec.contact}",
            "# Units: g, mm, ms. Z is axial, theta=0 is +X (y=0), theta=dtheta rotated in XY.",
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/BEGIN",
            f"{'ROD':<80s}",
            f"{2022:10d}{0:10d}",
            f"{'g':>20s}{'mm':>20s}{'ms':>20s}",
            f"{'g':>20s}{'mm':>20s}{'ms':>20s}",
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/TITLE",
            f"Track B {spec.run_id}",
            "/ANALY",
            "#    N2D3D             IPARITH      ISUB",
            f"{0:10d}{'':10s}{0:10d}{0:10d}",
            "/SPMD",
            "#   DOMDEC     Nproc              Dkword             Nthread",
            f"{0:10d}{0:10d}{'':10s}{0:10d}{'':10s}{1:10d}",
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/MAT/ELAST/1",
            "elastic_rod",
            "#              RHO             RHO_ref",
            f"{fmt_flt(RHO_G_MM3)}{fmt_flt(0.0)}",
            "#                  E                  nu",
            f"{fmt_flt(E_MPA)}{fmt_flt(NU)}",
        ]
    )

    if spec.contact == "type7":
        lines.extend(
            [
                "/MAT/ELAST/2",
                "rigid_plate_mat",
                "#              RHO             RHO_ref",
                f"{fmt_flt(spec.plate_rho)}{fmt_flt(0.0)}",
                "#                  E                  nu",
                f"{fmt_flt(spec.plate_e)}{fmt_flt(NU)}",
            ]
        )

    lines.extend(
        [
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/PROP/SOLID/1",
            "rod_heph24",
            "#   Isolid    Ismstr      Iale     Icpre  Itetra10     Inpts   Itetra4    Iframe                  Dn",
            f"{24:10d}{4:10d}{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}{2:10d}{fmt_flt(spec.dn)}",
            "#                 qa                  qb                   h              Lambda                  Mu",
            f"{fmt_flt(spec.qa)}{fmt_flt(spec.qb)}{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
            "#         deltaT_min   Istrain      Ihkt",
            f"{fmt_flt(0.0)}{0:10d}{0:10d}",
        ]
    )

    if spec.contact == "type7":
        lines.extend(
            [
                "/PROP/SHELL/2",
                "rigid_plate_shell",
                "#   Ishell    Ismstr     Ish3n    Idrill    Ipinch                  P_Thick_Fail",
                f"{24:10d}{2:10d}{2:10d}{0:10d}{0:10d}{'':10s}{fmt_flt(0.0)}",
                "#                 Hm                  Hf                  Hr                  Dm                  Dn",
                f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
                "#        N   Istrain               Thick              Ashear              Ithick     Iplas",
                f"{1:10d}{0:10d}{fmt_flt(spec.plate_thick)}{fmt_flt(0.0)}{'':10s}{0:10d}{0:10d}",
            ]
        )

    # Skew frame for theta = dtheta plane:
    # Radioss /SKEW/FIX Card 2 = local Y' axis, Card 3 = local Z' axis, so local X' = Y' x Z'.
    # Here Y' = (-sin(dtheta), cos(dtheta), 0) = normal to theta=dtheta plane, Z' = (0, 0, 1).
    # Then X' = (cos(dtheta), sin(dtheta), 0) = radial along theta=dtheta plane.
    lines.extend(
        [
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/SKEW/FIX/1",
            "theta_dtheta_symmetry",
            "#                 Ox                  Oy                  Oz",
            f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
            "#                 X1                  Y1                  Z1",
            f"{fmt_flt(-s_th)}{fmt_flt(c_th)}{fmt_flt(0.0)}",
            "#                 X2                  Y2                  Z2",
            f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(1.0)}",
        ]
    )

    lines.append("#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|")
    lines.append("/NODE")
    for n_id, x, y, z in nodes:
        lines.append(f"{fmt_int(n_id)}{fmt_flt(x)}{fmt_flt(y)}{fmt_flt(z)}")
    for n_id, x, y, z in plate_nodes:
        lines.append(f"{fmt_int(n_id)}{fmt_flt(x)}{fmt_flt(y)}{fmt_flt(z)}")

    lines.extend(
        [
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/PART/1",
            "rod",
            f"{1:10d}{1:10d}{0:10d}",
        ]
    )
    if spec.contact == "type7":
        lines.extend(
            [
                "/PART/2",
                "plate",
                f"{2:10d}{2:10d}{0:10d}",
            ]
        )

    lines.append("/PENTA6/1")
    for e_id, n1, n2, n3, n4, n5, n6 in penta_elems:
        lines.append("".join(fmt_int(v) for v in (e_id, n1, n2, n3, n4, n5, n6)))

    lines.append("/BRICK/1")
    for e_id, b1, b2, b3, b4, b5, b6, b7, b8 in brick_elems:
        lines.append("".join(fmt_int(v) for v in (e_id, b1, b2, b3, b4, b5, b6, b7, b8)))

    if spec.contact == "type7":
        p0, p1, p2, p3 = [p[0] for p in plate_nodes[:4]]
        lines.append("/SHELL/2")
        lines.append("".join(fmt_int(v) for v in (plate_shell_id, p0, p1, p2, p3)))

    # Node groups & Symmetry Boundary Conditions (all the way to impact face z = 1 mm!)
    lines.extend(
        [
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/GRNOD/NODE/1",
            "axis_r0_all_including_face",
            *fmt_grnod_lines(axis_nodes),
            "/GRNOD/NODE/2",
            "face_theta0_r_gt_0",
            *fmt_grnod_lines(face_a_nodes),
            "/GRNOD/NODE/3",
            "face_dtheta_r_gt_0",
            *fmt_grnod_lines(face_b_nodes),
            "/GRNOD/NODE/4",
            "whole_rod",
            *fmt_grnod_lines(rod_node_ids),
            "/GRNOD/NODE/5",
            "impact_face_nodes",
            *fmt_grnod_lines(impact_face_nodes),
            "/BCS/1",
            "axis_ux_uy_zero",
            "#  Tra rot   skew_ID  grnod_ID",
            f"   110 000{0:10d}{1:10d}",
            "/BCS/2",
            "theta0_uy_zero",
            "#  Tra rot   skew_ID  grnod_ID",
            f"   010 000{0:10d}{2:10d}",
            "/BCS/3",
            "dtheta_utheta_zero",
            "#  Tra rot   skew_ID  grnod_ID",
            f"   010 000{1:10d}{3:10d}",
            "/INIVEL/TRA/1",
            "initial_velocity_rod",
            "#                 Vx                  Vy                  Vz   Gnod_id   Skew_id",
            f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(-V0_MM_MS)}{4:10d}{0:10d}",
        ]
    )

    if spec.contact == "rwall":
        lines.extend(
            [
                "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
                "/RWALL/PLANE/1",
                "rigid_wall_z0",
                "#  node_ID     Slide  grnd_ID1  grnd_ID2     Iform",
                f"{0:10d}{0:10d}{0:10d}{0:10d}{0:10d}",
                "#           D_search                fric            Diameter                ffac       ifq",
                f"{fmt_flt(1.5)}{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}{0:10d}",
                "#                 XM                  YM                  ZM",
                f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
                "#                XM1                 YM1                 ZM1",
                f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(1.0)}",
            ]
        )
    elif spec.contact == "type7":
        p_sec = [p[0] for p in plate_nodes[:4]]
        lines.extend(
            [
                "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
                "/GRNOD/NODE/10",
                "plate_corner_nodes",
                *fmt_grnod_lines(p_sec),
                "/GRNOD/NODE/11",
                "plate_master_node",
                *fmt_grnod_lines([plate_master_id]),
                "/RBODY/1",
                "fixed_plate_rbody",
                "#  node_ID   sens_ID   Skew_ID    Ispher                Mass   grnd_ID     Ikrem      ICoG   surf_ID",
                f"{plate_master_id:10d}{0:10d}{0:10d}{0:10d}{fmt_flt(0.0)}{10:10d}{0:10d}{3:10d}{0:10d}",
                "#                Jxx                 Jyy                 Jzz",
                f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
                "#                Jxy                 Jyz                 Jxz",
                f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
                "#  Ioptoff               Ifail",
                f"{0:10d}{0:10d}{0:10d}",
                "/BCS/10",
                "fix_plate_rbody",
                "#  Tra rot   skew_ID  grnod_ID",
                f"   111 111{0:10d}{11:10d}",
                "/SURF/PART/1",
                "plate_surface",
                f"{2:10d}",
                "/INTER/TYPE7/1",
                "rod_plate_type7",
                "# grnod_id   surf_id      Istf      Ithe      Igap                Ibag      Idel     Icurv      Iadm",
                f"{5:10d}{1:10d}{4:10d}{0:10d}{0:10d}{'':10s}{0:10d}{0:10d}{0:10d}{0:10d}",
                "#          Fscalegap             Gap_max             Fpenmax                         Itied",
                f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}{'':20s}{0:10d}",
                "#              Stmin               Stmax   Percent_mesh_size               dtmin  Irem_gap   Irem_i2",
                f"{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}{fmt_flt(0.0)}{0:10d}{0:10d}",
                "#              Stfac                Fric              GAPmin              Tstart               Tstop",
                f"{fmt_flt(spec.stfac)}{fmt_flt(0.0)}{fmt_flt(spec.gapmin)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
                "#      IBC                        Inacti               VIS_S               VIS_F              Bumult",
                f"       000{'':20s}{0:10d}{fmt_flt(spec.vis_s)}{fmt_flt(0.0)}{fmt_flt(0.0)}",
                "#    Ifric    Ifiltr               Xfreq     Iform   sens_ID   fct_IDF             AscaleF   fric_ID",
                f"{0:10d}{0:10d}{fmt_flt(0.0)}{0:10d}{0:10d}{0:10d}{fmt_flt(0.0)}{0:10d}",
            ]
        )
    else:
        raise ValueError(f"Unknown contact type: {spec.contact}")

    # Time history instrumentation:
    # 1) Impact face radial VZ sensors on theta = 0 face (r_0..r_nr)
    # 2) Mid-rod radial VZ sensors on theta = 0 face (r_0..r_nr)
    # 3) Part 1 (rod) IE, KE, MASS
    # 4) Wall/Interface reaction FNZ
    # 5) Impact face DZ sensors on theta = 0 face (r_0..r_nr) for contact penetration check
    lines.extend(
        [
            "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
            "/TH/NODE/1",
            "face_vz",
            "#      var",
            f"{'VZ':<10s}",
            "#  elem_ID   skew_ID elem_name",
        ]
    )
    for idx, n_id in enumerate(face_sensor_nodes):
        lines.append(f"{n_id:10d}{0:10d}face_r{idx}")

    lines.extend(
        [
            "/TH/NODE/2",
            "mid_vz",
            "#      var",
            f"{'VZ':<10s}",
            "#  elem_ID   skew_ID elem_name",
        ]
    )
    for idx, n_id in enumerate(mid_sensor_nodes):
        lines.append(f"{n_id:10d}{0:10d}mid_r{idx}")

    lines.extend(
        [
            "/TH/PART/3",
            "rod_part",
            "#      var       var       var",
            f"{'IE':<10s}{'KE':<10s}{'MASS':<10s}",
            "#      Obj",
            f"{1:10d}",
        ]
    )

    if spec.contact == "rwall":
        lines.extend(
            [
                "/TH/RWALL/4",
                "wall_push",
                "#      var",
                f"{'FNZ':<10s}",
                "#      Obj",
                f"{1:10d}",
            ]
        )
    else:
        lines.extend(
            [
                "/TH/INTER/4",
                "plate_contact",
                "#      var",
                f"{'FNZ':<10s}",
                "#      Obj",
                f"{1:10d}",
            ]
        )

    lines.extend(
        [
            "/TH/NODE/5",
            "face_dz",
            "#      var",
            f"{'DZ':<10s}",
            "#  elem_ID   skew_ID elem_name",
        ]
    )
    for idx, n_id in enumerate(face_sensor_nodes):
        lines.append(f"{n_id:10d}{0:10d}facedz_r{idx}")

    lines.append("/END")
    starter_rad = "\n".join(lines) + "\n"

    engine_lines = [
        "#RADIOSS ENGINE",
        f"# Track B engine deck for {spec.run_id}",
        "#---1----|----2----|----3----|----4----|----5----|----6----|----7----|----8----|----9----|---10----|",
        "/RUN/ROD/1",
        f"{fmt_flt(T_END_MS)}",
        "/TFILE",
        "#            dT_HIS",
        f"{fmt_flt(DT_HIS_MS)}",
        "/DT",
        "#   SCALE      TMIN",
        f"{spec.dt_scale:10.4g}{0.0:10.4g}",
        "/PRINT/-500",
        "/VERS/2022",
    ]
    engine_rad = "\n".join(engine_lines) + "\n"

    meta = {
        "run_id": spec.run_id,
        "angle_deg": spec.angle_deg,
        "nr": nr,
        "nz": nz,
        "n_nodes_rod": len(rod_node_ids),
        "n_penta6": len(penta_elems),
        "n_brick8": len(brick_elems),
        "face_sensor_nodes": face_sensor_nodes,
        "mid_sensor_nodes": mid_sensor_nodes,
        "contact": spec.contact,
        "qa": spec.qa,
        "qb": spec.qb,
        "dn": spec.dn,
        "dt_scale": spec.dt_scale,
        "vis_s": spec.vis_s if spec.contact == "type7" else None,
        "gapmin": spec.gapmin if spec.contact == "type7" else None,
        "parity_class": spec.parity_class,
        "notes": spec.notes,
        "mass_analytic_g": 0.5 * RHO_G_MM3 * (R_MM**2) * L_MM * math.sin(dtheta),
    }
    return starter_rad, engine_rad, meta


def run_case(spec: RunSpec, nthread: int = 2) -> dict:
    run_dir = BASE_DIR / spec.run_id
    input_dir = run_dir / "input"
    logs_dir = run_dir / "logs"
    hist_dir = run_dir / "history"
    work_dir = run_dir / "_work"

    for d in (input_dir, logs_dir, hist_dir):
        d.mkdir(parents=True, exist_ok=True)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    starter_rad, engine_rad, meta = build_decks(spec)
    (input_dir / "ROD_0000.rad").write_text(starter_rad)
    (input_dir / "ROD_0001.rad").write_text(engine_rad)
    (work_dir / "ROD_0000.rad").write_text(starter_rad)
    (work_dir / "ROD_0001.rad").write_text(engine_rad)

    import json

    (input_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    t0 = time.time()
    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{work_dir}:/work",
        "-w",
        "/work",
        "--entrypoint",
        "/bin/sh",
        DOCKER_IMAGE,
        "-c",
        (
            f"starter -i ROD_0000.rad -nt {nthread} > starter.stdout 2>&1"
            f" && engine -i ROD_0001.rad -nt {nthread} > engine.stdout 2>&1"
            f" && th_to_csv_linuxa64 RODT01 > th_to_csv.stdout 2>&1"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0

    # Copy artifacts into permanent layout
    for name in ("ROD_0000.out", "ROD_0001.out", "starter.stdout", "engine.stdout", "th_to_csv.stdout"):
        src = work_dir / name
        if src.exists():
            shutil.copy2(src, logs_dir / name)
    for name in ("RODT01", "RODT01.csv"):
        src = work_dir / name
        if src.exists():
            shutil.copy2(src, hist_dir / name)

    # Remove scratch work dir (keeps restart files out while preserving exact input/logs/history)
    shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "run_id": spec.run_id,
        "returncode": proc.returncode,
        "elapsed_s": round(elapsed, 2),
        "stderr": proc.stderr.strip(),
        "has_csv": (hist_dir / "RODT01.csv").exists(),
    }


RUN_SPECS: dict[str, RunSpec] = {
    "B1-1_3d5deg_4x16x1_kin": RunSpec(
        run_id="B1-1_3d5deg_4x16x1_kin",
        angle_deg=5.0,
        nr=4,
        nz=16,
        contact="rwall",
        parity_class="production",
        notes="3D 5-deg wedge, 4x16x1, Isolid=24 (HEPH), kinematic /RWALL/PLANE Iform=0, production defaults",
    ),
    "B1-2_3d5deg_8x32x1_kin": RunSpec(
        run_id="B1-2_3d5deg_8x32x1_kin",
        angle_deg=5.0,
        nr=8,
        nz=32,
        contact="rwall",
        parity_class="production",
        notes="3D 5-deg wedge, 8x32x1, Isolid=24 (HEPH), kinematic /RWALL/PLANE Iform=0, production defaults",
    ),
    "B1-3_3d2deg_8x32x1_kin": RunSpec(
        run_id="B1-3_3d2deg_8x32x1_kin",
        angle_deg=2.0,
        nr=8,
        nz=32,
        contact="rwall",
        parity_class="production",
        notes="3D 2-deg wedge (exact CalculiX sector), 8x32x1, Isolid=24 (HEPH), kinematic /RWALL/PLANE Iform=0, production defaults",
    ),
    "B2-1_3d5deg_4x16x1_type7": RunSpec(
        run_id="B2-1_3d5deg_4x16x1_type7",
        angle_deg=5.0,
        nr=4,
        nz=16,
        contact="type7",
        parity_class="production",
        notes="3D 5-deg wedge, 4x16x1, Isolid=24 (HEPH), /INTER/TYPE7 Istf=4 Vis_s=1e-10 Gapmin=0.02 vs fixed rigid shell plate, production defaults",
    ),
    "B2-2_3d5deg_8x32x1_type7": RunSpec(
        run_id="B2-2_3d5deg_8x32x1_type7",
        angle_deg=5.0,
        nr=8,
        nz=32,
        contact="type7",
        parity_class="production",
        notes="3D 5-deg wedge, 8x32x1, Isolid=24 (HEPH), /INTER/TYPE7 Istf=4 Vis_s=1e-10 Gapmin=0.02 vs fixed rigid shell plate, production defaults",
    ),
    "B2-3_3d2deg_8x32x1_type7": RunSpec(
        run_id="B2-3_3d2deg_8x32x1_type7",
        angle_deg=2.0,
        nr=8,
        nz=32,
        contact="type7",
        parity_class="production",
        notes="3D 2-deg wedge, 8x32x1, Isolid=24 (HEPH), /INTER/TYPE7 Istf=4 Vis_s=1e-10 Gapmin=0.02 vs fixed rigid shell plate, production defaults",
    ),
    "B1-1d_3d5deg_4x16x1_kin_nobv": RunSpec(
        run_id="B1-1d_3d5deg_4x16x1_kin_nobv",
        angle_deg=5.0,
        nr=4,
        nz=16,
        contact="rwall",
        qa=1.0e-6,
        qb=1.0e-6,
        parity_class="diagnostic",
        notes="Diagnostic-only near-zero bulk viscosity (qa=qb=1e-6) on 5-deg 4x16x1 kinematic wall to isolate bulk viscosity effect on COR and IE_floor",
    ),
    "B1-4_3d5deg_16x64x1_kin": RunSpec(
        run_id="B1-4_3d5deg_16x64x1_kin",
        angle_deg=5.0,
        nr=16,
        nz=64,
        contact="rwall",
        parity_class="production",
        notes="3D 5-deg wedge, 16x64x1 escalation, Isolid=24 (HEPH), kinematic /RWALL/PLANE Iform=0, production defaults",
    ),
    "B2-4_3d5deg_16x64x1_type7": RunSpec(
        run_id="B2-4_3d5deg_16x64x1_type7",
        angle_deg=5.0,
        nr=16,
        nz=64,
        contact="type7",
        parity_class="production",
        notes="3D 5-deg wedge, 16x64x1 escalation, Isolid=24 (HEPH), /INTER/TYPE7 Istf=4 Vis_s=1e-10 Gapmin=0.02 vs fixed rigid shell plate, production defaults",
    ),
    "B2-2d_3d5deg_8x32x1_type7_nobv": RunSpec(
        run_id="B2-2d_3d5deg_8x32x1_type7_nobv",
        angle_deg=5.0,
        nr=8,
        nz=32,
        contact="type7",
        qa=1.0e-6,
        qb=1.0e-6,
        parity_class="diagnostic",
        notes="Diagnostic-only near-zero bulk viscosity (qa=qb=1e-6) on 5-deg 8x32x1 TYPE7 to isolate bulk viscosity vs Pochhammer-Chree elastic vibration on COR and IE_floor",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", choices=list(RUN_SPECS.keys()))
    parser.add_argument("--nt", type=int, default=2)
    args = parser.parse_args()

    for rid in args.runs:
        print(f"=== Running {rid} ===", flush=True)
        res = run_case(RUN_SPECS[rid], nthread=args.nt)
        print(res, flush=True)


if __name__ == "__main__":
    main()
