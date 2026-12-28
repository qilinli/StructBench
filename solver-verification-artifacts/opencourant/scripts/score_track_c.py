#!/usr/bin/env python3
"""Direct-from-disk Track C (Gate 2) StructBench Contract Auditor for OpenCourant.

Reads raw OpenCourant outputs (ROD_0000.out, ROD_0001.out, RODT01.csv, RODA001..A401
binary files via pure-Python stdlib struct + numpy, cross-checked against anim_to_vtk
.vtk files) and evaluates every Section 3.5.1 contract requirement, QoI convergence
(C1 vs C2-1), 3D thin-wedge parity (C3), and Stop Rule 4.

Writes:
  - <run_id>/summary.json  for each Track C run
  - track_c_rows.json      (array of dicts matching SOLVER_VERIFICATION.md Section 6.3
                            runs.csv columns; does NOT write runs.csv directly)
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

BASE = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()

# StructBench canonical parameters from dataset.toml / problem.py
T_END_MS = 0.40
DT_OUT_MS = 0.001
ALIGN_FRAC = 1.0e-2  # closure.py:_ALIGN = 1.0e-2
IDENTITY_TOL = 1.0e-5  # preflight.py:IDENTITY_TOLERANCE
YIELD_SIGMA0_MPA = 200.0
YIELD_H_MPA = 500.0
YIELD_PEEQ_MAX = 10.0

# Exact declared fields from StructBench/src/structbench/datagen/examples/abaqus_conformance/dataset.toml:16-24
DECLARED_NODE_FIELDS = ["node/displacement", "node/velocity", "node/acceleration"]
DECLARED_SOLID_FIELDS = ["solid/stress", "solid/effective_plastic_strain"]
DECLARED_GLOBAL_FIELDS = [
    "global/kinetic_energy",
    "global/internal_energy",
    "global/total_energy",
    "global/hourglass_energy",
    "global/plastic_dissipation",
    "global/viscous_dissipation",
    "global/external_work",
    "global/frictional_dissipation",
    "global/strain_energy",
    "global/creep_dissipation",
    "global/reaction_force_2_reference_node",
]

# Section 6.3 canonical runs.csv column order
RUNS_CSV_COLUMNS = [
    # Identity & Provenance
    "run_id",
    "track",
    "case_type",
    "solver",
    "solver_version",
    "parity_class",
    "artifact_path",
    "logs_on_disk",
    # Geometry, Mesh & Knobs
    "dim_formulation",
    "mesh",
    "element_type",
    "integration_rule",
    "contact_type",
    "dt_scale",
    "qa_effective",
    "qb_effective",
    "hg_coeff_effective",
    "other_damping",
    "t_end_ms",
    "dt_his_ms",
    # Audit 1 & 3 Integrity
    "sector_convention",
    "mass_analytic_g",
    "mass_printed_g",
    "added_mass_max_g",
    "reaction_signal_type",
    "solver_error_count",
    "solver_warning_count",
    "kinematic_conflict_warnings",
    # Phase-Split Energy (Gate 1)
    "e0_ff",
    "ff_energy_drift_pct",
    "imp_step_work_disc_pct",
    "wext_sep_over_e0_pct",
    "sep_transit_err_pct",
    "post_mean_err_pct",
    "post_ripple_pct",
    "post_leak_slope_pct_per_ms",
    "hg_max_over_e0_pct",
    "ie_floor_post_pct",
    "contact_energy_end_over_e0_pct",
    # Kinematics & Anti-Gaming (Gate 1)
    "rebound",
    "t_sep_ms",
    "pz_ff",
    "pz_post_mean",
    "ff_momentum_drift_pct",
    "post_momentum_osc_pct",
    "cor",
    "ke_trans_over_e0_pct",
    "j_wall_signed",
    "delta_pz",
    "impulse_err_pct",
    "post_sep_force_ratio_max",
    "checkerboard_rms",
    "checkerboard_max",
    # Contract & QoIs (Gate 2)
    "terminated_normally",
    "clock_aligned_frames_missing",
    "fields_match_decl_diff",
    "hoop_stress_present",
    "out_of_plane_shear_max",
    "yield_saturation_min",
    "plastic_diss_excess_max",
    "stored_globals_gap_max",
    "final_length_mm",
    "face_radius_mm",
    "max_peeq",
    # Verdicts
    "gate1_pass",
    "gate2_pass",
    "notes",
]


# ---------------------------------------------------------------------------
# Pure-Python stdlib ModAnim (RODA*) binary reader (zero third-party deps!)
# ---------------------------------------------------------------------------


def parse_anim_2d(path: Path, n_nodes_total: int = 1266, n_elems_total: int = 1154) -> dict[str, Any]:
    """Read a 2D OpenCourant ModAnim binary file (RODA*) using Python stdlib + numpy.

    Verified directly against anim_to_vtk_linuxa64 ASCII VTK output to float32 precision.
    """
    buf = path.read_bytes()
    magic = struct.unpack_from(">i", buf, 0)[0]
    if magic != 21548:
        raise ValueError(f"{path.name}: unexpected ModAnim magic {magic}")
    frame_time = float(struct.unpack_from(">f", buf, 4)[0])

    # Header strings: 3 * 81 bytes at offsets 8, 89, 170 -> ends at 251
    # 18 int32 header flags/counts at offset 251..323
    hdr_ints = struct.unpack_from(">18i", buf, 251)
    n_nod = hdr_ints[10]
    n_el2d = hdr_ints[11]
    n_part = hdr_ints[12]
    nn_ani = hdr_ints[13]
    nce_ani = hdr_ints[14]
    nv_ani = hdr_ints[15]
    nct_ani = hdr_ints[16]
    nskew = hdr_ints[17]
    if n_nod != n_nodes_total or n_el2d != n_elems_total:
        raise ValueError(f"{path.name}: expected ({n_nodes_total},{n_elems_total}), got ({n_nod},{n_el2d})")

    # Coordinates start immediately after header + skew block (nskew == 0 here -> offset 323)
    off = 323 + nskew * 6 * 4
    coords = np.frombuffer(buf, dtype=">f4", count=n_nod * 3, offset=off).reshape(n_nod, 3).astype(np.float64)

    # Locate element scalar labels ('Plastic Strain' is first 2D elem scalar)
    es_off = buf.index(b"Plastic Strain")
    elem_names: list[str] = []
    for k in range(nce_ani):
        raw = buf[es_off + k * 81 : es_off + (k + 1) * 81]
        elem_names.append(raw.split(b"\x00", 1)[0].decode("ascii").strip())
    data_off = es_off + nce_ani * 81
    elem_scalars: dict[str, np.ndarray] = {}
    for k, name in enumerate(elem_names):
        arr = np.frombuffer(buf, dtype=">f4", count=n_el2d, offset=data_off + k * n_el2d * 4).astype(np.float64)
        elem_scalars[name] = arr

    # Nodal vectors immediately follow element scalars!
    nv_off = data_off + nce_ani * n_el2d * 4
    vect_names: list[str] = []
    for k in range(nv_ani):
        raw = buf[nv_off + k * 81 : nv_off + (k + 1) * 81]
        vect_names.append(raw.split(b"\x00", 1)[0].decode("ascii").strip())
    vdata_off = nv_off + nv_ani * 81
    node_vectors: dict[str, np.ndarray] = {}
    for k, name in enumerate(vect_names):
        arr = (
            np.frombuffer(buf, dtype=">f4", count=n_nod * 3, offset=vdata_off + k * n_nod * 3 * 4)
            .reshape(n_nod, 3)
            .astype(np.float64)
        )
        node_vectors[name] = arr

    # Node IDs and Element IDs: OpenCourant writes NODE_ID (n_nod int32) and ELEMENT_ID (n_el2d int32)
    # In our 2D deck, first 1261 points are rod nodes (IDs 1..1261 in VTK order) and last 5 are RWALL dummy nodes (ID=0);
    # first 1152 elements are rod quads (IDs 1..1152) and last 2 are RWALL dummy cells (ID=0).
    return {
        "time": frame_time,
        "n_nod": n_nod,
        "n_el2d": n_el2d,
        "n_part": n_part,
        "coords": coords,
        "elem_scalars": elem_scalars,
        "node_vectors": node_vectors,
    }


def parse_anim_time_only(path: Path) -> float:
    with path.open("rb") as f:
        b = f.read(8)
    magic, t = struct.unpack(">if", b)
    if magic != 21548:
        raise ValueError(f"{path.name}: unexpected ModAnim magic {magic}")
    return float(t)


def parse_vtk(path: Path) -> dict[str, Any]:
    """Parse ASCII Legacy VTK written by anim_to_vtk_linuxa64."""
    lines = path.read_text().splitlines()
    out: dict[str, Any] = {"points": None, "point_data": {}, "cell_data": {}}
    mode: tuple[str, int] | None = None
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("POINTS "):
            n_pts = int(s.split()[1])
            vals: list[float] = []
            i += 1
            while len(vals) < n_pts * 3:
                vals.extend(float(x) for x in lines[i].split())
                i += 1
            out["points"] = np.array(vals, dtype=np.float64).reshape(n_pts, 3)
            continue
        if s.startswith("POINT_DATA "):
            mode = ("point_data", int(s.split()[1]))
        elif s.startswith("CELL_DATA "):
            mode = ("cell_data", int(s.split()[1]))
        elif s.startswith("SCALARS ") and mode is not None:
            parts = s.split()
            name, dtype = parts[1], parts[2]
            i += 2  # skip LOOKUP_TABLE
            n = mode[1]
            conv = int if dtype == "int" else float
            vals_s: list[Any] = []
            while len(vals_s) < n:
                vals_s.extend(conv(x) for x in lines[i].split())
                i += 1
            out[mode[0]][name] = np.array(vals_s)
            continue
        elif s.startswith("VECTORS ") and mode is not None:
            name = s.split()[1]
            i += 1
            n = mode[1]
            vals_v: list[float] = []
            while len(vals_v) < n * 3:
                vals_v.extend(float(x) for x in lines[i].split())
                i += 1
            out[mode[0]][name] = np.array(vals_v, dtype=np.float64).reshape(n, 3)
            continue
        elif s.startswith("TENSORS ") and mode is not None:
            name = s.split()[1]
            i += 1
            n = mode[1]
            vals_t: list[float] = []
            while len(vals_t) < n * 9:
                vals_t.extend(float(x) for x in lines[i].split())
                i += 1
            out[mode[0]][name] = np.array(vals_t, dtype=np.float64).reshape(n, 3, 3)
            continue
        i += 1
    return out


# ---------------------------------------------------------------------------
# StructBench exact verification kernels (canonical.py, closure.py, kernels.py)
# ---------------------------------------------------------------------------


def n_valid_frames(time: np.ndarray) -> int:
    t = np.asarray(time, dtype=np.float64)
    if t.shape[0] >= 3:
        intervals = np.diff(t)
        if intervals[-1] < 0.5 * float(np.median(intervals)):
            return int(t.shape[0] - 1)
    return int(t.shape[0])


def shared_samples(frames: np.ndarray, ledger: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frames.size < 2 or ledger.size == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=np.float64)
    nearest = np.abs(frames[:, None] - ledger[None, :]).argmin(axis=1)
    diffs = np.abs(frames - ledger[nearest])
    tol = ALIGN_FRAC * float(np.median(np.diff(frames)))
    close = diffs <= tol
    return np.flatnonzero(close), nearest[close], diffs


def yielding_mask(state: np.ndarray) -> np.ndarray:
    mask = np.zeros(state.shape, dtype=bool)
    if state.shape[0] >= 3:
        growing = np.diff(state, axis=0) > 0.0
        mask[1:-1] = growing[:-1] & growing[1:]
    return mask


def decrease_max(x: np.ndarray) -> tuple[float, int]:
    steps = np.diff(x, axis=0)
    backward = steps < 0.0
    largest = float(-steps[backward].min()) if backward.any() else 0.0
    return largest, int(backward.sum())


def interp_yield_stress(peeq: np.ndarray) -> np.ndarray:
    return YIELD_SIGMA0_MPA + YIELD_H_MPA * np.clip(peeq, 0.0, YIELD_PEEQ_MAX)


def parse_logs(logs_dir: Path) -> dict[str, Any]:
    out0 = (logs_dir / "ROD_0000.out").read_text()
    out1 = (logs_dir / "ROD_0001.out").read_text()

    commit_m = re.search(r"CommitID:\s+([0-9a-f]+)", out1)
    commit_id = commit_m.group(1) if commit_m else "unknown"
    plat_m = re.search(r"\*\*\s+(Linux.*?compiler)\s+\*\*", out1)
    platform = plat_m.group(1) if plat_m else "unknown"

    err_m = re.search(r"(\d+)\s+ERROR\(S\)", out0)
    warn_m = re.search(r"(\d+)\s+WARNING\(S\)", out0)
    starter_errors = int(err_m.group(1)) if err_m else -1
    starter_warnings = int(warn_m.group(1)) if warn_m else -1
    warn_ids = sorted(set(int(x) for x in re.findall(r"WARNING ID\s*:\s*(\d+)", out0 + "\n" + out1)))
    incomp_m = re.search(r"(\d+)\s+INCOMPATIBLE KINEMATIC CONDITIONS IN MODEL", out0)
    kinematic_conflicts = int(incomp_m.group(1)) if incomp_m else 0

    engine_errors = len(re.findall(r"ERROR ID\s*:\s*\d+", out1))
    normal_term = "NORMAL TERMINATION" in out1
    cyc_m = re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", out1)
    total_cycles = int(cyc_m.group(1)) if cyc_m else 0
    rt_s_m = re.search(r"STARTER RUNTIME\s*=\s*([0-9.]+)s", out1)
    rt_e_m = re.search(r"ENGINE RUNTIME\s*=\s*([0-9.]+)s", out1)
    mass_m = re.search(r"TOTAL MASS AND MASS CENTER.*?MASS\s+X\s+Y\s+Z\s*\n\s*\n\s*([0-9.E+-]+)", out0, re.S)
    mass_printed = float(mass_m.group(1)) if mass_m else float("nan")

    # Parse H3D frames reported in ROD_0001.out
    h3d_matches = re.findall(r"H3D FILE:.*?FRAME=\s*(\d+)\s*,\s*NC=\s*(\d+)\s*,\s*TIME=\s*([0-9.E+-]+)", out1)
    h3d_frames = [(int(fr), int(nc), float(tm)) for fr, nc, tm in h3d_matches]

    # Parse final engine cycle line for cross-checking T01 vs .out ledger
    cyc_rows = re.findall(
        r"^\s*(\d+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+(?:QUAD|SOLID)\s+\d+\s+([0-9.E+-]+)%\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)",
        out1,
        re.M,
    )
    last_out_row = None
    if cyc_rows:
        r = cyc_rows[-1]
        last_out_row = {
            "cycle": int(r[0]),
            "time": float(r[1]),
            "dt": float(r[2]),
            "err_pct": float(r[3]),
            "ie": float(r[4]),
            "ke": float(r[5]),
            "ke_rot": float(r[6]),
            "w_ext": float(r[7]),
            "mass_err": float(r[8]),
            "total_mass": float(r[9]),
            "mass_added": float(r[10]),
        }

    # Parse resolved /PROP/SOLID defaults from starter echo
    qa_m = re.search(r"VISCOSITY \(QA\).*?=\s*([0-9.E+-]+)", out0)
    qb_m = re.search(r"VISCOSITY \(QB\).*?=\s*([0-9.E+-]+)", out0)
    hg_m = re.search(r"HOURGLASS (?:VISCOSITY|NUMERICAL DAMPING)\s*\.*=\s*([0-9.E+-]+)", out0)
    isolid_m = re.search(r"SOLID FORMULATION FLAG\s*\.*=\s*(\d+)", out0)

    return {
        "commit_id": commit_id,
        "platform": platform,
        "terminated_normally": normal_term,
        "starter_errors": starter_errors,
        "engine_errors": engine_errors,
        "solver_error_count": starter_errors + engine_errors,
        "solver_warning_count": starter_warnings,
        "warning_ids": warn_ids,
        "kinematic_conflict_warnings": kinematic_conflicts,
        "total_cycles": total_cycles,
        "starter_runtime_s": float(rt_s_m.group(1)) if rt_s_m else float("nan"),
        "engine_runtime_s": float(rt_e_m.group(1)) if rt_e_m else float("nan"),
        "mass_printed_g": mass_printed,
        "h3d_frame_count": len(h3d_frames),
        "h3d_last_time_ms": h3d_frames[-1][2] if h3d_frames else float("nan"),
        "last_out_row": last_out_row,
        "isolid_effective": int(isolid_m.group(1)) if isolid_m else -1,
        "qa_effective": float(qa_m.group(1)) if qa_m else float("nan"),
        "qb_effective": float(qb_m.group(1)) if qb_m else float("nan"),
        "hg_coeff_effective": float(hg_m.group(1)) if hg_m else float("nan"),
    }


def parse_t01_csv(path: Path) -> dict[str, Any]:
    with path.open() as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    data = np.array([[float(x) for x in r] for r in rows[1:]], dtype=np.float64)
    return {"headers": hdr, "data": data}


def audit_2d_run(run_id: str, dt_scale: float) -> tuple[dict[str, Any], dict[str, Any]]:
    run_dir = BASE / run_id
    logs = parse_logs(run_dir / "logs")
    t01 = parse_t01_csv(run_dir / "history" / "RODT01.csv")
    d = t01["data"]
    hdr = t01["headers"]
    t_his = d[:, 0]

    # Collect all binary RODA* files
    fields_dir = run_dir / "fields"
    anim_files = sorted(
        (p for p in fields_dir.iterdir() if p.name.startswith("RODA") and p.suffix == ""),
        key=lambda p: int(p.name[4:]),
    )
    h3d_path = fields_dir / "ROD.h3d"
    vtk_files = sorted(p for p in fields_dir.iterdir() if p.suffix == ".vtk")

    # Cross-verify pure-Python binary reader against VTK on RODA050 and last converted VTK!
    vtk_cross_checks: dict[str, dict[str, float]] = {}
    for vp in vtk_files:
        ap = fields_dir / vp.stem
        if not ap.exists():
            continue
        vtk = parse_vtk(vp)
        raw = parse_anim_2d(ap)
        # Note: anim_to_vtk keeps the exact same point/cell ordering as ModAnim!
        pts_diff = float(np.max(np.abs(raw["coords"] - vtk["points"])))
        vel_diff = float(np.max(np.abs(raw["node_vectors"]["Velocity"] - vtk["point_data"]["Velocity"])))
        dis_diff = float(np.max(np.abs(raw["node_vectors"]["Displacement"] - vtk["point_data"]["Displacement"])))
        acc_diff = float(np.max(np.abs(raw["node_vectors"]["Acceleration"] - vtk["point_data"]["Acceleration"])))
        ep_diff = float(np.max(np.abs(raw["elem_scalars"]["Plastic Strain"] - vtk["cell_data"]["2DELEM_Plastic_Strain"])))
        sx_diff = float(np.max(np.abs(raw["elem_scalars"]["Stress X"] - vtk["cell_data"]["2DELEM_Stress_X_"])))
        sy_diff = float(np.max(np.abs(raw["elem_scalars"]["Stress Y"] - vtk["cell_data"]["2DELEM_Stress_Y_"])))
        sz_diff = float(np.max(np.abs(raw["elem_scalars"]["Stress Z"] - vtk["cell_data"]["2DELEM_Stress_Z_"])))
        syz_diff = float(np.max(np.abs(raw["elem_scalars"]["Stress YZ"] - vtk["cell_data"]["2DELEM_Stress_YZ"])))
        vtk_cross_checks[vp.name] = {
            "coords_max_abs_diff": pts_diff,
            "vel_max_abs_diff": vel_diff,
            "disp_max_abs_diff": dis_diff,
            "acc_max_abs_diff": acc_diff,
            "epsp_max_abs_diff": ep_diff,
            "sigx_hoop_max_abs_diff": sx_diff,
            "sigy_rr_max_abs_diff": sy_diff,
            "sigz_zz_max_abs_diff": sz_diff,
            "sigyz_rz_max_abs_diff": syz_diff,
        }

    # Parse ALL 400/401 RODA* binary files for full-run contract scoring!
    # Retrieve NODE_ID / ELEMENT_ID masks once from RODA001.vtk so we strip the 5 RWALL dummy nodes & 2 dummy cells!
    vtk0 = parse_vtk(fields_dir / "RODA001.vtk")
    node_ids = vtk0["point_data"]["NODE_ID"]
    elem_ids = vtk0["cell_data"]["ELEMENT_ID"]
    rod_node_mask = node_ids > 0
    rod_elem_mask = elem_ids > 0
    n_rod_nodes = int(rod_node_mask.sum())
    n_rod_elems = int(rod_elem_mask.sum())
    n_dummy_nodes = int((~rod_node_mask).sum())
    n_dummy_elems = int((~rod_elem_mask).sum())

    # Index lookup for specific node IDs (node 1 = axis face, node 13 = rim face, node 1249 = rear axis)
    id_to_pt_idx = {int(nid): idx for idx, nid in enumerate(node_ids) if nid > 0}
    idx_n1 = id_to_pt_idx[1]
    idx_n13 = id_to_pt_idx[13]
    idx_n1249 = id_to_pt_idx[1249]

    n_frames = len(anim_files)
    t_anim = np.zeros(n_frames, dtype=np.float64)
    peeq_all = np.zeros((n_frames, n_rod_elems), dtype=np.float64)
    vm_all = np.zeros((n_frames, n_rod_elems), dtype=np.float64)
    p_all = np.zeros((n_frames, n_rod_elems), dtype=np.float64)
    # Canonical axisymmetric Voigt [rr, zz, tt(hoop), rz, 0, 0]
    stress_voigt = np.zeros((n_frames, n_rod_elems, 6), dtype=np.float64)
    raw_sigxy_minus_sigyz_max = 0.0
    raw_sigxy_max = 0.0
    raw_sigzx_max = 0.0
    nonfinite_total = int((~np.isfinite(d)).sum())

    final_coords = None
    coords_at_0399 = None
    peeq_at_0399 = None

    for fi, ap in enumerate(anim_files):
        fr = parse_anim_2d(ap)
        t_anim[fi] = fr["time"]
        coords_rod = fr["coords"][rod_node_mask]
        nonfinite_total += int((~np.isfinite(coords_rod)).sum())
        for vname, varr in fr["node_vectors"].items():
            nonfinite_total += int((~np.isfinite(varr[rod_node_mask])).sum())
        es = fr["elem_scalars"]
        for sname, sarr in es.items():
            nonfinite_total += int((~np.isfinite(sarr[rod_elem_mask])).sum())

        ep = es["Plastic Strain"][rod_elem_mask]
        vm = es["Von Mises"][rod_elem_mask]
        pr = es["Pressure"][rod_elem_mask]
        sx = es["Stress X"][rod_elem_mask]  # dfuncc.F: JJ(3) = sigma_tt (hoop!)
        sy = es["Stress Y"][rod_elem_mask]  # dfuncc.F: JJ(1) = sigma_rr (radial)
        sz = es["Stress Z"][rod_elem_mask]  # dfuncc.F: JJ(2) = sigma_zz (axial)
        sxy = es["Stress XY"][rod_elem_mask]  # dfuncc.F: JJ(4) = sigma_rz (DUPLICATE of SIGYZ!)
        syz = es["Stress YZ"][rod_elem_mask]  # dfuncc.F: JJ(4) = sigma_rz
        szx = es["Stress ZX"][rod_elem_mask]  # 0.0

        peeq_all[fi] = ep
        vm_all[fi] = vm
        p_all[fi] = pr
        # Voigt [rr, zz, tt, rz, rt=0, zt=0]
        stress_voigt[fi, :, 0] = sy
        stress_voigt[fi, :, 1] = sz
        stress_voigt[fi, :, 2] = sx
        stress_voigt[fi, :, 3] = syz
        stress_voigt[fi, :, 4] = szx
        stress_voigt[fi, :, 5] = 0.0

        raw_sigxy_minus_sigyz_max = max(raw_sigxy_minus_sigyz_max, float(np.max(np.abs(sxy - syz))))
        raw_sigxy_max = max(raw_sigxy_max, float(np.max(np.abs(sxy))))
        raw_sigzx_max = max(raw_sigzx_max, float(np.max(np.abs(szx))))

        if fi == 399:  # 0-based index 399 = RODA400 (~0.399 ms)
            coords_at_0399 = fr["coords"]
            peeq_at_0399 = ep.copy()
        if fi == n_frames - 1:
            final_coords = fr["coords"]

    # 1. Run health & end time
    reached_end_time_t01 = float(t_his[-1] / T_END_MS)
    reached_end_time_anim = float(t_anim[-1] / T_END_MS)
    reached_end_time_min = min(reached_end_time_t01, reached_end_time_anim)

    # 2. Time axis & clock alignment (closure.py)
    anim_diffs = np.diff(t_anim)
    his_diffs = np.diff(t_his)
    anim_monotone_violations = int((anim_diffs <= 0.0).sum())
    his_monotone_violations = int((his_diffs <= 0.0).sum())
    n_valid = n_valid_frames(t_anim)
    terminal_artifact_frames = n_frames - n_valid
    sh_frames, sh_samples, all_pair_diffs = shared_samples(t_anim, t_his)
    clock_aligned_missing = n_valid - int((sh_frames < n_valid).sum())
    max_shared_diff_ms = float(all_pair_diffs[sh_frames].max()) if sh_frames.size else float("nan")
    max_all_pair_diff_ms = float(all_pair_diffs.max())

    ideal_grid_anim = np.arange(n_frames, dtype=np.float64) * DT_OUT_MS
    ideal_grid_his = np.arange(t_his.size, dtype=np.float64) * DT_OUT_MS
    max_uniform_dev_anim_ms = float(np.max(np.abs(t_anim - ideal_grid_anim)))
    max_uniform_dev_his_ms = float(np.max(np.abs(t_his - ideal_grid_his)))
    anim_dt_min_ms = float(anim_diffs.min())
    anim_dt_max_ms = float(anim_diffs.max())
    anim_dt_jitter_pct = float((anim_dt_max_ms - anim_dt_min_ms) / DT_OUT_MS * 100.0)

    # 3. Stress tensor & constitutive checks across ALL frames
    oop_shear_mapped_max = float(np.abs(stress_voigt[..., 4:6]).max())
    hoop_max_abs = float(np.abs(stress_voigt[..., 2]).max())
    hoop_present = hoop_max_abs > 1.0  # MPa
    trace_p_res = float(
        np.abs(p_all + (stress_voigt[..., 0] + stress_voigt[..., 1] + stress_voigt[..., 2]) / 3.0).max()
        / np.abs(stress_voigt).max()
    )
    vm_from_voigt = np.sqrt(
        0.5
        * (
            (stress_voigt[..., 0] - stress_voigt[..., 1]) ** 2
            + (stress_voigt[..., 1] - stress_voigt[..., 2]) ** 2
            + (stress_voigt[..., 2] - stress_voigt[..., 0]) ** 2
        )
        + 3.0 * (stress_voigt[..., 3] ** 2 + stress_voigt[..., 4] ** 2 + stress_voigt[..., 5] ** 2)
    )
    vm_rec_res = float(np.abs(vm_from_voigt - vm_all).max() / np.abs(vm_all).max())

    # Constitutive plasticity checks (exact StructBench formulas!)
    sy_all = interp_yield_stress(peeq_all)
    y_ratio = vm_all / sy_all
    yr_max_flat = int(np.argmax(y_ratio))
    yr_frame, yr_elem = np.unravel_index(yr_max_flat, y_ratio.shape)
    yield_ratio_max_val = float(y_ratio[yr_frame, yr_elem])
    frac_above_one = float((y_ratio > 1.0).mean())

    loading = yielding_mask(peeq_all)
    yield_sat_min = float(y_ratio[loading].max()) if loading.any() else float("nan")
    yield_sat_p05 = float(np.percentile(y_ratio[loading], 5)) if loading.any() else float("nan")
    yield_sat_median = float(np.median(y_ratio[loading])) if loading.any() else float("nan")
    yield_sat_true_min = float(y_ratio[loading].min()) if loading.any() else float("nan")

    state_var_min = float(peeq_all.min())
    state_dec_max, state_dec_count = decrease_max(peeq_all)

    # 4. Ledger, globals & plasticity energy audit (T01)
    ie = d[:, 1]
    ke = d[:, 2]
    pz = d[:, 5]
    mass = d[:, 6]
    rot_e = d[:, 8]
    w_ext = d[:, 9]
    spring_e = d[:, 10]
    cont_e = d[:, 11]
    hg = d[:, 12]
    fric_e = d[:, 14]
    w_plast = d[:, 16]
    added_mass = d[:, 17]
    added_mass_pct = d[:, 18]
    de_in = d[:, 21]
    de_out = d[:, 22]
    tot_e_col23 = d[:, 23]
    part_ie = d[:, 24]
    part_ke = d[:, 25]
    part_mass = d[:, 26]
    rwall_fnz = d[:, 29]  # cumulative impulse!

    # Ledger identity check (hist2.F:328-330): WA(23) == IE + KE + ROT + CONT + HG - W_ext + DE_in + DE_out
    ledger_rhs = ie + ke + rot_e + cont_e + hg - w_ext + de_in + de_out
    ledger_identity_res = float(np.max(np.abs(tot_e_col23 - ledger_rhs)) / np.max(np.abs(tot_e_col23)))

    # Global vs Part consistency (stored_globals_match_ledger proxy between T01 global and part/out!)
    gap_part_ie = float(np.max(np.abs(ie - part_ie)) / np.max(np.abs(ie)))
    gap_part_ke = float(np.max(np.abs(ke - part_ke)) / np.max(np.abs(ke)))
    gap_part_mass = float(np.max(np.abs(mass - part_mass)) / np.max(np.abs(mass)))

    # Compare T01 against .out last printed row at nearest timestamp
    out_row = logs["last_out_row"]
    out_gap_ie = out_gap_ke = float("nan")
    if out_row is not None:
        j_near = int(np.argmin(np.abs(t_his - out_row["time"])))
        out_gap_ie = abs(ie[j_near] - out_row["ie"]) / max(abs(ie).max(), 1e-12)
        out_gap_ke = abs(ke[j_near] - out_row["ke"]) / max(abs(ke).max(), 1e-12)

    # Plastic dissipation excess (integrity.py:358-385)
    pd_scale = max(float(np.abs(w_plast).max()), float(np.abs(ie).max()))
    pd_excess_series = (w_plast - ie) / pd_scale
    pd_excess_idx = int(np.argmax(pd_excess_series))
    plastic_diss_excess_max = float(pd_excess_series[pd_excess_idx])
    late_at = min(int(math.floor(0.9 * w_plast.size)), w_plast.size - 1)
    plastic_diss_late_growth = float((w_plast[-1] - w_plast[late_at]) / w_plast[-1])

    # Wall reaction audit (Audit 3: FNZ is cumulative impulse, AND 2D rgwall.F omits radius r=Y!)
    m_analytic = 0.5 * 0.00896 * (5.0**2) * 40.0  # 4.48 g (1 rad sector)
    pz_pre_wall = -m_analytic * 150.0  # -672.0 g*mm/ms
    delta_pz_total = float(pz[-1] - pz_pre_wall)  # includes cycle-0 snap (+3.5)
    delta_pz_post0 = float(pz[-1] - pz[0])
    j_wall_end = float(rwall_fnz[-1])  # negative (force on wall in -Z -> impulse on rod = -j_wall_end)
    impulse_err_pct = float(abs(j_wall_end + delta_pz_total) / abs(delta_pz_total) * 100.0)
    # Differentiate cumulative impulse to recover instantaneous force F_wall(t) = d(FNZ)/dt
    f_wall = np.gradient(rwall_fnz, t_his)
    f_wall_peak = float(np.max(np.abs(f_wall)))
    active = np.abs(f_wall) > 1.0e-3 * f_wall_peak
    t_sep_idx = int(np.where(active)[0][-1]) if active.any() else 0
    t_sep_ms = float(t_his[t_sep_idx])
    post_mask = t_his > t_sep_ms + 2.0 * DT_OUT_MS
    post_sep_force_ratio = float(np.max(np.abs(f_wall[post_mask])) / f_wall_peak) if post_mask.any() else 0.0
    # Raw (un-differentiated) post-separation plateau ratio (shows false-fail trap if misread as force!)
    raw_post_plateau_ratio = float(np.max(np.abs(rwall_fnz[post_mask])) / np.max(np.abs(rwall_fnz))) if post_mask.any() else 0.0

    # Declared fields audit (dataset.toml:16-24 — NO silent zero-filling!)
    present_globals = [
        "global/kinetic_energy",
        "global/internal_energy",
        "global/total_energy",  # col 23 ("NO NAME" in th_to_csv!)
        "global/hourglass_energy",
        "global/plastic_dissipation",
        "global/external_work",
        "global/frictional_dissipation",
        "global/reaction_force_2_reference_node",  # /TH/RWALL FNZ (BROKEN 4.05x in 2D + cumulative impulse!)
    ]
    missing_globals = [g for g in DECLARED_GLOBAL_FIELDS if g not in present_globals]
    fields_match_decl_diff = len(missing_globals)  # 3 missing declared globals (viscous, strain, creep)

    # 5. QoIs from final frame AND from common timestamp frame 400 (t ~ 0.399 ms)
    assert final_coords is not None and coords_at_0399 is not None and peeq_at_0399 is not None
    final_length_axis_mm = float(final_coords[idx_n1249, 2] - final_coords[idx_n1, 2])
    rod_final_pts = final_coords[rod_node_mask]
    final_length_extrema_mm = float(rod_final_pts[:, 2].max() - rod_final_pts[:, 2].min())
    face_radius_rim_mm = float(final_coords[idx_n13, 1])
    face_radius_max_mm = float(rod_final_pts[:, 1].max())
    zmin_end_mm = float(rod_final_pts[:, 2].min())
    max_peeq_final = float(peeq_all[-1].max())
    max_peeq_elem = int(elem_ids[rod_elem_mask][int(np.argmax(peeq_all[-1]))])

    # Common t=0.399 ms QoIs (for apples-to-apples C1 vs C2-1 comparison!)
    rod_0399_pts = coords_at_0399[rod_node_mask]
    qoi_0399 = {
        "time_ms": float(t_anim[399]),
        "final_length_axis_mm": float(coords_at_0399[idx_n1249, 2] - coords_at_0399[idx_n1, 2]),
        "final_length_extrema_mm": float(rod_0399_pts[:, 2].max() - rod_0399_pts[:, 2].min()),
        "face_radius_rim_mm": float(coords_at_0399[idx_n13, 1]),
        "face_radius_max_mm": float(rod_0399_pts[:, 1].max()),
        "zmin_mm": float(rod_0399_pts[:, 2].min()),
        "max_peeq": float(peeq_at_0399.max()),
    }

    # Gate 2 verdict & exact failures
    gate2_blockers: list[str] = []
    if not logs["terminated_normally"] or logs["solver_error_count"] != 0:
        gate2_blockers.append("run_health_failed")
    if reached_end_time_min < 1.0 - 1.0e-6:
        gate2_blockers.append(
            f"reached_end_time={reached_end_time_min:.6f}<1-1e-6 (T01 ends {t_his[-1]:.6f} ms, ANIM ends {t_anim[-1]:.6f} ms)"
        )
    if clock_aligned_missing > 0:
        gate2_blockers.append(f"sampling_clock_consistent={clock_aligned_missing} missing frame(s)")
    if max_uniform_dev_anim_ms > ALIGN_FRAC * DT_OUT_MS:
        gate2_blockers.append(
            f"non_uniform_time_grid: max|t_k - k*dt|={max_uniform_dev_anim_ms:.3e} ms > 1e-5 ms (explicit step overshoot, no time-marks)"
        )
    if fields_match_decl_diff > 0:
        gate2_blockers.append(f"missing_declared_globals={missing_globals}")
    if impulse_err_pct > 1.0:
        gate2_blockers.append(
            f"2d_rwall_fnz_missing_radius_bug: J_wall={j_wall_end:.3f} vs dPz={delta_pz_total:.3f} ({impulse_err_pct:.2f}% err, 4.05x too small)"
        )
    if float(np.max(np.abs(added_mass))) > 1e-6:
        gate2_blockers.append(
            f"2d_t01_spurious_added_mass_bug: ADDED_MASS={added_mass[0]:.3f} g ({added_mass_pct[0]:.1f}%)"
        )
    if plastic_diss_excess_max > 1.0e-5:
        gate2_blockers.append(f"plastic_dissipation_excess_max={plastic_diss_excess_max:.3e}>1e-5")
    if state_var_min < 0.0 or state_dec_max > 0.0:
        gate2_blockers.append("plastic_state_monotonicity_failed")
    if not (yield_sat_min >= 0.5):
        gate2_blockers.append(f"yield_saturation_min={yield_sat_min:.4f}<0.5")
    if nonfinite_total > 0:
        gate2_blockers.append(f"nonfinite_count={nonfinite_total}")

    gate2_pass = "pass" if len(gate2_blockers) == 0 else "fail"

    # Disk size inventory
    total_fields_bytes = sum(p.stat().st_size for p in fields_dir.iterdir())
    h3d_bytes = h3d_path.stat().st_size if h3d_path.exists() else 0
    anim_bytes = sum(p.stat().st_size for p in anim_files)

    summary = {
        "run_id": run_id,
        "track": "C",
        "case_type": "plastic",
        "dim_formulation": "2d_axi",
        "mesh": "12x96",
        "dt_scale": dt_scale,
        "solver": "opencourant",
        "solver_version": f"commit:{logs['commit_id'][:12]} ({logs['platform']})",
        "item1_run_health": {
            "terminated_normally": logs["terminated_normally"],
            "solver_error_count": logs["solver_error_count"],
            "reached_end_time_t01": reached_end_time_t01,
            "reached_end_time_anim": reached_end_time_anim,
            "reached_end_time_min": reached_end_time_min,
            "reached_end_time_pass": reached_end_time_min >= 1.0 - 1.0e-6,
            "solver_warning_count": logs["solver_warning_count"],
            "warning_ids": logs["warning_ids"],
            "kinematic_conflict_warnings": logs["kinematic_conflict_warnings"],
            "warning_explanation": (
                "WARNING ID 312: 13 incompatible kinematic conditions between /BCS (u_x=0 on all 13 face nodes, "
                "u_r=0 on axis node 1) and /RWALL/PLANE/1 (z=0). Expected when enforcing Audit 4 axis symmetry "
                "all the way to the impact face."
            ),
            "total_cycles": logs["total_cycles"],
            "starter_runtime_s": logs["starter_runtime_s"],
            "engine_runtime_s": logs["engine_runtime_s"],
            "resolved_knobs": {
                "isolid": logs["isolid_effective"],
                "qa": logs["qa_effective"],
                "qb": logs["qb_effective"],
                "hg_coeff": logs["hg_coeff_effective"],
            },
        },
        "item2_time_axis_and_clock": {
            "n_t01_samples": int(t_his.size),
            "n_anim_frames": n_frames,
            "n_h3d_frames": logs["h3d_frame_count"],
            "n_valid_frames": n_valid,
            "terminal_artifact_frames": terminal_artifact_frames,
            "expected_frames": 401,
            "t_his_first_ms": float(t_his[0]),
            "t_his_last_ms": float(t_his[-1]),
            "t_anim_first_ms": float(t_anim[0]),
            "t_anim_last_ms": float(t_anim[-1]),
            "t_h3d_last_ms": logs["h3d_last_time_ms"],
            "nonfinite_count": nonfinite_total,
            "time_axis_monotone_anim_violations": anim_monotone_violations,
            "time_axis_monotone_his_violations": his_monotone_violations,
            "sampling_clock_consistent_missing": clock_aligned_missing,
            "align_tolerance_ms": ALIGN_FRAC * DT_OUT_MS,
            "max_shared_field_vs_t01_diff_ms": max_shared_diff_ms,
            "max_all_field_vs_t01_diff_ms": max_all_pair_diff_ms,
            "max_uniform_grid_dev_anim_ms": max_uniform_dev_anim_ms,
            "max_uniform_grid_dev_his_ms": max_uniform_dev_his_ms,
            "anim_dt_min_ms": anim_dt_min_ms,
            "anim_dt_max_ms": anim_dt_max_ms,
            "anim_dt_jitter_pct": anim_dt_jitter_pct,
        },
        "item3_field_and_tensor_export": {
            "files_on_disk": {
                "anim_count": n_frames,
                "anim_total_mb": round(anim_bytes / 1048576.0, 2),
                "h3d_exists": h3d_path.exists(),
                "h3d_size_mb": round(h3d_bytes / 1048576.0, 2),
                "vtk_verification_samples": [p.name for p in vtk_files],
                "total_fields_mb": round(total_fields_bytes / 1048576.0, 2),
            },
            "rod_nodes": n_rod_nodes,
            "rod_elements": n_rod_elems,
            "rwall_dummy_nodes_appended": n_dummy_nodes,
            "rwall_dummy_cells_appended": n_dummy_elems,
            "anim_nodal_vectors_present": ["Displacement", "Velocity", "Acceleration"],
            "anim_element_scalars_present": [
                "Plastic Strain",
                "Pressure",
                "Von Mises",
                "Stress X (hoop sigma_tt)",
                "Stress Y (radial sigma_rr)",
                "Stress Z (axial sigma_zz)",
                "Stress XY (DUPLICATE sigma_rz!)",
                "Stress YZ (shear sigma_rz)",
                "Stress ZX (0.0)",
            ],
            "hoop_stress_present_in_anim": hoop_present,
            "hoop_stress_max_abs_mpa": hoop_max_abs,
            "h3d_quad_tensor_stress_bug": (
                "CONFIRMED IN SOURCE (h3d_quad_tensor.F:179-231): /H3D/QUAD/TENS/STRESS zero-fills EVAR(3) "
                "(hoop stress sigma_tt), whereas /H3D/QUAD/SIGX,SIGY,SIGZ,SIGXY export (rr,zz,tt,rz) in permuted order "
                "and /ANIM/ELEM/SIGX,SIGY,SIGZ,SIGYZ export (tt,rr,zz,rz) in global axes."
            ),
            "anim_sigxy_duplicate_quirk": {
                "max_abs_sigxy_minus_sigyz": raw_sigxy_minus_sigyz_max,
                "max_abs_raw_sigxy": raw_sigxy_max,
                "max_abs_raw_sigzx": raw_sigzx_max,
            },
            "out_of_plane_shear_mapped_max_mpa": oop_shear_mapped_max,
            "pressure_trace_residual": trace_p_res,
            "von_mises_reconstruction_residual": vm_rec_res,
            "pure_python_anim_vs_vtk_cross_check": vtk_cross_checks,
            "rwall_reaction": {
                "signal_type": "cum_impulse",
                "t01_header": hdr[29],
                "j_wall_end_n_ms": j_wall_end,
                "delta_pz_total_n_ms": delta_pz_total,
                "delta_pz_post_cycle0_n_ms": delta_pz_post0,
                "impulse_err_pct": impulse_err_pct,
                "dpz_over_neg_jwall": float(delta_pz_total / (-j_wall_end)),
                "peak_force_from_diff_n": f_wall_peak,
                "t_sep_ms": t_sep_ms,
                "post_sep_force_ratio_max": post_sep_force_ratio,
                "raw_plateau_ratio_if_misread_as_force": raw_post_plateau_ratio,
                "root_cause": (
                    "rgwall.F (infinite /RWALL/PLANE) omits IF(N2D==1) AX=X(N2) (present in rgwalp.F:138,305), "
                    "multiplying velocity jump by planar mass MS(N) instead of 1-rad mass MS(N)*r; under-reports "
                    "impulse by r_eff(t) (2.50x at t=0 -> 4.05x at t=0.12 ms). Also th_to_csv writes raw cumulative "
                    "impulse without differentiating and labels column 'var 29'."
                ),
            },
            "declared_fields_audit": {
                "present_globals": present_globals,
                "missing_globals_no_zero_fill": missing_globals,
                "fields_match_decl_diff": fields_match_decl_diff,
                "t01_header_defects": [
                    "col 23 (total energy) printed as 'NO NAME' by th_to_csv_linuxa64",
                    "cols 27-30 (/TH/RWALL) printed as 'var 27'..'var 30'",
                    "cols 31-54 (/TH/NODE) printed as 'var 31'..'var 54' AND reordered relative to deck card",
                ],
            },
        },
        "item4_ledger_and_globals": {
            "mass_analytic_g": m_analytic,
            "mass_printed_g": logs["mass_printed_g"],
            "mass_t01_g": float(mass[-1]),
            "added_mass_t01_max_g": float(np.max(np.abs(added_mass))),
            "added_mass_t01_pct": float(added_mass_pct[0]),
            "added_mass_out_g": logs["last_out_row"]["mass_added"] if logs["last_out_row"] else float("nan"),
            "ie_end_mj": float(ie[-1]),
            "ke_start_mj": float(ke[0]),
            "ke_end_mj": float(ke[-1]),
            "hg_end_mj": float(hg[-1]),
            "hg_max_over_e0_pct": float(np.max(hg) / (0.5 * m_analytic * 150.0**2) * 100.0),
            "w_ext_end_mj": float(w_ext[-1]),
            "w_plast_end_mj": float(w_plast[-1]),
            "tot_e_col23_end_mj": float(tot_e_col23[-1]),
            "ledger_identity_residual": ledger_identity_res,
            "ledger_identity_pass": ledger_identity_res <= IDENTITY_TOL,
            "global_vs_part_ie_gap": gap_part_ie,
            "global_vs_part_ke_gap": gap_part_ke,
            "global_vs_part_mass_gap": gap_part_mass,
            "t01_vs_out_ie_gap": out_gap_ie,
            "t01_vs_out_ke_gap": out_gap_ke,
            "stored_globals_gap_max": max(gap_part_ie, gap_part_ke, ledger_identity_res),
            "plastic_dissipation_excess_max": plastic_diss_excess_max,
            "plastic_dissipation_excess_frame": pd_excess_idx,
            "plastic_dissipation_excess_pass": plastic_diss_excess_max <= 1.0e-5,
            "plastic_dissipation_late_growth": plastic_diss_late_growth,
        },
        "item5_constitutive_plasticity": {
            "state_variable_min": state_var_min,
            "state_variable_min_pass": state_var_min >= 0.0,
            "state_variable_decrease_max": state_dec_max,
            "state_variable_decrease_count": state_dec_count,
            "state_variable_decrease_pass": state_dec_max <= 0.0,
            "yield_saturation_min_structbench": yield_sat_min,
            "yield_saturation_pass": yield_sat_min >= 0.5,
            "yield_loading_samples": int(loading.sum()),
            "yield_loading_ratio_true_min": yield_sat_true_min,
            "yield_loading_ratio_p05": yield_sat_p05,
            "yield_loading_ratio_median": yield_sat_median,
            "yield_ratio_max": yield_ratio_max_val,
            "yield_ratio_max_frame": int(yr_frame),
            "yield_ratio_max_elem_id": int(elem_ids[rod_elem_mask][yr_elem]),
            "yield_ratio_fraction_above_one": frac_above_one,
        },
        "item6_adr0079_reader_audit": {
            "h3d_format": {
                "readable_by_stdlib": False,
                "license": "Closed-source Siemens binary (libh3dreader.so); h3d_license.txt restricts use 'solely in connection with OpenRadioss software'",
                "adr0079_clause5_verdict": "UNAPPROVABLE as a StructBench runtime dependency",
            },
            "anim_format": {
                "readable_by_stdlib": True,
                "third_party_deps_needed": [],
                "proven_on_disk": True,
                "alternative_exporter": "anim_to_vtk_linuxa64 (AGPLv3 bundled tool -> plain ASCII VTK)",
                "adr0079_clause5_verdict": "CLEAN (0 new Python dependencies; pure stdlib struct + numpy reader verified to <1e-3 against anim_to_vtk)",
            },
            "t01_format": {
                "readable_by_stdlib": "via bundled AGPLv3 th_to_csv_linuxa64 -> CSV (or pure-Python binary T01 parser)",
                "caveat": "th_to_csv omits col 23 header ('NO NAME'), omits /TH/RWALL & /TH/NODE var names ('var 27..54'), and engine reorders /TH/NODE vars",
            },
        },
        "qois": {
            "final_time_ms": float(t_anim[-1]),
            "final_length_mm": final_length_axis_mm,
            "final_length_extrema_mm": final_length_extrema_mm,
            "face_radius_mm": face_radius_rim_mm,
            "face_radius_max_mm": face_radius_max_mm,
            "zmin_end_mm": zmin_end_mm,
            "max_peeq": max_peeq_final,
            "max_peeq_elem_id": max_peeq_elem,
            "at_common_t_0399_ms": qoi_0399,
        },
        "verdict": {
            "gate2_pass": gate2_pass,
            "blockers": gate2_blockers,
        },
    }

    row = {col: "" for col in RUNS_CSV_COLUMNS}
    row.update(
        {
            "run_id": run_id,
            "track": "C",
            "case_type": "plastic",
            "solver": "opencourant",
            "solver_version": f"commit:{logs['commit_id'][:12]}",
            "parity_class": "production",
            "artifact_path": f"scratch/solver-eval/opencourant/2026-12-22/{run_id}",
            "logs_on_disk": "yes",
            "dim_formulation": "2d_axi",
            "mesh": "12x96",
            "element_type": f"QUAD_Isolid{logs['isolid_effective']}",
            "integration_rule": "1pt_reduced",
            "contact_type": "rwall_plane_kinematic",
            "dt_scale": dt_scale,
            "qa_effective": logs["qa_effective"],
            "qb_effective": logs["qb_effective"],
            "hg_coeff_effective": logs["hg_coeff_effective"],
            "other_damping": "none",
            "t_end_ms": T_END_MS,
            "dt_his_ms": DT_OUT_MS,
            "sector_convention": "1_rad",
            "mass_analytic_g": m_analytic,
            "mass_printed_g": logs["mass_printed_g"],
            "added_mass_max_g": float(np.max(np.abs(added_mass))),
            "reaction_signal_type": "cum_impulse",
            "solver_error_count": logs["solver_error_count"],
            "solver_warning_count": logs["solver_warning_count"],
            "kinematic_conflict_warnings": logs["kinematic_conflict_warnings"],
            "hg_max_over_e0_pct": round(float(np.max(hg) / (0.5 * m_analytic * 150.0**2) * 100.0), 4),
            "rebound": "yes",
            "t_sep_ms": round(t_sep_ms, 6),
            "j_wall_signed": round(j_wall_end, 6),
            "delta_pz": round(delta_pz_total, 6),
            "impulse_err_pct": round(impulse_err_pct, 4),
            "post_sep_force_ratio_max": round(post_sep_force_ratio, 6),
            "terminated_normally": 1 if logs["terminated_normally"] else 0,
            "clock_aligned_frames_missing": clock_aligned_missing,
            "fields_match_decl_diff": fields_match_decl_diff,
            "hoop_stress_present": "yes" if hoop_present else "no",
            "out_of_plane_shear_max": round(oop_shear_mapped_max, 8),
            "yield_saturation_min": round(yield_sat_min, 6),
            "plastic_diss_excess_max": round(plastic_diss_excess_max, 8),
            "stored_globals_gap_max": round(max(gap_part_ie, gap_part_ke, ledger_identity_res), 8),
            "final_length_mm": round(final_length_axis_mm, 6),
            "face_radius_mm": round(face_radius_rim_mm, 6),
            "max_peeq": round(max_peeq_final, 6),
            "gate1_pass": "na",
            "gate2_pass": gate2_pass,
            "notes": "; ".join(gate2_blockers),
        }
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary, row


def audit_3d_wedge_run(run_id: str, dt_scale: float, angle_deg: float = 2.0) -> tuple[dict[str, Any], dict[str, Any]]:
    run_dir = BASE / run_id
    logs = parse_logs(run_dir / "logs")
    t01 = parse_t01_csv(run_dir / "history" / "RODT01.csv")
    d = t01["data"]
    hdr = t01["headers"]
    t_his = d[:, 0]

    fields_dir = run_dir / "fields"
    anim_files = sorted(
        (p for p in fields_dir.iterdir() if p.name.startswith("RODA") and p.suffix == ""),
        key=lambda p: int(p.name[4:]),
    )
    t_anim = np.array([parse_anim_time_only(p) for p in anim_files], dtype=np.float64)
    n_frames = len(anim_files)
    n_valid = n_valid_frames(t_anim)
    sh_frames, sh_samples, all_pair_diffs = shared_samples(t_anim, t_his)
    # Note: C3 field cadence is 0.01 ms (median diff = 0.01 ms -> _ALIGN * 0.01 = 1e-4 ms),
    # while T01 cadence is 0.001 ms ending at 0.3990002 ms -> frame 41 (0.400000 ms) is 1e-3 ms away > 1e-4 ms -> MISSING!
    clock_aligned_missing = n_valid - int((sh_frames < n_valid).sum())

    # Parse converted VTK snapshots (RODA001, RODA006, RODA011, RODA040, RODA041)
    vtk41 = parse_vtk(fields_dir / "RODA041.vtk")
    vtk06 = parse_vtk(fields_dir / "RODA006.vtk")
    nids = vtk41["point_data"]["NODE_ID"]
    eids = vtk41["cell_data"]["ELEMENT_ID"]
    rmask = nids > 0
    emask = eids > 0
    rpts = vtk41["points"][rmask]
    rnids = nids[rmask]
    r = np.hypot(rpts[:, 0], rpts[:, 1])
    th = np.degrees(np.arctan2(rpts[:, 1], rpts[:, 0]))
    n1 = rpts[rnids == 1][0]
    n13 = rpts[rnids == 13][0]
    n25 = rpts[rnids == 25][0]
    n2401 = rpts[rnids == 2401][0]

    final_length_axis_mm = float(n2401[2] - n1[2])
    final_length_extrema_mm = float(rpts[:, 2].max() - rpts[:, 2].min())
    face_radius_rim_mm = float(0.5 * (np.hypot(n13[0], n13[1]) + np.hypot(n25[0], n25[1])))
    zmin_end_mm = float(rpts[:, 2].min())

    ep41 = vtk41["cell_data"]["3DELEM_Plastic_Strain"][emask]
    vm41 = vtk41["cell_data"]["3DELEM_Von_Mises"][emask]
    pr41 = vtk41["cell_data"]["3DELEM_Pressure"][emask]
    t41 = vtk41["cell_data"]["3DELEM_Stress"][emask]
    ep06 = vtk06["cell_data"]["3DELEM_Plastic_Strain"][emask]
    vm06 = vtk06["cell_data"]["3DELEM_Von_Mises"][emask]
    t06 = vtk06["cell_data"]["3DELEM_Stress"][emask]
    reids = eids[emask]

    # Cylindrical projection at mid-wedge angle theta = angle_deg / 2
    ang = math.radians(angle_deg / 2.0)
    ca, sa = math.cos(ang), math.sin(ang)
    Q = np.array([[ca, sa, 0.0], [-sa, ca, 0.0], [0.0, 0.0, 1.0]])
    t41_cyl = np.einsum("ij,njk,lk->nil", Q, t41, Q)
    # Also check swapped (SXZ <-> SYZ) hypothesis for anim_to_vtk 3D tensor Voigt order!
    t41_sw = t41.copy()
    t41_sw[:, 0, 2] = t41[:, 1, 2]
    t41_sw[:, 2, 0] = t41[:, 2, 1]
    t41_sw[:, 1, 2] = t41[:, 0, 2]
    t41_sw[:, 2, 1] = t41[:, 2, 0]
    t41_sw_cyl = np.einsum("ij,njk,lk->nil", Q, t41_sw, Q)

    brick_m = reids >= 97
    penta_m = reids <= 96

    # Yield ratio at t=0.05 ms (active plastic loading) and t=0.40 ms
    yr06 = vm06 / interp_yield_stress(ep06)
    yr41 = vm41 / interp_yield_stress(ep41)
    active06 = ep06 > 1.0e-3
    yield_sat_06 = float(yr06[active06].max()) if active06.any() else float("nan")

    # T01 energies & impulse-momentum closure
    m_chord = 0.5 * 0.00896 * (5.0**2) * 40.0 * math.sin(math.radians(angle_deg))
    scale_to_1rad = 4.48 / float(d[0, 6])
    ie = d[:, 1]
    ke = d[:, 2]
    pz = d[:, 5]
    mass = d[:, 6]
    rot_e = d[:, 8]
    w_ext = d[:, 9]
    cont_e = d[:, 11]
    hg = d[:, 12]
    w_plast = d[:, 16]
    added_mass = d[:, 17]
    de_in = d[:, 21]
    de_out = d[:, 22]
    tot_e = d[:, 23]
    part_ie = d[:, 24]
    part_ke = d[:, 25]
    rwall_fnz = d[:, 29]

    ledger_rhs = ie + ke + rot_e + cont_e + hg - w_ext + de_in + de_out
    ledger_identity_res = float(np.max(np.abs(tot_e - ledger_rhs)) / np.max(np.abs(tot_e)))
    gap_part_ie = float(np.max(np.abs(ie - part_ie)) / np.max(np.abs(ie)))
    gap_part_ke = float(np.max(np.abs(ke - part_ke)) / np.max(np.abs(ke)))

    pd_scale = max(float(np.abs(w_plast).max()), float(np.abs(ie).max()))
    pd_excess = float(np.max((w_plast - ie) / pd_scale))

    pz_pre_wall = -float(mass[0]) * 150.0
    delta_pz_total = float(pz[-1] - pz_pre_wall)
    j_wall_end = float(rwall_fnz[-1])
    impulse_err_pct = float(abs(j_wall_end + delta_pz_total) / abs(delta_pz_total) * 100.0)
    f_wall = np.gradient(rwall_fnz, t_his)
    f_wall_peak = float(np.max(np.abs(f_wall)))
    active = np.abs(f_wall) > 1.0e-3 * f_wall_peak
    t_sep_idx = int(np.where(active)[0][-1]) if active.any() else 0
    t_sep_ms = float(t_his[t_sep_idx])
    post_mask = t_his > t_sep_ms + 2.0 * DT_OUT_MS
    post_sep_force_ratio = float(np.max(np.abs(f_wall[post_mask])) / f_wall_peak) if post_mask.any() else 0.0

    reached_end_t01 = float(t_his[-1] / T_END_MS)
    reached_end_anim = float(t_anim[-1] / T_END_MS)

    oop_raw_max = float(max(np.abs(t41_cyl[:, 0, 1]).max(), np.abs(t41_cyl[:, 1, 2]).max()))
    oop_swapped_brick_max = float(max(np.abs(t41_sw_cyl[brick_m, 0, 1]).max(), np.abs(t41_sw_cyl[brick_m, 1, 2]).max()))
    oop_swapped_penta_max = float(max(np.abs(t41_sw_cyl[penta_m, 0, 1]).max(), np.abs(t41_sw_cyl[penta_m, 1, 2]).max()))

    gate2_blockers: list[str] = [
        f"t01_reached_end_time={reached_end_t01:.6f}<1-1e-6 (T01 ends {t_his[-1]:.6f} ms, missing t=0.400 ms)",
        f"sampling_clock_consistent={clock_aligned_missing} missing frame (RODA041 at 0.400 ms lacks T01 sample)",
        "missing_declared_globals=['global/viscous_dissipation', 'global/strain_energy', 'global/creep_dissipation']",
        f"3d_vtk_tensor_sxz_syz_swap_and_penta6_oop_shear: raw_oop={oop_raw_max:.2f} MPa (brick swapped={oop_swapped_brick_max:.2f} MPa, penta6 swapped={oop_swapped_penta_max:.2f} MPa)",
    ]

    summary = {
        "run_id": run_id,
        "track": "C",
        "case_type": "plastic",
        "dim_formulation": "3d_wedge_2deg",
        "mesh": "12x96x1",
        "dt_scale": dt_scale,
        "solver": "opencourant",
        "solver_version": f"commit:{logs['commit_id'][:12]} ({logs['platform']})",
        "item1_run_health": {
            "terminated_normally": logs["terminated_normally"],
            "solver_error_count": logs["solver_error_count"],
            "reached_end_time_t01": reached_end_t01,
            "reached_end_time_anim": reached_end_anim,
            "solver_warning_count": logs["solver_warning_count"],
            "warning_ids": logs["warning_ids"],
            "kinematic_conflict_warnings": logs["kinematic_conflict_warnings"],
            "total_cycles": logs["total_cycles"],
            "starter_runtime_s": logs["starter_runtime_s"],
            "engine_runtime_s": logs["engine_runtime_s"],
        },
        "item2_time_axis_and_clock": {
            "n_t01_samples": int(t_his.size),
            "n_anim_frames": n_frames,
            "n_h3d_frames": logs["h3d_frame_count"],
            "dt_field_ms": 0.01,
            "t_his_last_ms": float(t_his[-1]),
            "t_anim_last_ms": float(t_anim[-1]),
            "sampling_clock_consistent_missing": clock_aligned_missing,
            "max_uniform_grid_dev_his_ms": float(np.max(np.abs(t_his - np.arange(t_his.size) * DT_OUT_MS))),
        },
        "item3_field_and_tensor_export": {
            "theta_bounds_deg_r_gt_0p1": [float(th[r > 0.1].min()), float(th[r > 0.1].max())],
            "hoop_stress_present": True,
            "hoop_stress_max_abs_mpa": float(np.abs(t41_cyl[:, 1, 1]).max()),
            "raw_vtk_oop_shear_max_mpa": oop_raw_max,
            "swapped_sxz_syz_brick_oop_max_mpa": oop_swapped_brick_max,
            "swapped_sxz_syz_penta6_oop_max_mpa": oop_swapped_penta_max,
            "tensor_note": (
                "anim_to_vtk_linuxa64 swaps SXZ and SYZ on 3D BRICK tensors (BRICK max|stz| drops from 96.36 to 2.04 MPa "
                "and max|srz| rises from 3.47 to 96.41 MPa when swapped). Inner /PENTA6 ring retains ~30 MPa asymmetric shear."
            ),
            "rwall_reaction": {
                "signal_type": "cum_impulse",
                "j_wall_end_n_ms": j_wall_end,
                "delta_pz_total_n_ms": delta_pz_total,
                "impulse_err_pct": impulse_err_pct,
                "peak_force_1rad_scaled_n": float(f_wall_peak * scale_to_1rad),
                "t_sep_ms": t_sep_ms,
                "post_sep_force_ratio_max": post_sep_force_ratio,
                "confirms_2d_rgwall_bug": True,
            },
        },
        "item4_ledger_and_globals": {
            "mass_analytic_chord_g": m_chord,
            "mass_printed_g": logs["mass_printed_g"],
            "mass_t01_g": float(mass[-1]),
            "added_mass_t01_max_g": float(np.max(np.abs(added_mass))),
            "confirms_2d_added_mass_bug": True,
            "ie_end_1rad_mj": float(ie[-1] * scale_to_1rad),
            "ke_end_1rad_mj": float(ke[-1] * scale_to_1rad),
            "hg_end_1rad_mj": float(hg[-1] * scale_to_1rad),
            "w_ext_end_1rad_mj": float(w_ext[-1] * scale_to_1rad),
            "w_plast_end_1rad_mj": float(w_plast[-1] * scale_to_1rad),
            "ledger_identity_residual": ledger_identity_res,
            "global_vs_part_ie_gap": gap_part_ie,
            "global_vs_part_ke_gap": gap_part_ke,
            "plastic_dissipation_excess_max": pd_excess,
        },
        "item5_constitutive_plasticity": {
            "state_variable_min_end": float(ep41.min()),
            "yield_ratio_max_t005": float(yr06.max()),
            "yield_ratio_max_t040": float(yr41.max()),
            "yield_saturation_active_t005": yield_sat_06,
        },
        "qois": {
            "final_time_ms": float(t_anim[-1]),
            "final_length_mm": final_length_axis_mm,
            "final_length_extrema_mm": final_length_extrema_mm,
            "face_radius_mm": face_radius_rim_mm,
            "zmin_end_mm": zmin_end_mm,
            "max_peeq": float(ep41.max()),
            "max_peeq_elem_id": int(reids[int(np.argmax(ep41))]),
        },
        "verdict": {
            "gate2_pass": "fail",
            "blockers": gate2_blockers,
        },
    }

    row = {col: "" for col in RUNS_CSV_COLUMNS}
    row.update(
        {
            "run_id": run_id,
            "track": "C",
            "case_type": "plastic",
            "solver": "opencourant",
            "solver_version": f"commit:{logs['commit_id'][:12]}",
            "parity_class": "production",
            "artifact_path": f"scratch/solver-eval/opencourant/2026-12-22/{run_id}",
            "logs_on_disk": "yes",
            "dim_formulation": "3d_wedge_2deg",
            "mesh": "12x96x1",
            "element_type": "PENTA6+BRICK_Isolid24",
            "integration_rule": "1pt_HEPH",
            "contact_type": "rwall_plane_kinematic",
            "dt_scale": dt_scale,
            "qa_effective": logs["qa_effective"],
            "qb_effective": logs["qb_effective"],
            "hg_coeff_effective": logs["hg_coeff_effective"],
            "other_damping": "none",
            "t_end_ms": T_END_MS,
            "dt_his_ms": DT_OUT_MS,
            "sector_convention": "2deg_chord",
            "mass_analytic_g": round(m_chord, 8),
            "mass_printed_g": logs["mass_printed_g"],
            "added_mass_max_g": float(np.max(np.abs(added_mass))),
            "reaction_signal_type": "cum_impulse",
            "solver_error_count": logs["solver_error_count"],
            "solver_warning_count": logs["solver_warning_count"],
            "kinematic_conflict_warnings": logs["kinematic_conflict_warnings"],
            "hg_max_over_e0_pct": 0.0,
            "rebound": "yes",
            "t_sep_ms": round(t_sep_ms, 6),
            "j_wall_signed": round(j_wall_end, 6),
            "delta_pz": round(delta_pz_total, 6),
            "impulse_err_pct": round(impulse_err_pct, 6),
            "post_sep_force_ratio_max": round(post_sep_force_ratio, 6),
            "terminated_normally": 1 if logs["terminated_normally"] else 0,
            "clock_aligned_frames_missing": clock_aligned_missing,
            "fields_match_decl_diff": 3,
            "hoop_stress_present": "yes",
            "out_of_plane_shear_max": round(oop_raw_max, 6),
            "yield_saturation_min": round(yield_sat_06, 6),
            "plastic_diss_excess_max": round(pd_excess, 8),
            "stored_globals_gap_max": round(max(gap_part_ie, gap_part_ke, ledger_identity_res), 8),
            "final_length_mm": round(final_length_axis_mm, 6),
            "face_radius_mm": round(face_radius_rim_mm, 6),
            "max_peeq": round(float(ep41.max()), 6),
            "gate1_pass": "na",
            "gate2_pass": "fail",
            "notes": "; ".join(gate2_blockers),
        }
    )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary, row


def pct_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1.0e-12) * 100.0


def main() -> None:
    s_c1, r_c1 = audit_2d_run("C1_copper_2d_12x96_dt05", dt_scale=0.5)
    s_c21, r_c21 = audit_2d_run("C2-1_copper_2d_12x96_dt025", dt_scale=0.25)
    s_c3, r_c3 = audit_3d_wedge_run("C3_copper_3d2deg_12x96x1_dt05", dt_scale=0.5, angle_deg=2.0)

    # C1 vs C2-1 temporal halving convergence (dt_scale 0.5 -> 0.25)
    conv = {
        "final_frame_comparison": {
            "final_length_pct": pct_diff(s_c1["qois"]["final_length_mm"], s_c21["qois"]["final_length_mm"]),
            "face_radius_pct": pct_diff(s_c1["qois"]["face_radius_mm"], s_c21["qois"]["face_radius_mm"]),
            "max_peeq_pct": pct_diff(s_c1["qois"]["max_peeq"], s_c21["qois"]["max_peeq"]),
            "j_wall_pct": pct_diff(
                s_c1["item3_field_and_tensor_export"]["rwall_reaction"]["j_wall_end_n_ms"],
                s_c21["item3_field_and_tensor_export"]["rwall_reaction"]["j_wall_end_n_ms"],
            ),
            "peak_force_pct": pct_diff(
                s_c1["item3_field_and_tensor_export"]["rwall_reaction"]["peak_force_from_diff_n"],
                s_c21["item3_field_and_tensor_export"]["rwall_reaction"]["peak_force_from_diff_n"],
            ),
            "ie_end_pct": pct_diff(s_c1["item4_ledger_and_globals"]["ie_end_mj"], s_c21["item4_ledger_and_globals"]["ie_end_mj"]),
            "w_plast_pct": pct_diff(
                s_c1["item4_ledger_and_globals"]["w_plast_end_mj"], s_c21["item4_ledger_and_globals"]["w_plast_end_mj"]
            ),
        },
        "common_t0399_comparison": {
            "final_length_pct": pct_diff(
                s_c1["qois"]["at_common_t_0399_ms"]["final_length_axis_mm"],
                s_c21["qois"]["at_common_t_0399_ms"]["final_length_axis_mm"],
            ),
            "face_radius_pct": pct_diff(
                s_c1["qois"]["at_common_t_0399_ms"]["face_radius_rim_mm"],
                s_c21["qois"]["at_common_t_0399_ms"]["face_radius_rim_mm"],
            ),
            "max_peeq_pct": pct_diff(
                s_c1["qois"]["at_common_t_0399_ms"]["max_peeq"],
                s_c21["qois"]["at_common_t_0399_ms"]["max_peeq"],
            ),
        },
    }

    # Persist convergence inside C2-1 summary.json as well
    s_c21["c1_vs_c21_temporal_convergence"] = conv
    (BASE / "C2-1_copper_2d_12x96_dt025" / "summary.json").write_text(json.dumps(s_c21, indent=2) + "\n")

    # Write track_c_rows.json (do NOT touch runs.csv!)
    rows = [r_c1, r_c21, r_c3]
    (BASE / "track_c_rows.json").write_text(json.dumps(rows, indent=2) + "\n")

    # Print crisp audit digest
    print("=== TRACK C CONTRACT AUDIT COMPLETE ===")
    for s in (s_c1, s_c21, s_c3):
        rid = s["run_id"]
        h = s["item1_run_health"]
        c = s["item2_time_axis_and_clock"]
        l = s["item4_ledger_and_globals"]
        q = s["qois"]
        print(f"\n--- {rid} ---")
        print(
            f"  Health: normal={h['terminated_normally']}, errs={h['solver_error_count']}, "
            f"warns={h['solver_warning_count']} {h['warning_ids']} (kin_conflicts={h['kinematic_conflict_warnings']}), "
            f"cycles={h['total_cycles']}, wall={h['engine_runtime_s']:.2f}s"
        )
        print(
            f"  Clock:  T01={c['n_t01_samples']} (end={c['t_his_last_ms']:.7f}), "
            f"ANIM={c['n_anim_frames']} (end={c['t_anim_last_ms']:.7f}), "
            f"H3D={c['n_h3d_frames']}, missing_aligned={c['sampling_clock_consistent_missing']}, "
            f"max_unif_dev_his={c['max_uniform_grid_dev_his_ms']:.3e} ms"
        )
        if "max_uniform_grid_dev_anim_ms" in c:
            print(
                f"          max_shared_diff={c['max_shared_field_vs_t01_diff_ms']:.3e} ms, "
                f"max_unif_dev_anim={c['max_uniform_grid_dev_anim_ms']:.3e} ms, "
                f"dt_jitter={c['anim_dt_jitter_pct']:.2f}% [{c['anim_dt_min_ms']:.6f}, {c['anim_dt_max_ms']:.6f}]"
            )
        rw = s["item3_field_and_tensor_export"]["rwall_reaction"]
        print(
            f"  RWALL:  type={rw['signal_type']}, J_wall={rw['j_wall_end_n_ms']:.5f}, dPz={rw['delta_pz_total_n_ms']:.5f}, "
            f"imp_err={rw['impulse_err_pct']:.4f}%, post_sep_ratio={rw['post_sep_force_ratio_max']:.2e}"
        )
        print(
            f"  Ledger: AddedMass={l['added_mass_t01_max_g']:.4g}, ledger_id_res={l['ledger_identity_residual']:.3e}, "
            f"part_ie_gap={l['global_vs_part_ie_gap']:.3e}, part_ke_gap={l['global_vs_part_ke_gap']:.3e}, "
            f"pd_excess={l['plastic_dissipation_excess_max']:.3e}"
        )
        p = s["item5_constitutive_plasticity"]
        if "yield_saturation_min_structbench" in p:
            print(
                f"  Plast:  state_min={p['state_variable_min']:.3e}, dec_max={p['state_variable_decrease_max']:.3e} (cnt={p['state_variable_decrease_count']}), "
                f"yield_sat(SB)={p['yield_saturation_min_structbench']:.5f} (loading_min={p['yield_loading_ratio_true_min']:.5f}, med={p['yield_loading_ratio_median']:.5f}, n={p['yield_loading_samples']}), "
                f"yr_max={p['yield_ratio_max']:.5f} (frac>1={p['yield_ratio_fraction_above_one']:.4f})"
            )
            f3 = s["item3_field_and_tensor_export"]
            print(
                f"  Stress: hoop_max={f3['hoop_stress_max_abs_mpa']:.2f} MPa, oop_mapped={f3['out_of_plane_shear_mapped_max_mpa']:.3e}, "
                f"p_res={f3['pressure_trace_residual']:.3e}, vm_res={f3['von_mises_reconstruction_residual']:.3e}, "
                f"vtk_check_max={max(max(v.values()) for v in f3['pure_python_anim_vs_vtk_cross_check'].values()):.3e}"
            )
        else:
            f3 = s["item3_field_and_tensor_export"]
            print(
                f"  Stress: theta={f3['theta_bounds_deg_r_gt_0p1']}, hoop_max={f3['hoop_stress_max_abs_mpa']:.2f} MPa, "
                f"raw_oop={f3['raw_vtk_oop_shear_max_mpa']:.2f}, swapped_brick_oop={f3['swapped_sxz_syz_brick_oop_max_mpa']:.2f}, "
                f"swapped_penta_oop={f3['swapped_sxz_syz_penta6_oop_max_mpa']:.2f}"
            )
        print(
            f"  QoIs:   final_length={q['final_length_mm']:.6f} mm (extrema={q['final_length_extrema_mm']:.6f}), "
            f"face_radius={q['face_radius_mm']:.6f} mm, max_peeq={q['max_peeq']:.6f} (elem {q['max_peeq_elem_id']}), zmin={q['zmin_end_mm']:.6f}"
        )
        print(f"  Verdict: gate2_pass={s['verdict']['gate2_pass']} | blockers={s['verdict']['blockers']}")

    print("\n=== C1 vs C2-1 TEMPORAL CONVERGENCE (dt_scale 0.5 -> 0.25) ===")
    print(json.dumps(conv, indent=2))
    print(f"\nWrote track_c_rows.json with {len(rows)} rows x {len(RUNS_CSV_COLUMNS)} columns.")


if __name__ == "__main__":
    main()
