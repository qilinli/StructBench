#!/usr/bin/env python3
"""Rigorous automated scorer for OpenCourant Track A (Gate 1, Table 4.3 & Section 6.3).

Reads each run's history/RODT01.csv, logs/ROD_0000.out, logs/ROD_0001.out, and input/ROD_0000.rad,
computes all Table 4.3 observables (1a..7b), 2.5*J_wall diagnostic, Audit 1/3/4 checks, and
empirical mesh convergence orders across A1-1..A1-3 (and A1-4 if present).
Writes per-run <run_id>/summary.json and track_a_rows.json (does NOT touch runs.csv).
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
SOLVER_NAME = "opencourant"
SOLVER_VERSION = "OpenCourant (cb760c20, 2026-10-11, Linux ARM64 DP)"

# Gate 1 analytical constants (1 rad axisymmetric sector, g-mm-ms)
R_ROD = 5.0
L_ROD = 20.0
V0 = 10.0
RHO = 0.001
E_MOD = 1000.0
C0 = math.sqrt(E_MOD / RHO)  # 1000.0 mm/ms
T_WAVE = 2.0 * L_ROD / C0  # 0.040 ms
M_ANALYTIC_ROD = 0.5 * RHO * (R_ROD ** 2) * L_ROD  # 0.250000 g
E0_ANALYTIC = 0.5 * M_ANALYTIC_ROD * (V0 ** 2)  # 12.500000 mJ
PZ0_ANALYTIC = -M_ANALYTIC_ROD * V0  # -2.500000 N*ms

# Section 6.3 canonical column order (67 columns)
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

# Run metadata table (matches run_track_a.py)
RUN_METADATA: dict[str, dict[str, Any]] = {
    "A1-1_2d_4x16_kin": {
        "track": "A1",
        "parity_class": "production",
        "nr": 4,
        "nz": 16,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Fast-path mesh ladder 4x16; node 1 u_r=0 restored",
    },
    "A1-2_2d_8x32_kin": {
        "track": "A1",
        "parity_class": "production",
        "nr": 8,
        "nz": 32,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Fast-path mesh ladder 8x32; node 1 u_r=0 restored",
    },
    "A1-3_2d_16x64_kin": {
        "track": "A1",
        "parity_class": "production",
        "nr": 16,
        "nz": 64,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Fast-path mesh ladder 16x64; node 1 u_r=0 restored",
    },
    "A1-4_2d_32x128_kin": {
        "track": "A1",
        "parity_class": "production",
        "nr": 32,
        "nz": 128,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Mesh ladder finest 32x128; node 1 u_r=0 restored",
    },
    "A2-1_2d_4x16_nobv": {
        "track": "A2",
        "parity_class": "diagnostic",
        "nr": 4,
        "nz": 16,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Bulk viscosity isolation (4x16, qa=qb=1e-6); diagnostic only",
    },
    "A2-2_2d_16x64_nobv": {
        "track": "A2",
        "parity_class": "diagnostic",
        "nr": 16,
        "nz": 64,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Bulk viscosity isolation (16x64, qa=qb=1e-6); diagnostic only",
    },
    "A3-1_2d_16x64_h005": {
        "track": "A3",
        "parity_class": "production",
        "nr": 16,
        "nz": 64,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Reduced hourglass viscosity (16x64, h=0.05, Icontrol=0)",
    },
    "A3-2_2d_16x64_h1e6": {
        "track": "A3",
        "parity_class": "diagnostic",
        "nr": 16,
        "nz": 64,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Near-zero hourglass viscosity (16x64, h=1e-6, Icontrol=0); diagnostic only, check C_cb",
    },
    "A3-3_2d_4x16_iframe2": {
        "track": "A3",
        "parity_class": "production",
        "nr": 4,
        "nz": 16,
        "contact_type": "kinematic_rwall_plane",
        "notes": "Corotational frame (4x16, Iframe=2)",
    },
    "A4-2_2d_4x16_dt05": {
        "track": "A4",
        "parity_class": "production",
        "nr": 4,
        "nz": 16,
        "contact_type": "kinematic_rwall_plane",
        "notes": "CFL time-step scale sensitivity (4x16, DT SCALE=0.5)",
    },
    "A5-3_2d_4x16_type5": {
        "track": "A5",
        "parity_class": "production",
        "nr": 4,
        "nz": 16,
        "contact_type": "penalty_inter_type5",
        "notes": "Penalty /INTER/TYPE5 vs fixed rigid QUAD wall (Z in [-1.25,0]); verifies r-weighted impulse in N2D3D=1",
    },
}


def trapz_window_mean(t: np.ndarray, y: np.ndarray, t_a: float, t_b: float) -> float:
    """Exact trapezoidal time average over [t_a, t_b] with linear endpoint interpolation."""
    mask = (t > t_a) & (t < t_b)
    t_inner = t[mask]
    y_inner = y[mask]
    y_a = float(np.interp(t_a, t, y))
    y_b = float(np.interp(t_b, t, y))
    t_win = np.concatenate(([t_a], t_inner, [t_b]))
    y_win = np.concatenate(([y_a], y_inner, [y_b]))
    return float(np.trapezoid(y_win, t_win) / (t_b - t_a))


def parse_starter_out(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")

    def find_float(pattern: str, block: str = text) -> float | None:
        m = re.search(pattern, block)
        return float(m.group(1)) if m else None

    def find_int(pattern: str, block: str = text) -> int | None:
        m = re.search(pattern, block)
        return int(m.group(1)) if m else None

    # Scope property parsing to PROPERTY SET NUMBER = 1 (rod)
    prop_match = re.search(
        r"PROPERTY SET NUMBER\s*[.\s]*=\s*1\b(.*?)(?:PROPERTY SET NUMBER\s*[.\s]*=\s*2\b|PARTS\n)",
        text,
        re.S,
    )
    prop_block = prop_match.group(1) if prop_match else text

    isolid = find_int(r"SOLID FORMULATION FLAG[.\s]*=\s*(\d+)", prop_block)
    iframe = find_int(r"COROTATIONAL SYSTEM FLAG[.\s]*=\s*(\d+)", prop_block)
    icontrol = find_int(r"SOLID DISTORTION CONTROL FLAG[.\s]*=\s*(\d+)", prop_block)
    n_int_pts = find_int(r"NUMBER OF INTEGRATION POINTS[.\s]*=\s*(\d+)", prop_block)
    qa = find_float(r"(?:QUADRATIC BULK VISCOSITY|VISCOSITY \(QA\) WILL BE USED)[.\s]*=\s*([0-9.eE+-]+)", prop_block)
    qb = find_float(r"(?:LINEAR BULK VISCOSITY|VISCOSITY \(QB\) WILL BE USED)[.\s]*=\s*([0-9.eE+-]+)", prop_block)
    hg = find_float(r"HOURGLASS VISCOSITY[.\s]*=\s*([0-9.eE+-]+)", prop_block)
    hg_damp = find_float(r"HOURGLASS NUMERICAL DAMPING[.\s]*=\s*([0-9.eE+-]+)", prop_block)
    ns_lam = find_float(r"NUMERICAL NAVIER STOKES VISCO\. LAMBDA[.\s]*=\s*([0-9.eE+-]+)", prop_block)
    ns_mu = find_float(r"NUMERICAL NAVIER STOKES VISCOSITY MU[.\s]*=\s*([0-9.eE+-]+)", prop_block)

    ndamp = find_int(r"NDAMP:\s*NUMBER OF RAYLEIGH DAMPING GROUPS[.\s]*(\d+)")

    # Part 1 mass from PART MASS & INERTIA
    part1_mass_m = re.search(
        r"PART\s*:\s*1,\s*rod\s*\n\s*Mass.*?\n\s*([0-9.eE+-]+)",
        text,
        re.S,
    )
    part1_mass = float(part1_mass_m.group(1)) if part1_mass_m else None

    # Total mass from TOTAL MASS AND MASS CENTER
    tot_mass_m = re.search(
        r"TOTAL MASS AND MASS CENTER\s*\n\s*-+\s*\n\s*MASS.*?\n\s*\n?\s*([0-9.eE+-]+)",
        text,
        re.S,
    )
    total_mass = float(tot_mass_m.group(1)) if tot_mass_m else None

    # Added mass at starter
    starter_added_mass = find_float(r"TOTAL ADDED MASS\s*=\s*([0-9.eE+-]+)")

    # Errors and warnings
    err_cnt = find_int(r"(\d+)\s+ERROR\(S\)")
    warn_cnt = find_int(r"(\d+)\s+WARNING\(S\)")

    # Warning 312 verbatim capture
    w312_m = re.search(
        r"(WARNING ID\s*:\s*312\b.*?SUMMARY OF POSSIBLE INCOMPATIBLE KINEMATIC CONDITIONS.*?)(?:\n\s*\n\s*STARTER STORAGE|\n\s*STARTER STORAGE)",
        text,
        re.S,
    )
    w312_verbatim = w312_m.group(1).strip() if w312_m else ""
    w312_count_m = re.search(r"(\d+)\s+INCOMPATIBLE KINEMATIC CONDITIONS IN MODEL", text)
    w312_count = int(w312_count_m.group(1)) if w312_count_m else 0

    rwall_nodes = find_int(r"RIGID WALL NUMBER[.\s]*1.*?NUMBER OF NODES[.\s]*(\d+)", text.replace("\n", " "))

    return {
        "isolid_effective": isolid,
        "iframe_effective": iframe,
        "icontrol_effective": icontrol,
        "n_integration_points": n_int_pts,
        "qa_effective": qa,
        "qb_effective": qb,
        "hg_coeff_effective": hg,
        "hg_num_damping": hg_damp,
        "ns_lambda": ns_lam,
        "ns_mu": ns_mu,
        "ndamp_groups": ndamp,
        "part1_mass_printed_g": part1_mass,
        "total_mass_printed_g": total_mass,
        "starter_added_mass_g": starter_added_mass,
        "starter_error_count": err_cnt if err_cnt is not None else 0,
        "starter_warning_count": warn_cnt if warn_cnt is not None else 0,
        "warning_312_count": w312_count,
        "warning_312_verbatim": w312_verbatim,
        "rwall_slave_nodes": rwall_nodes,
    }


def parse_engine_out(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")

    def find_float(pattern: str) -> float | None:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    def find_int(pattern: str) -> int | None:
        m = re.search(pattern, text)
        return int(m.group(1)) if m else None

    normal_term = "NORMAL TERMINATION" in text
    t_final = find_float(r"FINAL TIME[.\s]*([0-9.eE+-]+)")
    dt_his = find_float(r"TIME INTERVAL FOR TIME HISTORY PLOTS[.\s]*([0-9.eE+-]+)")
    dt_scale = find_float(r"TIME STEP SCALE FACTOR[.\s]*([0-9.eE+-]+)")
    total_cycles = find_int(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)")
    elapsed_m = re.search(r"ENGINE RUNTIME\s*=\s*([0-9.eE+-]+)s", text)
    engine_runtime_s = float(elapsed_m.group(1)) if elapsed_m else None

    # Parse last printed cycle ERROR % from engine table
    cycle_rows = re.findall(
        r"^\s*(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+\S+\s+\d+\s+([0-9.eE+-]+)%\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)",
        text,
        re.M,
    )
    last_engine_error_pct = float(cycle_rows[-1][3]) if cycle_rows else None
    max_engine_mass_added = max((float(r[10]) for r in cycle_rows), default=0.0)
    engine_err_count = len(re.findall(r"^\s*\*\*\s*ERROR", text, re.M))
    engine_warn_count = len(re.findall(r"^\s*WARNING ID\s*:", text, re.M))
    dtmin_stop = "TIME STEP LESS OR EQUAL DTMIN" in text

    return {
        "terminated_normally": normal_term and (engine_err_count == 0) and (not dtmin_stop),
        "raw_normal_termination_string": normal_term,
        "dtmin_stop": dtmin_stop,
        "t_end_ms": t_final,
        "dt_his_ms": dt_his,
        "dt_scale": dt_scale,
        "total_cycles": total_cycles,
        "engine_runtime_s": engine_runtime_s,
        "last_engine_error_pct": last_engine_error_pct,
        "engine_max_mass_added_g": max_engine_mass_added,
        "engine_error_count": engine_err_count,
        "engine_warning_count": engine_warn_count,
    }


def load_t01_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = [[float(x) for x in row] for row in reader if row]
    return headers, np.asarray(rows, dtype=np.float64)


def find_col(headers: list[str], exact: str | None = None, substr: str | None = None) -> int:
    if exact is not None:
        for idx, h in enumerate(headers):
            if h.strip() == exact:
                return idx
    if substr is not None:
        for idx, h in enumerate(headers):
            if substr in h:
                return idx
    raise KeyError(f"Column not found: exact={exact!r}, substr={substr!r} in {headers}")


def score_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    run_id = run_dir.name
    meta = RUN_METADATA[run_id]
    nr, nz = meta["nr"], meta["nz"]

    starter_info = parse_starter_out(run_dir / "logs" / "ROD_0000.out")
    engine_info = parse_engine_out(run_dir / "logs" / "ROD_0001.out")
    headers, data = load_t01_csv(run_dir / "history" / "RODT01.csv")

    t = data[:, find_col(headers, exact="time")]
    ie = data[:, find_col(headers, exact="INTERNAL ENERGY")]
    ke = data[:, find_col(headers, exact="KINETIC ENERGY")]
    px = data[:, find_col(headers, exact="X-MOMENTUM")]
    py = data[:, find_col(headers, exact="Y-MOMENTUM")]
    pz = data[:, find_col(headers, exact="Z-MOMENTUM")]
    mass_glob = data[:, find_col(headers, exact="MASS")]
    dt_arr = data[:, find_col(headers, exact="TIME STEP")]
    w_ext = data[:, find_col(headers, exact="EXTERNAL WORK")]
    con_e = data[:, find_col(headers, exact="CONTACT ENERGY")]
    hg = data[:, find_col(headers, exact="HOURGLASS ENERGY")]
    el_con_e = data[:, find_col(headers, exact="ELASTIC CONTACT ENERGY")]
    fr_con_e = data[:, find_col(headers, exact="FRICTIONAL CONTACT ENERGY")]
    da_con_e = data[:, find_col(headers, exact="DAMPING CONTACT ENERGY")]
    pl_work = data[:, find_col(headers, exact="PLASTIC WORK")]
    added_mass_t01 = data[:, find_col(headers, exact="ADDED MASS")]
    pct_added_mass_t01 = data[:, find_col(headers, exact="PERCENTAGE ADDED MASS")]
    no_name = data[:, find_col(headers, exact="NO NAME")]

    # Part 1 (rod) history
    rod_ie = data[:, find_col(headers, substr="IE")]
    # Be careful: "INTERNAL ENERGY" doesn't contain "IE", only "rod ... IE " does
    rod_ie_idx = [i for i, h in enumerate(headers) if h.startswith("rod") and "IE" in h][0]
    rod_ke_idx = [i for i, h in enumerate(headers) if h.startswith("rod") and "KE" in h][0]
    rod_mass_idx = [i for i, h in enumerate(headers) if h.startswith("rod") and "MASS" in h][0]
    rod_ie = data[:, rod_ie_idx]
    rod_ke = data[:, rod_ke_idx]
    rod_mass = data[:, rod_mass_idx]

    # Wall / interface reaction column
    wall_cols = [i for i, h in enumerate(headers) if h.startswith("wall push") or h.startswith("wall inter")]
    if not wall_cols:
        raise KeyError(f"Wall reaction column not found in {headers}")
    wall_sig = data[:, wall_cols[0]]
    wall_col_name = headers[wall_cols[0]]

    # Cross-section VZ sensors (face and mid-rod)
    face_cols: list[tuple[int, int]] = []
    mid_cols: list[tuple[int, int]] = []
    axis_chk_cols: list[int] = []
    for i, h in enumerate(headers):
        m_f = re.search(r"face_r(\d+)", h)
        if m_f:
            face_cols.append((int(m_f.group(1)), i))
        m_m = re.search(r"mid_r(\d+)", h)
        if m_m:
            mid_cols.append((int(m_m.group(1)), i))
        if "axis_n1" in h:
            axis_chk_cols.append(i)

    face_cols.sort(key=lambda x: x[0])
    mid_cols.sort(key=lambda x: x[0])
    assert len(face_cols) == nr + 1, f"Expected {nr+1} face_r cols, got {len(face_cols)}"
    assert len(mid_cols) == nr + 1, f"Expected {nr+1} mid_r cols, got {len(mid_cols)}"
    vz_face = data[:, [idx for _, idx in face_cols]]  # shape (N, nr+1)
    vz_mid = data[:, [idx for _, idx in mid_cols]]    # shape (N, nr+1)

    # Audit 4: axis node 1 DOF verification (DY, VY, DX)
    axis_n1_dy_max = float(np.max(np.abs(data[:, axis_chk_cols[0]]))) if len(axis_chk_cols) >= 1 else math.nan
    axis_n1_vy_max = float(np.max(np.abs(data[:, axis_chk_cols[1]]))) if len(axis_chk_cols) >= 2 else math.nan
    axis_n1_dx_max = float(np.max(np.abs(data[:, axis_chk_cols[2]]))) if len(axis_chk_cols) >= 3 else math.nan

    # Section 4.2 Conserved Mechanical Energy (HG is OUTSIDE IE in OpenCourant, verified by NO NAME = IE+KE+HG-W_ext+CON)
    ie_phys = ie
    e_cons = ke + ie_phys + el_con_e

    # Audit 1: Global vs Part 1 KE/IE/Mass consistency & T01 ADDED MASS anomaly
    m_rod_printed = starter_info["part1_mass_printed_g"]
    ke_glob_vs_part1_max_abs = float(np.max(np.abs(ke - rod_ke)))
    ke_glob_vs_part1_max_pct = 100.0 * ke_glob_vs_part1_max_abs / E0_ANALYTIC
    ie_glob_vs_part1_max_abs = float(np.max(np.abs(ie - rod_ie)))
    t01_added_mass_max = float(np.max(added_mass_t01))
    t01_pct_added_mass_max = float(np.max(pct_added_mass_t01))
    ledger_check_max = float(np.max(np.abs(no_name - (ie + ke + hg - w_ext + con_e))))

    # Phase 1: Free Flight FF: t in [0, 0.095 ms]
    ff_mask = (t >= 0.0) & (t <= 0.095)
    e0_ff = float(e_cons[0])
    pz_ff = float(pz[0])
    ff_energy_drift_pct = float(100.0 * np.max(np.abs(e_cons[ff_mask] - e0_ff)) / e0_ff)
    ff_momentum_drift_pct = float(100.0 * np.max(np.abs(pz[ff_mask] - pz_ff)) / abs(pz_ff))

    # Audit 3: Automatic signal type classification (force vs cum_impulse)
    max_sig = float(np.max(np.abs(wall_sig)))
    late_cut = 0.30 if t[-1] > 0.35 else max(0.18, float(t[-1]) - 0.04)
    late_mask = t > late_cut
    late_abs_max = float(np.max(np.abs(wall_sig[late_mask])))
    late_std = float(np.std(wall_sig[late_mask]))
    late_mean = float(np.mean(wall_sig[late_mask]))

    if max_sig == 0.0:
        signal_type = "zero"
    elif late_abs_max / max_sig < 1e-3:
        signal_type = "force"
    elif late_std / max_sig < 1e-4 and abs(late_mean) / max_sig > 0.5:
        signal_type = "cum_impulse"
    else:
        signal_type = "ambiguous"

    # Compute instantaneous force F_wall(t) and raw total impulse J_raw
    dt_step = np.diff(t)
    if signal_type == "cum_impulse":
        # Backward difference at t[k] for interval (t[k-1], t[k]), 0 at k=0
        f_wall = np.zeros_like(wall_sig)
        f_wall[1:] = np.diff(wall_sig) / dt_step
        j_raw = float(wall_sig[-1])
    elif signal_type == "force":
        f_wall = wall_sig.copy()
        j_raw = float(np.trapezoid(f_wall, t))
    else:
        f_wall = np.zeros_like(wall_sig)
        j_raw = 0.0

    # Phase 2: First Contact IMP: first index where contact activates
    contact_active_idx = np.where(
        (np.abs(wall_sig) > 0.0)
        | (np.abs(w_ext) > 0.0)
        | (np.abs(con_e) > 0.0)
        | (np.abs(el_con_e) > 0.0)
    )[0]
    i_imp = int(contact_active_idx[0])
    i_imp_minus = max(0, i_imp - 1)
    t_imp_minus = float(t[i_imp_minus])
    t_imp_plus = float(t[i_imp])

    # Formula #2: Impact-step work discrepancy
    d_mech_imp = (ie_phys[i_imp] + ke[i_imp]) - (ie_phys[i_imp_minus] + ke[i_imp_minus])
    d_wext_imp = w_ext[i_imp] - w_ext[i_imp_minus]
    imp_step_work_disc_pct = float(100.0 * (d_mech_imp - d_wext_imp) / e0_ff)
    imp_step_raw_jump_pct = float(100.0 * d_mech_imp / e0_ff)

    # Phase 3: Contact Pulse CON: t_sep is last sample with |F_wall| > 1e-3 * max|F_wall|
    f_peak = float(np.max(np.abs(f_wall)))
    active_f_idx = np.where(np.abs(f_wall) > 1e-3 * f_peak)[0]
    i_sep = int(active_f_idx[-1])
    # If cumulative impulse, f_wall[i_sep] is interval (t[i_sep-1], t[i_sep]), so contact ended by t[i_sep]
    t_sep = float(t[i_sep])
    wext_sep = float(w_ext[i_sep])
    wext_sep_over_e0_pct = float(100.0 * wext_sep / e0_ff)

    # Check impact-face VZ at separation and estimate max wall penetration via z(t) = 1.0 + int vz dt
    face_vz_at_sep_min = float(np.min(vz_face[i_sep]))
    face_vz_post_mean = float(np.mean(vz_face[t > t_sep]))
    z_face_est = 1.0 + np.vstack(
        [np.zeros((1, nr + 1)), np.cumsum(0.5 * (vz_face[:-1] + vz_face[1:]) * dt_step[:, None], axis=0)]
    )
    max_penetration_mm = float(max(0.0, -np.min(z_face_est)))
    max_penetration_pct_elem = float(100.0 * max_penetration_mm / (L_ROD / nz))

    # Phase 4: Post-Rebound Free Vibration POST: t in [t_sep, t_end]
    t_end = float(t[-1])
    reached_end_time = t_end >= 0.795
    terminated_ok = bool(engine_info["terminated_normally"] and reached_end_time)
    k_windows = int(math.floor((t_end - t_sep) / T_WAVE))
    assert k_windows >= 1, f"Expected >=1 POST wave window, got {k_windows} (t_sep={t_sep}, t_end={t_end})"

    wk_e_cons = np.array(
        [trapz_window_mean(t, e_cons, t_sep + k * T_WAVE, t_sep + (k + 1) * T_WAVE) for k in range(k_windows)]
    )
    wk_pz = np.array(
        [trapz_window_mean(t, pz, t_sep + k * T_WAVE, t_sep + (k + 1) * T_WAVE) for k in range(k_windows)]
    )
    wk_mid_t = np.array([t_sep + (k + 0.5) * T_WAVE for k in range(k_windows)])

    # #3: Separation-transit unaccounted energy error (W_0)
    sep_transit_err_pct = float(100.0 * abs(wk_e_cons[0] - e0_ff) / e0_ff)
    sep_transit_signed_pct = float(100.0 * (wk_e_cons[0] - e0_ff) / e0_ff)
    sep_transit_wext_adj_err_pct = float(100.0 * abs(wk_e_cons[0] - (e0_ff + wext_sep)) / e0_ff)

    # #4a: Post-rebound transit-averaged mean error
    e_cons_post_mean = float(np.mean(wk_e_cons))
    post_mean_err_pct = float(100.0 * abs(e_cons_post_mean - e0_ff) / e0_ff)
    post_mean_signed_pct = float(100.0 * (e_cons_post_mean - e0_ff) / e0_ff)

    # #4b: Post-rebound energy oscillation ripple (linearly detrended over all POST samples)
    post_mask = t >= t_sep
    t_post = t[post_mask]
    e_post = e_cons[post_mask]
    slope_raw, intercept_raw = np.polyfit(t_post, e_post, 1)
    e_tilde = e_post - (slope_raw * t_post + intercept_raw)
    post_ripple_pct = float(100.0 * (np.max(e_tilde) - np.min(e_tilde)) / e0_ff)

    # #4c: Post-rebound free-flight leak slope (OLS over window averages W_0..W_{K-1})
    if k_windows >= 2:
        leak_slope_signed_pct_per_ms, _ = np.polyfit(wk_mid_t, 100.0 * wk_e_cons / e0_ff, 1)
    else:
        leak_slope_signed_pct_per_ms = 100.0 * slope_raw / e0_ff
    post_leak_slope_pct_per_ms = float(abs(leak_slope_signed_pct_per_ms))

    # #5a: Hourglass energy fraction
    hg_max_over_e0_pct = float(100.0 * np.max(hg) / e0_ff)
    hg_end_over_e0_pct = float(100.0 * hg[-1] / e0_ff)

    # #5b: Cross-section velocity checkerboard metric C_cb at both stations over POST
    def checkerboard_series(vz_mat: np.ndarray) -> np.ndarray:
        # vz_mat shape (N, nr+1), second difference across i = 1 .. nr-1
        diff2 = np.abs(vz_mat[:, :-2] - 2.0 * vz_mat[:, 1:-1] + vz_mat[:, 2:])
        return np.max(diff2, axis=1) / (4.0 * V0)

    ccb_face = checkerboard_series(vz_face)[post_mask]
    ccb_mid = checkerboard_series(vz_mid)[post_mask]
    ccb_face_rms = float(np.sqrt(np.mean(ccb_face ** 2)))
    ccb_face_max = float(np.max(ccb_face))
    ccb_mid_rms = float(np.sqrt(np.mean(ccb_mid ** 2)))
    ccb_mid_max = float(np.max(ccb_mid))
    checkerboard_rms = max(ccb_face_rms, ccb_mid_rms)
    checkerboard_max = max(ccb_face_max, ccb_mid_max)

    # #6a: Rebound restitution & translational KE (use M_rod = 0.250 g!)
    pz_post_mean = float(np.mean(wk_pz))
    cor = float(-pz_post_mean / pz_ff)
    ke_trans = float((pz_post_mean ** 2) / (2.0 * M_ANALYTIC_ROD))
    ke_trans_over_e0_pct = float(100.0 * ke_trans / e0_ff)
    rebound_bool = (pz_post_mean > 0.0) and (0.135 <= t_sep <= 0.165)

    # #6b: Post-rebound IE floor & momentum constancy
    ie_floor_post_pct = float(100.0 * np.min(ie_phys[post_mask]) / e0_ff)
    post_momentum_osc_pct = float(100.0 * np.max(np.abs(pz[post_mask] - pz_post_mean)) / abs(pz_ff))

    # #7a: Impulse-momentum balance (sign-aligned per Audit 3)
    delta_pz = float(pz_post_mean - pz_ff)  # > 0
    if j_raw < 0.0:
        reaction_sign_conv = "rod_on_wall (-z, opposite to +delta_pz)"
        j_wall_signed = float(j_raw)
    else:
        reaction_sign_conv = "wall_on_rod (+z, same sign as +delta_pz; negated for J_wall+delta_pz)"
        j_wall_signed = float(-j_raw)
    impulse_err_pct = float(100.0 * abs(j_wall_signed + delta_pz) / abs(delta_pz))

    # Prompt diagnostic: 2.5 * J_wall (R/2 = 2.5 mm axisymmetric radial weighting factor diagnostic)
    j_wall_times_2p5 = float(2.5 * j_wall_signed)
    impulse_2p5_err_pct = float(100.0 * abs(j_wall_times_2p5 + delta_pz) / abs(delta_pz))
    j_ratio_delta_pz_over_j = float(delta_pz / abs(j_wall_signed)) if j_wall_signed != 0.0 else math.nan

    # #7b: Post-separation force zeroing (t > t_sep + 2 * dt_his)
    dt_his_eff = float(np.median(dt_step))
    after_sep_mask = t > (t_sep + 2.0 * dt_his_eff)
    post_sep_force_ratio_max = float(np.max(np.abs(f_wall[after_sep_mask])) / f_peak) if np.any(after_sep_mask) else 0.0

    contact_energy_end_over_e0_pct = float(100.0 * con_e[-1] / e0_ff)
    contact_energy_max_over_e0_pct = float(100.0 * np.max(np.abs(con_e)) / e0_ff)
    el_contact_energy_max_over_e0_pct = float(100.0 * np.max(np.abs(el_con_e)) / e0_ff)

    # Gate 1 per-criterion pass/fail checks (Table 4.3)
    is_penalty = meta["contact_type"].startswith("penalty")
    imp_thresh = 0.2 if is_penalty else 0.5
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
        "audit1_no_spurious_added_mass": t01_added_mass_max == 0.0,
        "audit1_glob_vs_part_ke": ke_glob_vs_part1_max_pct < 0.01,
    }
    # Diagnostic runs cannot claim Gate 1 pass (Audit 5)
    all_physics_pass = all(checks.values())
    gate1_verdict = "pass" if (all_physics_pass and meta["parity_class"] == "production") else "fail"

    total_errors = starter_info["starter_error_count"] + engine_info["engine_error_count"]
    total_warnings = starter_info["starter_warning_count"] + engine_info["engine_warning_count"]

    other_damping_desc = (
        f"NDAMP={starter_info['ndamp_groups']},hg_damp={starter_info['hg_num_damping']},"
        f"ns_lam={starter_info['ns_lambda']},ns_mu={starter_info['ns_mu']}"
    )

    summary = {
        "run_id": run_id,
        "track": meta["track"],
        "parity_class": meta["parity_class"],
        "mesh": f"{nr}x{nz}",
        "nr": nr,
        "nz": nz,
        "h_elem_mm": R_ROD / nr,
        "contact_type": meta["contact_type"],
        "starter": starter_info,
        "engine": engine_info,
        "audit1_mass_and_ke": {
            "mass_analytic_rod_g": M_ANALYTIC_ROD,
            "part1_mass_printed_g": m_rod_printed,
            "total_mass_printed_g": starter_info["total_mass_printed_g"],
            "starter_added_mass_g": starter_info["starter_added_mass_g"],
            "engine_max_mass_added_g": engine_info["engine_max_mass_added_g"],
            "t01_added_mass_max_g": t01_added_mass_max,
            "t01_pct_added_mass_max": t01_pct_added_mass_max,
            "ke_glob_vs_part1_max_abs": ke_glob_vs_part1_max_abs,
            "ke_glob_vs_part1_max_pct": ke_glob_vs_part1_max_pct,
            "ie_glob_vs_part1_max_abs": ie_glob_vs_part1_max_abs,
            "ledger_no_name_residual_max": ledger_check_max,
        },
        "audit3_contact_signal": {
            "column_name": wall_col_name,
            "reaction_signal_type": signal_type,
            "sign_convention": reaction_sign_conv,
            "j_raw": j_raw,
            "j_wall_signed": j_wall_signed,
            "f_peak": f_peak,
            "j_wall_times_2p5": j_wall_times_2p5,
            "impulse_2p5_err_pct": impulse_2p5_err_pct,
            "ratio_delta_pz_over_abs_j_wall": j_ratio_delta_pz_over_j,
        },
        "audit4_axis_bc": {
            "warning_312_count": starter_info["warning_312_count"],
            "warning_312_verbatim": starter_info["warning_312_verbatim"],
            "axis_node1_dy_max_mm": axis_n1_dy_max,
            "axis_node1_vy_max_mm_per_ms": axis_n1_vy_max,
            "axis_node1_dx_max_mm": axis_n1_dx_max,
            "axis_dof_dropped": (axis_n1_dy_max > 1e-12) or (axis_n1_vy_max > 1e-12) or (axis_n1_dx_max > 1e-12),
        },
        "phases": {
            "n_samples": int(len(t)),
            "dt_his_median_ms": dt_his_eff,
            "t_imp_minus_ms": t_imp_minus,
            "t_imp_plus_ms": t_imp_plus,
            "t_sep_ms": t_sep,
            "t_end_ms": t_end,
            "reached_end_time": reached_end_time,
            "k_post_windows": k_windows,
            "face_vz_at_sep_min": face_vz_at_sep_min,
            "face_vz_post_mean": face_vz_post_mean,
            "max_penetration_mm": max_penetration_mm,
            "max_penetration_pct_elem": max_penetration_pct_elem,
        },
        "metrics_table_4_3": {
            "1a_ff_energy_drift_pct": ff_energy_drift_pct,
            "1b_ff_momentum_drift_pct": ff_momentum_drift_pct,
            "2_imp_step_work_disc_pct": imp_step_work_disc_pct,
            "2_imp_step_raw_jump_pct": imp_step_raw_jump_pct,
            "wext_sep_over_e0_pct": wext_sep_over_e0_pct,
            "3_sep_transit_err_pct": sep_transit_err_pct,
            "3_sep_transit_signed_pct": sep_transit_signed_pct,
            "3_sep_transit_wext_adj_err_pct": sep_transit_wext_adj_err_pct,
            "4a_post_mean_err_pct": post_mean_err_pct,
            "4a_post_mean_signed_pct": post_mean_signed_pct,
            "4b_post_ripple_pct": post_ripple_pct,
            "4c_post_leak_slope_pct_per_ms": post_leak_slope_pct_per_ms,
            "4c_post_leak_slope_signed_pct_per_ms": float(leak_slope_signed_pct_per_ms),
            "5a_hg_max_over_e0_pct": hg_max_over_e0_pct,
            "5a_hg_end_over_e0_pct": hg_end_over_e0_pct,
            "5b_checkerboard_face_rms": ccb_face_rms,
            "5b_checkerboard_face_max": ccb_face_max,
            "5b_checkerboard_mid_rms": ccb_mid_rms,
            "5b_checkerboard_mid_max": ccb_mid_max,
            "5b_checkerboard_rms": checkerboard_rms,
            "5b_checkerboard_max": checkerboard_max,
            "6a_rebound": rebound_bool,
            "6a_t_sep_ms": t_sep,
            "6a_cor": cor,
            "6a_ke_trans_over_e0_pct": ke_trans_over_e0_pct,
            "6b_ie_floor_post_pct": ie_floor_post_pct,
            "6b_post_momentum_osc_pct": post_momentum_osc_pct,
            "7a_j_wall_signed": j_wall_signed,
            "7a_delta_pz": delta_pz,
            "7a_impulse_err_pct": impulse_err_pct,
            "7a_2p5_j_wall": j_wall_times_2p5,
            "7a_2p5_impulse_err_pct": impulse_2p5_err_pct,
            "7b_post_sep_force_ratio_max": post_sep_force_ratio_max,
            "contact_energy_end_over_e0_pct": contact_energy_end_over_e0_pct,
            "contact_energy_max_over_e0_pct": contact_energy_max_over_e0_pct,
            "el_contact_energy_max_over_e0_pct": el_contact_energy_max_over_e0_pct,
        },
        "checks": checks,
        "gate1_pass": gate1_verdict,
        "failed_checks": [k for k, v in checks.items() if not v],
    }

    # Build Section 6.3 canonical runs.csv row dict
    rel_artifact = f"scratch/solver-eval/opencourant/2026-12-22/{run_id}"
    row = {
        "run_id": run_id,
        "track": meta["track"],
        "case_type": "elastic",
        "solver": SOLVER_NAME,
        "solver_version": SOLVER_VERSION,
        "parity_class": meta["parity_class"],
        "artifact_path": rel_artifact,
        "logs_on_disk": "yes",
        "dim_formulation": "2d_axi",
        "mesh": f"{nr}x{nz}",
        "element_type": f"QUAD-2D(Isolid={starter_info['isolid_effective']},Iframe={starter_info['iframe_effective']},Icontrol={starter_info['icontrol_effective']})",
        "integration_rule": f"{starter_info['n_integration_points']}pt_reduced",
        "contact_type": meta["contact_type"],
        "dt_scale": engine_info["dt_scale"],
        "qa_effective": starter_info["qa_effective"],
        "qb_effective": starter_info["qb_effective"],
        "hg_coeff_effective": starter_info["hg_coeff_effective"],
        "other_damping": other_damping_desc,
        "t_end_ms": round(t_end, 6),
        "dt_his_ms": engine_info["dt_his_ms"],
        "sector_convention": "2d_axi_1rad",
        "mass_analytic_g": M_ANALYTIC_ROD,
        "mass_printed_g": m_rod_printed,
        "added_mass_max_g": t01_added_mass_max,
        "reaction_signal_type": signal_type,
        "solver_error_count": total_errors,
        "solver_warning_count": total_warnings,
        "kinematic_conflict_warnings": starter_info["warning_312_count"],
        "e0_ff": round(e0_ff, 6),
        "ff_energy_drift_pct": round(ff_energy_drift_pct, 6),
        "imp_step_work_disc_pct": round(imp_step_work_disc_pct, 6),
        "wext_sep_over_e0_pct": round(wext_sep_over_e0_pct, 6),
        "sep_transit_err_pct": round(sep_transit_err_pct, 6),
        "post_mean_err_pct": round(post_mean_err_pct, 6),
        "post_ripple_pct": round(post_ripple_pct, 6),
        "post_leak_slope_pct_per_ms": round(post_leak_slope_pct_per_ms, 6),
        "hg_max_over_e0_pct": round(hg_max_over_e0_pct, 6),
        "ie_floor_post_pct": round(ie_floor_post_pct, 6),
        "contact_energy_end_over_e0_pct": round(contact_energy_end_over_e0_pct, 6),
        "rebound": "yes" if rebound_bool else "no",
        "t_sep_ms": round(t_sep, 6),
        "pz_ff": round(pz_ff, 6),
        "pz_post_mean": round(pz_post_mean, 6),
        "ff_momentum_drift_pct": round(ff_momentum_drift_pct, 6),
        "post_momentum_osc_pct": round(post_momentum_osc_pct, 6),
        "cor": round(cor, 6),
        "ke_trans_over_e0_pct": round(ke_trans_over_e0_pct, 6),
        "j_wall_signed": round(j_wall_signed, 6),
        "delta_pz": round(delta_pz, 6),
        "impulse_err_pct": round(impulse_err_pct, 6),
        "post_sep_force_ratio_max": round(post_sep_force_ratio_max, 8),
        "checkerboard_rms": round(checkerboard_rms, 6),
        "checkerboard_max": round(checkerboard_max, 6),
        "terminated_normally": 1 if terminated_ok else 0,
        "clock_aligned_frames_missing": "",
        "fields_match_decl_diff": "",
        "hoop_stress_present": "",
        "out_of_plane_shear_max": "",
        "yield_saturation_min": "",
        "plastic_diss_excess_max": "",
        "stored_globals_gap_max": "",
        "final_length_mm": "",
        "face_radius_mm": "",
        "max_peeq": "",
        "gate1_pass": gate1_verdict,
        "gate2_pass": "na",
        "notes": (
            f"{meta['notes']}; 2.5*J_wall_err={impulse_2p5_err_pct:.2f}%; "
            f"T01_ADDED_MASS={t01_added_mass_max:.3f}g({t01_pct_added_mass_max:.0f}%); "
            f"KE_glob_vs_part1_max={ke_glob_vs_part1_max_pct:.2f}%; "
            f"axis_n1_DY_max={axis_n1_dy_max:.2e}"
        ),
    }
    assert list(row.keys()) == RUNS_CSV_COLUMNS
    return summary, row


def compute_convergence_orders(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ladder_ids = [rid for rid in ("A1-1_2d_4x16_kin", "A1-2_2d_8x32_kin", "A1-3_2d_16x64_kin", "A1-4_2d_32x128_kin") if rid in summaries]
    if len(ladder_ids) < 2:
        return {}

    metrics = [
        ("wext_sep_abs_pct", lambda s: abs(s["metrics_table_4_3"]["wext_sep_over_e0_pct"])),
        ("imp_step_raw_jump_abs_pct", lambda s: abs(s["metrics_table_4_3"]["2_imp_step_raw_jump_pct"])),
        ("sep_transit_err_pct", lambda s: s["metrics_table_4_3"]["3_sep_transit_err_pct"]),
        ("post_mean_err_pct", lambda s: s["metrics_table_4_3"]["4a_post_mean_err_pct"]),
        ("post_ripple_pct", lambda s: s["metrics_table_4_3"]["4b_post_ripple_pct"]),
        ("post_leak_slope_pct_per_ms", lambda s: s["metrics_table_4_3"]["4c_post_leak_slope_pct_per_ms"]),
        ("hg_max_over_e0_pct", lambda s: s["metrics_table_4_3"]["5a_hg_max_over_e0_pct"]),
        ("post_momentum_osc_pct", lambda s: s["metrics_table_4_3"]["6b_post_momentum_osc_pct"]),
        ("ie_floor_post_pct", lambda s: s["metrics_table_4_3"]["6b_ie_floor_post_pct"]),
        ("impulse_err_pct", lambda s: s["metrics_table_4_3"]["7a_impulse_err_pct"]),
        ("impulse_2p5_err_pct", lambda s: s["metrics_table_4_3"]["7a_2p5_impulse_err_pct"]),
        ("ke_glob_vs_part1_max_pct", lambda s: s["audit1_mass_and_ke"]["ke_glob_vs_part1_max_pct"]),
    ]

    out: dict[str, Any] = {"ladder_runs": ladder_ids, "orders": {}}
    for name, fn in metrics:
        vals = [fn(summaries[rid]) for rid in ladder_ids]
        pair_orders = []
        for k in range(len(vals) - 1):
            v_c, v_f = vals[k], vals[k + 1]
            if v_c > 0 and v_f > 0:
                p = math.log2(v_c / v_f)
            else:
                p = math.nan
            pair_orders.append({
                "pair": f"{ladder_ids[k]}->{ladder_ids[k+1]}",
                "coarse": v_c,
                "fine": v_f,
                "order_p": None if math.isnan(p) else round(p, 4),
            })
        out["orders"][name] = pair_orders
    return out


def main() -> None:
    run_dirs = [
        BASE_DIR / rid
        for rid in RUN_METADATA
        if (BASE_DIR / rid / "history" / "RODT01.csv").exists()
    ]
    if not run_dirs:
        raise SystemExit("No completed runs found under " + str(BASE_DIR))

    summaries: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for rd in run_dirs:
        summary, row = score_run(rd)
        summaries[rd.name] = summary
        rows.append(row)
        (rd / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    conv = compute_convergence_orders(summaries)
    (BASE_DIR / "track_a_convergence.json").write_text(json.dumps(conv, indent=2) + "\n")
    (BASE_DIR / "track_a_rows.json").write_text(json.dumps(rows, indent=2) + "\n")

    # Print readable console summary
    hdr = (
        f"{'run_id':<24} {'mesh':<7} {'1a%':>6} {'1b%':>6} {'2%':>7} {'Wext%':>7} "
        f"{'3%':>6} {'4a%':>6} {'4b%':>6} {'4c%/ms':>7} {'5a%':>6} {'Ccb_r':>6} {'Ccb_m':>6} "
        f"{'COR':>6} {'KEtr%':>6} {'IEfl%':>6} {'P_osc%':>7} {'7a%':>6} {'2.5J%':>6} {'7b':>8} {'Pass':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for rid, s in summaries.items():
        m = s["metrics_table_4_3"]
        print(
            f"{rid:<24} {s['mesh']:<7} "
            f"{m['1a_ff_energy_drift_pct']:6.4f} {m['1b_ff_momentum_drift_pct']:6.4f} "
            f"{m['2_imp_step_work_disc_pct']:7.3f} {m['wext_sep_over_e0_pct']:7.3f} "
            f"{m['3_sep_transit_err_pct']:6.2f} {m['4a_post_mean_err_pct']:6.2f} "
            f"{m['4b_post_ripple_pct']:6.2f} {m['4c_post_leak_slope_pct_per_ms']:7.2f} "
            f"{m['5a_hg_max_over_e0_pct']:6.2f} {m['5b_checkerboard_rms']:6.4f} {m['5b_checkerboard_max']:6.4f} "
            f"{m['6a_cor']:6.4f} {m['6a_ke_trans_over_e0_pct']:6.2f} "
            f"{m['6b_ie_floor_post_pct']:6.2f} {m['6b_post_momentum_osc_pct']:7.4f} "
            f"{m['7a_impulse_err_pct']:6.2f} {m['7a_2p5_impulse_err_pct']:6.2f} "
            f"{m['7b_post_sep_force_ratio_max']:8.2e} {s['gate1_pass']:>5}"
        )

    print("\n=== Audit 1 & Audit 4 Diagnostics ===")
    for rid, s in summaries.items():
        a1 = s["audit1_mass_and_ke"]
        a3 = s["audit3_contact_signal"]
        a4 = s["audit4_axis_bc"]
        print(
            f"{rid:<24} M_p1={a1['part1_mass_printed_g']:.4f} T01_ADD_M={a1['t01_added_mass_max_g']:.3f} "
            f"KE_g-p1={a1['ke_glob_vs_part1_max_pct']:.3f}% W312={a4['warning_312_count']} "
            f"n1_DY={a4['axis_node1_dy_max_mm']:.1e} sig={a3['reaction_signal_type']} "
            f"dPz/|J|={a3['ratio_delta_pz_over_abs_j_wall']:.4f}"
        )

    if conv:
        print("\n=== Empirical Mesh Convergence Orders (A1) ===")
        for metric_name, pairs in conv["orders"].items():
            parts = [f"{p['pair']}: {p['coarse']:.4f}->{p['fine']:.4f} (p={p['order_p']})" for p in pairs]
            print(f"  {metric_name:<28}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
