#!/usr/bin/env python3
"""Automated Table 4.3 scorer for OpenCourant Track B (3D Thin Axisymmetric Wedge) runs.

Reads each run's input/meta.json, logs/ROD_0000.out, logs/ROD_0001.out, and history/RODT01.csv,
writes <run_id>/summary.json, and writes track_b_rows.json conforming to Section 6.3 of
SOLVER_VERIFICATION.md.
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

T_WAVE_MS = 0.040
T_FF_END_MS = 0.095
V0_MM_MS = 10.0
R_MM = 5.0
L_MM = 20.0
RHO_G_MM3 = 0.001

CSV_COLUMNS = [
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


def parse_starter_out(path: Path) -> dict[str, Any]:
    txt = path.read_text(errors="replace")
    info: dict[str, Any] = {}

    m = re.search(r"CommitID:\s*([0-9a-f]+)", txt)
    info["commit_id"] = m.group(1) if m else "unknown"

    m = re.search(r"^\s*(\d+)\s+ERROR\(S\)", txt, re.MULTILINE)
    info["error_count"] = int(m.group(1)) if m else -1

    m = re.search(r"^\s*(\d+)\s+WARNING\(S\)", txt, re.MULTILINE)
    info["warning_count"] = int(m.group(1)) if m else -1

    info["warning_758_count"] = len(re.findall(r"^WARNING ID\s*:\s*758\b", txt, re.MULTILINE))
    info["warning_312_count"] = len(re.findall(r"^WARNING ID\s*:\s*312\b", txt, re.MULTILINE))

    m = re.search(r"(\d+)\s+INCOMPATIBLE KINEMATIC CONDITIONS IN MODEL", txt)
    info["incompatible_kinematic_conditions"] = int(m.group(1)) if m else 0

    m = re.search(r"SOLID FORMULATION FLAG[.\s]*=\s*(\d+)", txt)
    info["isolid_echo"] = int(m.group(1)) if m else None

    m = re.search(r"SMALL STRAIN FLAG[.\s]*=\s*(\d+)", txt)
    info["ismstr_echo"] = int(m.group(1)) if m else None

    m = re.search(r"COROTATIONAL SYSTEM FLAG[.\s]*=\s*(\d+)", txt)
    info["iframe_echo"] = int(m.group(1)) if m else None

    m = re.search(r"HOURGLASS NUMERICAL DAMPING[.\s]*=\s*([+-]?[\d.E+-]+)", txt)
    info["dn_echo"] = float(m.group(1)) if m else None

    m = re.search(r"(?:QUADRATIC BULK VISCOSITY|VISCOSITY \(QA\) WILL BE USED)[.\s]*=\s*([+-]?[\d.E+-]+)", txt)
    info["qa_echo"] = float(m.group(1)) if m else None

    m = re.search(r"(?:LINEAR BULK VISCOSITY|VISCOSITY \(QB\) WILL BE USED)[.\s]*=\s*([+-]?[\d.E+-]+)", txt)
    info["qb_echo"] = float(m.group(1)) if m else None

    m = re.search(r"HOURGLASS VISCOSITY[.\s]*=\s*([+-]?[\d.E+-]+)", txt)
    info["h_echo"] = float(m.group(1)) if m else None

    m = re.search(r"CRITICAL DAMPING FACTOR[.\s=]+([+-]?[\d.E+-]+)", txt)
    info["vis_s_echo"] = float(m.group(1)) if m else None

    m = re.search(r"MINIMUM GAP[.\s=]+([+-]?[\d.E+-]+)", txt)
    info["gapmin_echo"] = float(m.group(1)) if m else None

    m = re.search(r"TOTAL ADDED MASS\s*=\s*([+-]?[\d.E+-]+)", txt)
    info["total_added_mass_starter"] = float(m.group(1)) if m else None

    # Total model mass
    m = re.search(
        r"TOTAL MASS AND MASS CENTER\s*-+\s*MASS\s+X\s+Y\s+Z\s+([+-]?[\d.E+-]+)",
        txt,
        re.MULTILINE,
    )
    info["total_mass_starter"] = float(m.group(1)) if m else None

    # Part 1 (rod) mass
    m = re.search(
        r"PART\s*:\s*1,\s*rod\s*\n\s*Mass[^\n]*\n\s*([+-]?[\d.E+-]+)",
        txt,
    )
    info["part1_rod_mass_starter"] = float(m.group(1)) if m else None

    # Rigid wall node count (if present)
    m = re.search(r"RIGID WALL NUMBER[.\s]*1[\s\S]*?NUMBER OF NODES[.\s]*(\d+)", txt)
    info["rwall_node_count"] = int(m.group(1)) if m else None

    return info


def parse_engine_out(path: Path) -> dict[str, Any]:
    txt = path.read_text(errors="replace")
    info: dict[str, Any] = {}
    info["terminated_normally"] = "NORMAL TERMINATION" in txt
    m = re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", txt)
    info["total_cycles"] = int(m.group(1)) if m else None
    m = re.search(r"ELAPSED TIME\s*=\s*([+-]?[\d.]+)\s*s", txt)
    info["engine_elapsed_s"] = float(m.group(1)) if m else None
    m = re.search(r"TIME STEP SCALE FACTOR[.\s]*([+-]?[\d.E+-]+)", txt)
    info["dt_scale_echo"] = float(m.group(1)) if m else None
    return info


def window_trapz_mean(t: np.ndarray, y: np.ndarray, ta: float, tb: float) -> float:
    """Exact trapezoidal time average of piecewise-linear series y(t) over [ta, tb]."""
    ya = float(np.interp(ta, t, y))
    yb = float(np.interp(tb, t, y))
    inside = (t > ta) & (t < tb)
    tw = np.concatenate(([ta], t[inside], [tb]))
    yw = np.concatenate(([ya], y[inside], [yb]))
    return float(np.trapezoid(yw, tw) / (tb - ta))


def score_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = json.loads((run_dir / "input" / "meta.json").read_text())
    starter = parse_starter_out(run_dir / "logs" / "ROD_0000.out")
    engine = parse_engine_out(run_dir / "logs" / "ROD_0001.out")

    csv_path = run_dir / "history" / "RODT01.csv"
    with csv_path.open() as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]
        data = np.array([[float(x) for x in row] for row in reader], dtype=np.float64)

    col = {h: i for i, h in enumerate(headers)}
    t = data[:, col["time"]]
    ie = data[:, col["INTERNAL ENERGY"]]
    ke = data[:, col["KINETIC ENERGY"]]
    px = data[:, col["X-MOMENTUM"]]
    py = data[:, col["Y-MOMENTUM"]]
    pz = data[:, col["Z-MOMENTUM"]]
    mass_glob = data[:, col["MASS"]]
    dt_arr = data[:, col["TIME STEP"]]
    wext = data[:, col["EXTERNAL WORK"]]
    con = data[:, col["CONTACT ENERGY"]]
    hg = data[:, col["HOURGLASS ENERGY"]]
    econ = data[:, col["ELASTIC CONTACT ENERGY"]]
    fcon = data[:, col["FRICTIONAL CONTACT ENERGY"]]
    dcon = data[:, col["DAMPING CONTACT ENERGY"]]
    added_mass = data[:, col["ADDED MASS"]]
    tot_no_name = data[:, col["NO NAME"]]

    # Part 1 (rod) channels
    rod_ie_idx = [i for i, h in enumerate(headers) if h.startswith("rod") and h.endswith("IE")][0]
    rod_ke_idx = [i for i, h in enumerate(headers) if h.startswith("rod") and h.endswith("KE")][0]
    rod_mass_idx = [i for i, h in enumerate(headers) if h.startswith("rod") and h.endswith("MASS")][0]
    rod_ie = data[:, rod_ie_idx]
    rod_ke = data[:, rod_ke_idx]
    rod_mass = data[:, rod_mass_idx]

    # Reaction channel (wall_push or plate_contact)
    react_candidates = [
        i for i, h in enumerate(headers) if h.startswith("wall_push") or h.startswith("plate_contact")
    ]
    assert len(react_candidates) == 1, f"Expected 1 reaction column, got {react_candidates}"
    react_sig = data[:, react_candidates[0]]

    # Radial VZ sensor columns for face_r0..face_rN and mid_r0..mid_rN, plus DZ for facedz_r0..facedz_rN
    nr = int(meta["nr"])
    face_vz_cols = []
    mid_vz_cols = []
    face_dz_cols = []
    for k in range(nr + 1):
        fc = [i for i, h in enumerate(headers) if re.search(rf"\bface_r{k}\b", h)]
        mc = [i for i, h in enumerate(headers) if re.search(rf"\bmid_r{k}\b", h)]
        dc = [i for i, h in enumerate(headers) if re.search(rf"\bfacedz_r{k}\b", h)]
        assert len(fc) == 1 and len(mc) == 1 and len(dc) == 1, (k, fc, mc, dc)
        face_vz_cols.append(fc[0])
        mid_vz_cols.append(mc[0])
        face_dz_cols.append(dc[0])

    face_vz = data[:, face_vz_cols]  # shape (T, nr+1)
    mid_vz = data[:, mid_vz_cols]    # shape (T, nr+1)
    face_dz = data[:, face_dz_cols]  # shape (T, nr+1)

    # Verify VZ sensors start at -V0 and DZ starts at 0
    assert np.allclose(face_vz[0], -V0_MM_MS, rtol=1e-5), f"face_vz[0]={face_vz[0]}"
    assert np.allclose(mid_vz[0], -V0_MM_MS, rtol=1e-5), f"mid_vz[0]={mid_vz[0]}"
    assert np.allclose(face_dz[0], 0.0, atol=1e-12), f"face_dz[0]={face_dz[0]}"

    # Audit 1: Mass & ledger consistency
    m_analytic = float(meta["mass_analytic_g"])
    m_rod_printed = float(starter["part1_rod_mass_starter"])
    m_total_printed = float(starter["total_mass_starter"])
    m_rod_rel_err = abs(m_rod_printed - m_analytic) / m_analytic
    m_tot_rel_err = abs(m_total_printed - m_analytic) / m_analytic
    added_mass_max = float(np.max(np.abs(added_mass)))

    # Verify ledger identity in OpenCourant: NO NAME == IE + KE + HG + CON - W_ext (wait: check sign of W_ext)
    # In OpenCourant, W_ext is negative when wall removes energy, so IE + KE + HG + CON - W_ext == E0 == NO NAME?
    # Let's check both signs!
    ledger_res_minus = float(np.max(np.abs(tot_no_name - (ie + ke + hg + con - wext))))
    ledger_res_plus = float(np.max(np.abs(tot_no_name - (ie + ke + hg + con + wext))))
    # Since HG is separate from IE in OpenRadioss/OpenCourant:
    ie_phys = ie.copy()
    e_cons = ke + ie_phys + econ

    # Phase FF: t in [0, 0.095 ms]
    ff_mask = t <= T_FF_END_MS
    e0 = float(ke[0])
    e0_analytic = 0.5 * m_analytic * (V0_MM_MS**2)
    pz0 = float(pz[0])
    pz0_analytic = -m_analytic * V0_MM_MS

    # 1a & 1b
    ff_energy_drift_pct = float(np.max(np.abs(e_cons[ff_mask] - e0)) / e0 * 100.0)
    ff_momentum_drift_pct = float(np.max(np.abs(pz[ff_mask] - pz0)) / abs(pz0) * 100.0)

    # Audit 3: Signal-type identification for wall/interface reaction channel
    # Check post-rebound plateau vs decay to zero
    late_mask = t >= 0.25
    max_abs_sig = float(np.max(np.abs(react_sig)))
    end_abs_sig = float(abs(react_sig[-1]))
    late_ptp = float(np.ptp(react_sig[late_mask]))
    if max_abs_sig > 0 and end_abs_sig > 0.5 * max_abs_sig and late_ptp < 1e-3 * max_abs_sig:
        reaction_signal_type = "cum_impulse"
        # Instantaneous force via backward finite difference dJ/dt
        f_wall = np.zeros_like(react_sig)
        f_wall[1:] = np.diff(react_sig) / np.diff(t)
    else:
        reaction_signal_type = "force"
        f_wall = react_sig.copy()

    # Phase IMP: first contact activation
    contact_active = (np.abs(react_sig) > 1e-12) | (np.abs(wext) > 1e-12) | (np.abs(econ) > 1e-12)
    active_idxs = np.where(contact_active)[0]
    assert len(active_idxs) > 0, "Contact never activated!"
    idx_imp = int(active_idxs[0])
    assert idx_imp >= 1
    t_imp_minus = float(t[idx_imp - 1])
    t_imp_plus = float(t[idx_imp])

    # #2 Impact-step work discrepancy (exact Table 4.3 formula)
    d_ie_ke_imp = (ie_phys[idx_imp] + ke[idx_imp]) - (ie_phys[idx_imp - 1] + ke[idx_imp - 1])
    d_wext_imp = wext[idx_imp] - wext[idx_imp - 1]
    imp_step_work_disc_pct = float((d_ie_ke_imp - d_wext_imp) / e0 * 100.0)
    # Also including elastic contact energy (relevant for penalty contact)
    d_econs_imp = e_cons[idx_imp] - e_cons[idx_imp - 1]
    imp_step_econs_disc_pct = float((d_econs_imp - d_wext_imp) / e0 * 100.0)

    # Phase CON -> t_sep: last sample with |F_wall| > 1e-3 * max|F_wall|
    f_peak = float(np.max(np.abs(f_wall)))
    assert f_peak > 0.0
    con_idxs = np.where(np.abs(f_wall) > 1.0e-3 * f_peak)[0]
    idx_sep = int(con_idxs[-1])
    t_sep = float(t[idx_sep])

    # Verify impact-face nodes have positive velocity & z > 0 after separation
    post_mask = t >= t_sep
    dt_his_median = float(np.median(np.diff(t)))

    # Whole wave-transit windows W_k = [t_sep + k*T_wave, t_sep + (k+1)*T_wave]
    t_end_actual = float(t[-1])
    n_win = int(math.floor((t_end_actual - t_sep) / T_WAVE_MS))
    assert n_win >= 10, f"Too few post-rebound wave transits: {n_win}"

    win_econs = []
    win_pz = []
    win_tmid = []
    for k in range(n_win):
        ta = t_sep + k * T_WAVE_MS
        tb = t_sep + (k + 1) * T_WAVE_MS
        win_econs.append(window_trapz_mean(t, e_cons, ta, tb))
        win_pz.append(window_trapz_mean(t, pz, ta, tb))
        win_tmid.append(0.5 * (ta + tb))

    win_econs_arr = np.array(win_econs)
    win_pz_arr = np.array(win_pz)
    win_tmid_arr = np.array(win_tmid)

    # #3 Separation-transit unaccounted energy error (W_0)
    econs_w0 = float(win_econs_arr[0])
    wext_sep = float(wext[idx_sep])
    wext_sep_over_e0_pct = float(wext_sep / e0 * 100.0)
    sep_transit_err_pct = float(abs(econs_w0 - e0) / e0 * 100.0)
    sep_transit_work_adj_err_pct = float(abs(econs_w0 - (e0 + wext_sep)) / e0 * 100.0)

    # #4a Post-rebound transit-averaged mean error
    econs_post_mean = float(np.mean(win_econs_arr))
    post_mean_err_pct = float(abs(econs_post_mean - e0) / e0 * 100.0)
    post_mean_signed_err_pct = float((econs_post_mean - e0) / e0 * 100.0)
    post_mean_work_adj_err_pct = float(abs(econs_post_mean - (e0 + wext_sep)) / e0 * 100.0)

    # #4b Post-rebound energy oscillation ripple (linearly detrended over POST)
    t_post = t[post_mask]
    e_post = e_cons[post_mask]
    slope_det, intercept_det = np.polyfit(t_post, e_post, 1)
    e_detrend = e_post - (slope_det * t_post + intercept_det)
    post_ripple_pct = float((np.max(e_detrend) - np.min(e_detrend)) / e0 * 100.0)

    # #4c Post-rebound free-flight leak slope (OLS over W_k, k=0..K-1)
    y_norm_pct = win_econs_arr / e0 * 100.0
    slope_ols_signed, _ = np.polyfit(win_tmid_arr, y_norm_pct, 1)
    post_leak_slope_pct_per_ms = float(abs(slope_ols_signed))

    # #5a Hourglass energy fraction
    hg_max_over_e0_pct = float(np.max(hg) / e0 * 100.0)

    # #5b Cross-section velocity checkerboard metric C_cb over POST
    # C_cb(z_m, t) = 1/(4*v0) * max_{1 <= i <= nr-1} |v_z(r_{i-1}) - 2*v_z(r_i) + v_z(r_{i+1})|
    d2_face = np.abs(face_vz[post_mask, :-2] - 2.0 * face_vz[post_mask, 1:-1] + face_vz[post_mask, 2:])
    d2_mid = np.abs(mid_vz[post_mask, :-2] - 2.0 * mid_vz[post_mask, 1:-1] + mid_vz[post_mask, 2:])
    ccb_face = np.max(d2_face, axis=1) / (4.0 * V0_MM_MS)
    ccb_mid = np.max(d2_mid, axis=1) / (4.0 * V0_MM_MS)
    ccb_face_rms = float(np.sqrt(np.mean(ccb_face**2)))
    ccb_face_max = float(np.max(ccb_face))
    ccb_mid_rms = float(np.sqrt(np.mean(ccb_mid**2)))
    ccb_mid_max = float(np.max(ccb_mid))
    checkerboard_rms = max(ccb_face_rms, ccb_mid_rms)
    checkerboard_max = max(ccb_face_max, ccb_mid_max)

    # #6a Rebound restitution & translational KE (strictly using M_rod!)
    pz_post_mean = float(np.mean(win_pz_arr))
    rebound = pz_post_mean > 0.0 and float(np.mean(face_vz[-1])) > 0.0
    cor = float(-pz_post_mean / pz0)
    m_rod_eff = float(rod_mass[0])
    ke_trans = float((pz_post_mean**2) / (2.0 * m_rod_eff))
    ke_trans_over_e0_pct = float(ke_trans / e0 * 100.0)

    # #6b Post-rebound IE floor & momentum constancy
    ie_floor_post_pct = float(np.min(ie_phys[post_mask]) / e0 * 100.0)
    post_momentum_osc_pct = float(np.max(np.abs(pz[post_mask] - pz_post_mean)) / abs(pz0) * 100.0)

    # #7a Impulse-momentum balance
    delta_pz = float(pz_post_mean - pz0)
    if reaction_signal_type == "cum_impulse":
        j_wall_signed = float(react_sig[-1])
    else:
        con_slice = (t >= t_imp_minus) & (t <= t_sep)
        j_wall_signed = float(np.trapezoid(f_wall[con_slice], t[con_slice]))
    # OpenCourant FNZ is force/impulse of rod on wall (-z), opposite sign to +delta_pz.
    impulse_err_pct = float(abs(j_wall_signed + delta_pz) / abs(delta_pz) * 100.0)

    # #7b Post-separation force zeroing
    after_sep_mask = t > (t_sep + 2.0 * dt_his_median)
    post_sep_force_ratio_max = float(np.max(np.abs(f_wall[after_sep_mask])) / f_peak)

    # Contact energy & penetration diagnostics
    contact_energy_end_over_e0_pct = float(con[-1] / e0 * 100.0)
    contact_energy_max_over_e0_pct = float(np.max(con) / e0 * 100.0)
    damping_contact_energy_max_over_e0_pct = float(np.max(np.abs(dcon)) / e0 * 100.0)
    # Initial impact face is at z = 1.0, wall contact plane is at z = 0.0 -> penetration = max(0, -(1.0 + dz))
    z_face_min = float(np.min(1.0 + face_dz))
    max_penetration_mm = max(0.0, -z_face_min)
    dz_elem = L_MM / int(meta["nz"])
    max_penetration_pct_elem = float(max_penetration_mm / dz_elem * 100.0)

    # Part KE vs global KE consistency
    ke_part_global_post_mean_diff = float(abs(np.mean(ke[post_mask]) - np.mean(rod_ke[post_mask])))

    # Evaluate Table 4.3 pass/fail flags individually
    is_penalty = meta["contact"] == "type7"
    checks = {
        "audit1_mass_match": m_rod_rel_err <= 1.0e-5,
        "audit1_added_mass_zero": added_mass_max <= 1.0e-12 and (starter["total_added_mass_starter"] == 0.0),
        "audit2_zero_errors": starter["error_count"] == 0,
        "audit2_no_warn758": starter["warning_758_count"] == 0,
        "engine_normal_term": engine["terminated_normally"],
        "1a_ff_energy_drift": ff_energy_drift_pct < 0.01,
        "1b_ff_momentum_drift": ff_momentum_drift_pct < 0.01,
        "2_imp_step_work_disc": abs(imp_step_work_disc_pct) < (0.2 if is_penalty else 0.5),
        "3_sep_transit_err": sep_transit_err_pct < 1.0,
        "4a_post_mean_err": post_mean_err_pct < 1.0,
        "4b_post_ripple": post_ripple_pct < 0.5,
        "4c_post_leak_slope": post_leak_slope_pct_per_ms < 0.5,
        "5a_hg_fraction": hg_max_over_e0_pct < 1.0,
        "5b_checkerboard": (checkerboard_rms < 0.05) and (checkerboard_max < 0.15),
        "6a_rebound_and_cor": rebound and (0.135 <= t_sep <= 0.165) and (cor >= 0.90),
        "6b_ie_floor_and_mom": (ie_floor_post_pct < 2.0) and (post_momentum_osc_pct < 0.05),
        "7a_impulse_balance": impulse_err_pct < 1.0,
        "7b_post_sep_force_zero": post_sep_force_ratio_max < 1.0e-3,
    }
    if is_penalty:
        checks["a5_penetration_lt_5pct"] = max_penetration_pct_elem < 5.0

    # Strict Gate 1 pass requires parity_class == "production" AND all checks True
    all_physics_pass = all(checks.values())
    if meta["parity_class"] != "production":
        gate1_pass = "na"
    else:
        gate1_pass = "pass" if all_physics_pass else "fail"

    failed_checks = [k for k, v in checks.items() if not v]

    # Build summary.json
    summary = {
        "run_id": meta["run_id"],
        "meta": meta,
        "starter_audit": starter,
        "engine_audit": engine,
        "mass_audit": {
            "mass_analytic_g": m_analytic,
            "part1_rod_mass_starter_g": m_rod_printed,
            "total_mass_starter_g": m_total_printed,
            "rod_mass_rel_err": m_rod_rel_err,
            "total_mass_rel_err": m_tot_rel_err,
            "added_mass_max_g": added_mass_max,
            "e0_ff": e0,
            "e0_analytic": e0_analytic,
            "pz0_ff": pz0,
            "pz0_analytic": pz0_analytic,
            "ke_part_global_post_mean_diff": ke_part_global_post_mean_diff,
            "ledger_res_ie_ke_hg_con_minus_wext": ledger_res_minus,
            "ledger_res_ie_ke_hg_con_plus_wext": ledger_res_plus,
        },
        "phases": {
            "t_ff_end_ms": T_FF_END_MS,
            "t_imp_minus_ms": t_imp_minus,
            "t_imp_plus_ms": t_imp_plus,
            "t_sep_ms": t_sep,
            "t_end_actual_ms": t_end_actual,
            "n_post_windows": n_win,
            "dt_his_median_ms": dt_his_median,
            "dt_min_ms": float(np.min(dt_arr)),
            "dt_max_ms": float(np.max(dt_arr)),
        },
        "observables_table_4_3": {
            "1a_ff_energy_drift_pct": ff_energy_drift_pct,
            "1b_ff_momentum_drift_pct": ff_momentum_drift_pct,
            "2_imp_step_work_disc_pct": imp_step_work_disc_pct,
            "2_imp_step_econs_disc_pct": imp_step_econs_disc_pct,
            "wext_sep_over_e0_pct": wext_sep_over_e0_pct,
            "3_sep_transit_err_pct": sep_transit_err_pct,
            "3_sep_transit_work_adj_err_pct": sep_transit_work_adj_err_pct,
            "4a_post_mean_err_pct": post_mean_err_pct,
            "4a_post_mean_signed_err_pct": post_mean_signed_err_pct,
            "4a_post_mean_work_adj_err_pct": post_mean_work_adj_err_pct,
            "4b_post_ripple_pct": post_ripple_pct,
            "4c_post_leak_slope_pct_per_ms": post_leak_slope_pct_per_ms,
            "4c_post_leak_slope_signed_pct_per_ms": float(slope_ols_signed),
            "5a_hg_max_over_e0_pct": hg_max_over_e0_pct,
            "5b_checkerboard_rms": checkerboard_rms,
            "5b_checkerboard_max": checkerboard_max,
            "5b_checkerboard_face_rms": ccb_face_rms,
            "5b_checkerboard_face_max": ccb_face_max,
            "5b_checkerboard_mid_rms": ccb_mid_rms,
            "5b_checkerboard_mid_max": ccb_mid_max,
            "6a_rebound": rebound,
            "6a_t_sep_ms": t_sep,
            "6a_cor": cor,
            "6a_ke_trans_over_e0_pct": ke_trans_over_e0_pct,
            "6b_ie_floor_post_pct": ie_floor_post_pct,
            "6b_post_momentum_osc_pct": post_momentum_osc_pct,
            "7a_reaction_signal_type": reaction_signal_type,
            "7a_j_wall_signed": j_wall_signed,
            "7a_delta_pz": delta_pz,
            "7a_impulse_err_pct": impulse_err_pct,
            "7b_post_sep_force_ratio_max": post_sep_force_ratio_max,
        },
        "contact_diagnostics": {
            "contact_energy_max_over_e0_pct": contact_energy_max_over_e0_pct,
            "contact_energy_end_over_e0_pct": contact_energy_end_over_e0_pct,
            "damping_contact_energy_max_over_e0_pct": damping_contact_energy_max_over_e0_pct,
            "z_face_min_mm": z_face_min,
            "max_penetration_mm": max_penetration_mm,
            "max_penetration_pct_elem": max_penetration_pct_elem,
        },
        "checks": checks,
        "failed_checks": failed_checks,
        "gate1_pass": gate1_pass,
    }

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Build Section 6.3 row dict
    angle = meta["angle_deg"]
    dim_form = f"3d_wedge_{int(round(angle))}deg"
    sector_conv = f"3d_wedge_{int(round(angle))}deg_chord"
    contact_str = "rwall_plane_kin_iform0" if meta["contact"] == "rwall" else "inter_type7_istf4_gap0p02"
    other_damp = "none" if meta["contact"] == "rwall" else f"type7_vis_s={starter['vis_s_echo']:.1e}"
    rel_artifact = f"scratch/solver-eval/opencourant/2026-12-22/{run_dir.name}"

    note_parts = [meta["notes"]]
    if meta["contact"] == "type7":
        note_parts.append(
            f"rod_mass={m_rod_printed:.7f}g (total_with_fixed_plate={m_total_printed:.6f}g); "
            f"max_pen={max_penetration_mm:.5f}mm ({max_penetration_pct_elem:.2f}% dz)"
        )
    if failed_checks:
        note_parts.append("failed=" + ",".join(failed_checks))

    row = {
        "run_id": meta["run_id"],
        "track": "B",
        "case_type": "elastic",
        "solver": "opencourant",
        "solver_version": f"opencourant-{starter['commit_id'][:12]}",
        "parity_class": meta["parity_class"],
        "artifact_path": rel_artifact,
        "logs_on_disk": "yes",
        "dim_formulation": dim_form,
        "mesh": f"{meta['nr']}x{meta['nz']}x1",
        "element_type": "PENTA6+BRICK8_Isolid24_HEPH",
        "integration_rule": "1pt_HEPH_phys_stab_Iframe2_Ismstr4",
        "contact_type": contact_str,
        "dt_scale": engine["dt_scale_echo"],
        "qa_effective": starter["qa_echo"],
        "qb_effective": starter["qb_echo"],
        "hg_coeff_effective": f"dn={starter['dn_echo']},h={starter['h_echo']}",
        "other_damping": other_damp,
        "t_end_ms": 0.80,
        "dt_his_ms": 0.0005,
        "sector_convention": sector_conv,
        "mass_analytic_g": round(m_analytic, 9),
        "mass_printed_g": round(m_rod_printed, 9),
        "added_mass_max_g": added_mass_max,
        "reaction_signal_type": reaction_signal_type,
        "solver_error_count": starter["error_count"],
        "solver_warning_count": starter["warning_count"],
        "kinematic_conflict_warnings": starter["incompatible_kinematic_conditions"],
        "e0_ff": round(e0, 8),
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
        "rebound": "yes" if rebound else "no",
        "t_sep_ms": round(t_sep, 6),
        "pz_ff": round(pz0, 8),
        "pz_post_mean": round(pz_post_mean, 8),
        "ff_momentum_drift_pct": round(ff_momentum_drift_pct, 6),
        "post_momentum_osc_pct": round(post_momentum_osc_pct, 6),
        "cor": round(cor, 6),
        "ke_trans_over_e0_pct": round(ke_trans_over_e0_pct, 6),
        "j_wall_signed": round(j_wall_signed, 8),
        "delta_pz": round(delta_pz, 8),
        "impulse_err_pct": round(impulse_err_pct, 6),
        "post_sep_force_ratio_max": post_sep_force_ratio_max,
        "checkerboard_rms": round(checkerboard_rms, 6),
        "checkerboard_max": round(checkerboard_max, 6),
        "terminated_normally": 1 if engine["terminated_normally"] else 0,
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
        "gate1_pass": gate1_pass,
        "gate2_pass": "na",
        "notes": "; ".join(note_parts),
    }

    # Verify exact column schema match
    assert list(row.keys()) == CSV_COLUMNS
    return summary, row


def main() -> None:
    preferred_order = [
        "B1-1_3d5deg_4x16x1_kin",
        "B1-2_3d5deg_8x32x1_kin",
        "B1-3_3d2deg_8x32x1_kin",
        "B1-4_3d5deg_16x64x1_kin",
        "B2-1_3d5deg_4x16x1_type7",
        "B2-2_3d5deg_8x32x1_type7",
        "B2-3_3d2deg_8x32x1_type7",
        "B2-4_3d5deg_16x64x1_type7",
        "B1-1d_3d5deg_4x16x1_kin_nobv",
        "B2-2d_3d5deg_8x32x1_type7_nobv",
    ]
    run_dirs = [BASE_DIR / rid for rid in preferred_order if (BASE_DIR / rid / "input" / "meta.json").exists()]
    # Include any extra B* directories not in preferred_order
    known = {p.name for p in run_dirs}
    for p in sorted(BASE_DIR.iterdir()):
        if p.is_dir() and p.name.startswith("B") and p.name not in known and (p / "input" / "meta.json").exists():
            run_dirs.append(p)

    rows = []
    summaries = []
    for rd in run_dirs:
        summ, row = score_run(rd)
        summaries.append(summ)
        rows.append(row)

    (BASE_DIR / "track_b_rows.json").write_text(json.dumps(rows, indent=2) + "\n")

    # Print concise verification table
    print(f"Scored {len(rows)} Track B runs -> {BASE_DIR / 'track_b_rows.json'}\n")
    hdr = (
        f"{'run_id':30s} | {'par':4s} | {'err/w/w312':10s} | {'m_rel':8s} | "
        f"{'1a%':6s} | {'2%':7s} | {'3%':6s} | {'4a%':6s} | {'4b%':6s} | {'4c%/ms':7s} | "
        f"{'5a%':5s} | {'5b_rms/max':11s} | {'COR':6s} | {'IEfl%':6s} | {'Pz_o%':6s} | "
        f"{'7a%':7s} | {'7b':8s} | {'G1':4s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for s, r in zip(summaries, rows):
        st = s["starter_audit"]
        ob = s["observables_table_4_3"]
        ma = s["mass_audit"]
        print(
            f"{r['run_id']:30s} | {r['parity_class'][:4]:4s} | "
            f"{st['error_count']}/{st['warning_count']}/{st['warning_312_count']:<6d} | "
            f"{ma['rod_mass_rel_err']:8.1e} | "
            f"{ob['1a_ff_energy_drift_pct']:6.4f} | "
            f"{ob['2_imp_step_work_disc_pct']:+7.4f} | "
            f"{ob['3_sep_transit_err_pct']:6.3f} | "
            f"{ob['4a_post_mean_err_pct']:6.3f} | "
            f"{ob['4b_post_ripple_pct']:6.4f} | "
            f"{ob['4c_post_leak_slope_pct_per_ms']:7.4f} | "
            f"{ob['5a_hg_max_over_e0_pct']:5.3f} | "
            f"{ob['5b_checkerboard_rms']:.3f}/{ob['5b_checkerboard_max']:.3f} | "
            f"{ob['6a_cor']:6.4f} | "
            f"{ob['6b_ie_floor_post_pct']:6.3f} | "
            f"{ob['6b_post_momentum_osc_pct']:6.4f} | "
            f"{ob['7a_impulse_err_pct']:7.5f} | "
            f"{ob['7b_post_sep_force_ratio_max']:8.1e} | "
            f"{r['gate1_pass']:4s}"
        )
        if s["failed_checks"]:
            print(f"   -> failed: {s['failed_checks']}  (Wext/E0={ob['wext_sep_over_e0_pct']:+.3f}%, work_adj_4a={ob['4a_post_mean_work_adj_err_pct']:.4f}%, t_sep={ob['6a_t_sep_ms']:.5f}ms)")
        else:
            print(f"   -> ALL CHECKS PASS! (Wext/E0={ob['wext_sep_over_e0_pct']:+.3f}%, t_sep={ob['6a_t_sep_ms']:.5f}ms, KE_trans={ob['6a_ke_trans_over_e0_pct']:.2f}%)")


if __name__ == "__main__":
    main()
