#!/usr/bin/env python3
"""Score the 2026-12-28 OpenCourant runs. Works for any nr x nz and any impact speed.

Copper uses the 2026-12-22 parsers and formulas with node ids computed from the mesh.
Elastic calls the 2026-12-22 `score_run` unchanged. The stored C3 run is measured again from its
own frames, converted into `remeasure/`.

Writes summary.json and row.json in each run folder, and results_2026-12-28.csv in SOLVER_RUNS_DIR.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import csv
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
PRIOR = HERE  # the stored C3 run is read from the same folder

import score_track_b as sb  # noqa: E402
import score_track_c as sc  # noqa: E402

STORED = "C3_copper_3d2deg_12x96x1_dt05"
RHO, R0, L0 = 0.00896, 5.0, 40.0
# domain-expert-public-rod.md section 3.1: length, face radius
REFERENCE = {100.0: (34.625, 6.46), 150.0: (30.42, 7.50), 200.0: (26.33, 8.68)}

COPPER_KEYS = (
    "final_length_axis", "final_length_all_nodes", "face_radius", "peak_plastic_strain",
    "peak_plastic_strain_on_12x96", "energy_drift_pct", "energy_drift_work_adj_pct", "first_cycle_wall_loss_pct",
    "ledger_drift_after_first_cycle_pct", "hourglass_energy_pct", "ie_minus_plastic_work_end_pct",
    "wall_penetration_mm", "impulse_err_pct", "t_sep_ms", "wall_time_s", "nthread", "cycles",
    "length_all_vs_ref_pct", "radius_vs_ref_pct", "length_all_vs_12x96_pct", "radius_vs_12x96_pct",
    "peeq_vs_12x96_pct",
)
ELASTIC_KEYS = (
    "rebound", "cor", "t_sep_ms", "leftover_ie_pct", "checkerboard_rms", "checkerboard_max", "impulse_err_pct",
    "energy_drift_pct", "energy_drift_work_adj_pct", "wall_penetration_mm", "wall_time_s", "nthread", "cycles",
    "gate1_pass", "failed_checks",
)


def pct(a: float, b: float) -> float:
    return (a - b) / b * 100.0


def convert_stored_frames() -> Path:
    out = HERE / "remeasure" / STORED
    if len(list(out.glob("*.vtk"))) == 41:
        return out
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["docker", "run", "--rm", "-v", f"{PRIOR / STORED / 'fields'}:/in:ro", "-v", f"{out}:/out",
         "ghcr.io/opencourant/opencourant:latest", "bash", "-c",
         'cd /in; for f in RODA0??; do /opt/OpenCourant/exec/anim_to_vtk_linuxa64 "$f" > "/out/$f.vtk"; done'],
        check=True,
    )
    return out


def coarsen(field: np.ndarray, nr: int = 12, nz: int = 96) -> np.ndarray:
    """Average an (nz, nr) element field onto the 12x96 grid, weighted by initial volume."""
    fz, fr = field.shape[0] // nz, field.shape[1] // nr
    i = np.arange(field.shape[1])
    w = np.broadcast_to((i + 1) ** 2 - i**2, field.shape).astype(float)

    def total(a: np.ndarray) -> np.ndarray:
        return a.reshape(nz, fz, nr, fr).sum(axis=(1, 3))

    return total(field * w) / total(w)


def score_copper(run_dir: Path, vtk_dir: Path, meta: dict) -> tuple[dict, dict]:
    nr, nz, v0 = meta["nr"], meta["nz"], meta["v0"]
    per_level = 1 + 2 * nr
    logs = sc.parse_logs(run_dir / "logs")
    d = sc.parse_t01_csv(run_dir / "history" / "RODT01.csv")["data"]
    t = d[:, 0]
    ie, ke, pz, mass, rot, wext = (d[:, k] for k in (1, 2, 5, 6, 8, 9))
    contact, hg, wplast, added, total = (d[:, k] for k in (11, 12, 16, 17, 23))
    fnz = d[:, 29]
    # T01 stores DX DZ VZ X Y Z per monitor node, whatever order /TH/NODE asks for
    z_hist = {name: d[:, 31 + 6 * k + 5] for k, name in enumerate(("face_axis", "face_rim", "rear_axis", "rear_rim"))}
    if not math.isclose(z_hist["rear_axis"][0], L0, abs_tol=1e-6):
        raise ValueError(f"{run_dir.name}: rear axis z starts at {z_hist['rear_axis'][0]}, expected {L0}")

    t_anim, zmin, length_all = [], [], []
    for p in sorted(vtk_dir.glob("RODA0??.vtk")):
        frame = sc.parse_vtk(p)
        keep = frame["point_data"]["NODE_ID"] > 0
        z = frame["points"][keep, 2]
        zmin.append(z.min())
        length_all.append(z.max() - z.min())
        t_anim.append(sc.parse_anim_time_only(run_dir / "fields" / p.stem))
    t_anim = np.array(t_anim)

    ids = frame["point_data"]["NODE_ID"][keep]
    xyz = np.empty((ids.size, 3))
    xyz[ids - 1] = frame["points"][keep]
    if ids.size != per_level * (nz + 1):
        raise ValueError(f"{run_dir.name}: {ids.size} rod nodes, expected {per_level * (nz + 1)}")
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    cells = frame["cell_data"]
    ek = cells["ELEMENT_ID"] > 0
    peeq = np.empty(nr * nz)
    peeq[cells["ELEMENT_ID"][ek] - 1] = cells["3DELEM_Plastic_Strain"][ek]
    # elements 1..nz are the axis prisms, then nr-1 bricks per level
    grid = np.column_stack([peeq[:nz], peeq[nz:].reshape(nz, nr - 1)])
    peak_j, peak_i = np.unravel_index(int(grid.argmax()), grid.shape)

    ang = math.radians(meta["angle_deg"])
    m_chord = 0.5 * RHO * R0**2 * L0 * math.sin(ang)
    e0 = 0.5 * float(mass[0]) * v0**2
    booked = ie + ke + rot + contact + hg
    dpz = float(pz[-1] + mass[0] * v0)
    force = np.gradient(fnz, t)
    active = np.flatnonzero(np.abs(force) > 1e-3 * np.abs(force).max())
    settled = length_all[int(0.75 * (len(length_all) - 1)):]

    stress = cells["3DELEM_Stress"][ek]
    c, s = math.cos(ang / 2), math.sin(ang / 2)
    q = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    cyl = np.einsum("ij,njk,lk->nil", q, stress, q)
    shared, _, _ = sc.shared_samples(t_anim, t)
    n_valid = sc.n_valid_frames(t_anim)

    ref_l, ref_r = REFERENCE[v0]
    out = {
        "run_id": meta["run_id"], "case": "copper", "mesh": f"{nr}x{nz}x1", "v0_m_s": v0, "icpre": meta["icpre"],
        "final_time_ms": float(t_anim[-1]),
        "final_length_axis": float(xyz[nz * per_level, 2] - xyz[0, 2]),
        "final_length_all_nodes": float(np.ptp(xyz[:, 2])),
        "length_all_nodes_band_last_quarter": float((max(settled) - min(settled)) / 2),
        "face_radius": float(r[:per_level].max()),
        "largest_radius_any_node": float(r.max()),
        "peak_plastic_strain": float(grid.max()),
        "peak_plastic_strain_element_ring_level": [int(peak_i), int(peak_j)],
        "peak_plastic_strain_on_12x96": float(coarsen(grid).max()),
        "face_level_plastic_strain_on_12x96": [round(float(x), 4) for x in coarsen(grid)[0]],
        "energy_drift_pct": pct(float(booked[-1]), e0),
        "energy_drift_work_adj_pct": pct(float(booked[-1] - wext[-1]), e0),
        # the wall stops the face nodes in the first cycle; that kinetic energy leaves the ledger there
        "first_cycle_wall_loss_pct": pct(float(total[0]), e0),
        "ledger_drift_after_first_cycle_pct": float(np.abs(total - total[0]).max() / e0 * 100),
        "energy_gain_max_pct": float((booked.max() - e0) / e0 * 100),
        "ledger_vs_total_column_max_pct": float(np.abs(booked - wext - total).max() / e0 * 100),
        "hourglass_energy_pct": float(hg.max() / e0 * 100),
        "ie_minus_plastic_work_end_pct": float((ie[-1] - wplast[-1]) / e0 * 100),
        "wall_penetration_mm": max(0.0, -float(min(zmin)), -float(min(z_hist["face_axis"].min(), z_hist["face_rim"].min()))),
        "zmin_all_nodes_all_frames": float(min(zmin)),
        "zmin_face_axis_rim_1us": float(min(z_hist["face_axis"].min(), z_hist["face_rim"].min())),
        "impulse_err_pct": abs(float(fnz[-1]) + dpz) / abs(dpz) * 100,
        "j_wall": float(fnz[-1]), "delta_pz": dpz,
        "t_sep_ms": float(t[active[-1]]),
        "added_mass_max_g": float(np.abs(added).max()),
        "mass_printed_g": logs["mass_printed_g"], "mass_analytic_g": m_chord,
        "terminated_normally": logs["terminated_normally"],
        "errors": logs["solver_error_count"], "warnings": logs["solver_warning_count"],
        "warning_ids": logs["warning_ids"], "kinematic_conflicts": logs["kinematic_conflict_warnings"],
        "wall_time_s": logs["engine_runtime_s"], "nthread": meta["nthread"], "cycles": logs["total_cycles"],
        "length_all_vs_ref_pct": pct(float(np.ptp(xyz[:, 2])), ref_l),
        "radius_vs_ref_pct": pct(float(r[:per_level].max()), ref_r),
    }
    row = {k: "" for k in sc.RUNS_CSV_COLUMNS}
    row.update({
        "run_id": meta["run_id"], "track": "C", "case_type": "plastic", "solver": "opencourant",
        "solver_version": f"commit:{logs['commit_id'][:12]}",
        "parity_class": "production" if meta["icpre"] == 0 else "diagnostic",
        "artifact_path": f"scratch/solver-eval/opencourant/2026-12-28/{run_dir.name}", "logs_on_disk": "yes",
        "dim_formulation": "3d_wedge_2deg", "mesh": out["mesh"], "element_type": "PENTA6+BRICK_Isolid24",
        "integration_rule": "1pt_HEPH", "contact_type": "rwall_plane_kinematic", "dt_scale": meta["dt_scale"],
        "qa_effective": logs["qa_effective"], "qb_effective": logs["qb_effective"],
        "hg_coeff_effective": logs["hg_coeff_effective"], "other_damping": "none",
        "t_end_ms": meta["t_end"], "dt_his_ms": 0.001, "sector_convention": "2deg_chord",
        "mass_analytic_g": round(m_chord, 8), "mass_printed_g": logs["mass_printed_g"],
        "added_mass_max_g": out["added_mass_max_g"], "reaction_signal_type": "cum_impulse",
        "solver_error_count": out["errors"], "solver_warning_count": out["warnings"],
        "kinematic_conflict_warnings": out["kinematic_conflicts"],
        "hg_max_over_e0_pct": round(out["hourglass_energy_pct"], 6),
        "rebound": "yes" if pz[-1] > 0 else "no", "t_sep_ms": round(out["t_sep_ms"], 6),
        "j_wall_signed": round(out["j_wall"], 6), "delta_pz": round(dpz, 6),
        "impulse_err_pct": round(out["impulse_err_pct"], 6),
        "terminated_normally": int(out["terminated_normally"]),
        "clock_aligned_frames_missing": n_valid - int((shared < n_valid).sum()), "fields_match_decl_diff": 3,
        "hoop_stress_present": "yes",
        "out_of_plane_shear_max": round(float(max(np.abs(cyl[:, 0, 1]).max(), np.abs(cyl[:, 1, 2]).max())), 6),
        "final_length_mm": round(out["final_length_axis"], 6), "face_radius_mm": round(out["face_radius"], 6),
        "max_peeq": round(out["peak_plastic_strain"], 6), "gate1_pass": "na", "gate2_pass": "fail",
        "notes": f"v0={v0:g} m/s; final_length_mm is axis nodes, all-node extent={out['final_length_all_nodes']:.5f} mm; "
        "gate2 fails on the same missing globals and T01 end sample as C3",
    })
    return out, row


def score_elastic(run_dir: Path) -> tuple[dict, dict]:
    summary, row = sb.score_run(run_dir)
    row["artifact_path"] = f"scratch/solver-eval/opencourant/2026-12-28/{run_dir.name}"
    ob = summary["observables_table_4_3"]
    log = (run_dir / "logs" / "ROD_0001.out").read_text()
    nthread = int(log.split("NUMBER OF THREADS PER DOMAIN")[1].split()[0])
    out = {
        "run_id": row["run_id"], "case": "elastic", "mesh": row["mesh"], "v0_m_s": 10.0,
        "contact": row["contact_type"], "rebound": row["rebound"], "cor": ob["6a_cor"], "t_sep_ms": ob["6a_t_sep_ms"],
        "leftover_ie_pct": ob["6b_ie_floor_post_pct"], "checkerboard_rms": ob["5b_checkerboard_rms"],
        "checkerboard_max": ob["5b_checkerboard_max"], "impulse_err_pct": ob["7a_impulse_err_pct"],
        "energy_drift_pct": ob["4a_post_mean_signed_err_pct"],
        "energy_drift_work_adj_pct": ob["4a_post_mean_work_adj_err_pct"],
        "wall_penetration_mm": summary["contact_diagnostics"]["max_penetration_mm"],
        "wall_time_s": summary["engine_audit"]["engine_elapsed_s"], "nthread": nthread,
        "cycles": summary["engine_audit"]["total_cycles"],
        "gate1_pass": row["gate1_pass"], "failed_checks": ";".join(summary["failed_checks"]),
    }
    return out, row


def main() -> None:
    results: list[dict] = []
    stored_meta = {"run_id": STORED, "nr": 12, "nz": 96, "v0": 150.0, "icpre": 0, "angle_deg": 2.0,
                   "dt_scale": 0.5, "t_end": 0.4, "nthread": 2}
    out, _ = score_copper(PRIOR / STORED, convert_stored_frames(), stored_meta)
    (HERE / "remeasure" / STORED / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    results.append(out)

    for run_dir in sorted(p for p in HERE.iterdir() if (p / "input" / "meta.json").exists()):
        log = run_dir / "logs" / "ROD_0001.out"
        if not log.exists() or "NORMAL TERMINATION" not in log.read_text():
            print(f"skip {run_dir.name}: not finished")
            continue
        meta = json.loads((run_dir / "input" / "meta.json").read_text())
        if "v0" in meta:
            out, row = score_copper(run_dir, run_dir / "fields", meta)
            (run_dir / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
        else:
            out, row = score_elastic(run_dir)  # score_run writes summary.json
        (run_dir / "row.json").write_text(json.dumps(row, indent=2) + "\n")
        results.append(out)

    base = {(r["v0_m_s"], r["icpre"]): r for r in results if r["case"] == "copper" and r["mesh"] == "12x96x1"
            and "repeat" not in r["run_id"]}
    for r in results:
        ref = base.get((r["v0_m_s"], 0)) if r["case"] == "copper" else None
        if ref is not None and ref is not r:
            r["length_all_vs_12x96_pct"] = pct(r["final_length_all_nodes"], ref["final_length_all_nodes"])
            r["radius_vs_12x96_pct"] = pct(r["face_radius"], ref["face_radius"])
            r["peeq_vs_12x96_pct"] = pct(r["peak_plastic_strain"], ref["peak_plastic_strain"])

    columns = ["run_id", "case", "mesh", "v0_m_s", "icpre", "contact", *dict.fromkeys(COPPER_KEYS + ELASTIC_KEYS)]
    with (HERE / "results_2026-12-28.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(results)

    for case, keys in (("copper", COPPER_KEYS), ("elastic", ELASTIC_KEYS)):
        for r in (r for r in results if r["case"] == case):
            print(f"\n{r['run_id']}")
            for k in keys:
                v = r.get(k, "")
                print(f"   {k:32s} {v:.6g}" if isinstance(v, float) else f"   {k:32s} {v}")


if __name__ == "__main__":
    main()
