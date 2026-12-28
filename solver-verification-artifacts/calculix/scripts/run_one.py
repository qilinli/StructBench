#!/usr/bin/env python3
"""Launch one CalculiX verification run and score it. Artifacts stay in this tree."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import ccx_suite as s

ROOT = s.ROOT
C3_2_DT_PRINTED = 9.293196e-07  # _cflprobe_c3_24x192x1 automatic SELECTED dt


def dt_raw(dt_printed: float) -> float:
    return dt_printed / s.SAFEFAC


def dt_scale_of(dt_printed: float, scale: float) -> float:
    """Abaqus-like dt_scale times unscaled volumetric CFL."""
    return scale * dt_raw(dt_printed)


def launch_elastic(run_id: str, meta_run: dict, deck_meta: dict, timeout_s: int = 28800) -> None:
    out = s.execute_elastic(run_id, meta_run, deck_meta, timeout_s=timeout_s)
    print(json.dumps({
        "run_id": run_id,
        "returncode": out["info"].get("returncode"),
        "elapsed_s": out["info"].get("elapsed_s"),
        "gate1": out["summary"].get("gate1_pass"),
        "failed": out["summary"].get("failed_checks"),
        "metrics": out["summary"].get("metrics_table_4_3"),
        "error": out["summary"].get("error"),
    }, indent=2, default=str))


def launch_plastic(run_id: str, meta_run: dict, deck_meta: dict, timeout_s: int = 21600) -> None:
    out = s.execute_plastic(run_id, meta_run, deck_meta, timeout_s=timeout_s)
    print(json.dumps({
        "run_id": run_id,
        "returncode": out["info"].get("returncode"),
        "elapsed_s": out["info"].get("elapsed_s"),
        "gate2": out["summary"].get("gate2_pass"),
        "summary": {k: out["summary"].get(k) for k in (
            "n_frames", "t_last", "clock_aligned_frames_missing",
            "hoop_stress_present", "final_length_mm", "face_radius_mm", "max_peeq",
            "error",
        )},
    }, indent=2, default=str))


def cmd_cax_elastic(run_id: str, nr: int, nz: int, *, elem: str = "CAX4",
                    contact: str = "s2s_linear", dt_printed: float,
                    direct_scale: float | None = None, track: str = "A1",
                    parity: str = "production", notes: str = "") -> None:
    d = s.prepare_run_dir(run_id)
    direct = None if direct_scale is None else dt_scale_of(dt_printed, direct_scale)
    dt_inc = dt_printed if direct is None else direct
    freq = s.freq_for(dt_inc, s.DT_HIS_G1)
    meta = s.generate_cax_elastic(
        d / "input" / "job.inp", nr, nz, elem=elem, contact=contact,
        direct_dt=direct, freq=freq,
    )
    integ = "2x2x2_full" if elem == "CAX4" else "reduced_hourglass"
    meta_run = {
        "run_id": run_id, "track": track, "parity_class": parity,
        "dim_formulation": "2d_axi", "mesh": f"{nr}x{nz}",
        "element_type": f"{elem}->C3D8A" if elem == "CAX4" else f"{elem}->C3D8RA",
        "integration_rule": integ,
        "contact_type": "penalty_s2s_fixed_wall" if contact == "s2s_linear" else "n2s_hard_reduced_linear",
        "dt_scale": s.SAFEFAC if direct_scale is None else direct_scale,
        "sector_convention": "cax_forced_2deg_chord",
        "mass_analytic": meta["mass_analytic"], "t_end_req": s.T_END_G1,
        "hg_coeff_effective": "" if elem == "CAX4" else "internal_E_scaled",
        "notes": notes or f"{run_id} CAX elastic; freq={freq}; dt_inc={dt_inc:.6e}",
    }
    launch_elastic(run_id, meta_run, meta)


def cmd_wedge_elastic(run_id: str, nr: int, nz: int, deg: float, *,
                      contact: str, dt_printed: float, track: str,
                      notes: str = "") -> None:
    d = s.prepare_run_dir(run_id)
    freq = s.freq_for(dt_printed, s.DT_HIS_G1)
    meta = s.generate_wedge(
        d / "input" / "job.inp", nr, nz, deg, elastic=True,
        contact=contact, freq=freq,
    )
    dim = "3d_wedge_5deg" if abs(deg - 5.0) < 1e-9 else "3d_wedge_2deg"
    meta_run = {
        "run_id": run_id, "track": track, "parity_class": "production",
        "dim_formulation": dim, "mesh": f"{nr}x{nz}x1",
        "element_type": "C3D6+C3D8", "integration_rule": "full",
        "contact_type": (
            "penalty_s2s_fixed_wall" if contact == "s2s_linear"
            else "n2s_hard_reduced_linear_kinematic_unavailable"
        ),
        "dt_scale": s.SAFEFAC, "sector_convention": f"3d_wedge_{deg:g}deg_chord",
        "mass_analytic": meta["mass_analytic"], "t_end_req": s.T_END_G1,
        "notes": notes or (
            f"{run_id} 3D wedge {deg:g}deg; freq={freq}; dt_inc={dt_printed:.6e}; "
            "kinematic wall unavailable"
        ),
    }
    launch_elastic(run_id, meta_run, meta)


def cmd_cax_copper(run_id: str, nr: int, nz: int, v0: float, *,
                   dt_printed: float, dt_scale: float, track: str,
                   notes: str = "") -> None:
    d = s.prepare_run_dir(run_id)
    direct = dt_scale_of(dt_printed, dt_scale)
    freq = s.freq_for(direct, s.DT_OUT_G2)
    meta = s.generate_cax_copper(
        d / "input" / "job.inp", nr, nz, v0, direct_dt=direct, freq=freq,
    )
    meta_run = {
        "run_id": run_id, "track": track, "parity_class": "production",
        "dim_formulation": "2d_axi", "mesh": f"{nr}x{nz}",
        "element_type": "CAX4->C3D8A", "integration_rule": "2x2x2_full",
        "contact_type": "penalty_s2s_fixed_wall",
        "dt_scale": dt_scale, "sector_convention": "cax_forced_2deg_chord",
        "mass_analytic": meta["mass_analytic"], "t_end_req": s.T_END_G2,
        "notes": notes or (
            f"{run_id} copper CAX; v0={v0}; DIRECT dt={direct:.6e} "
            f"(dt_scale={dt_scale} x unscaled CFL); freq={freq}"
        ),
    }
    launch_plastic(run_id, meta_run, meta, timeout_s=57600)


def cmd_wedge_copper(run_id: str, nr: int, nz: int, deg: float, v0: float, *,
                     dt_printed: float, dt_scale: float, track: str,
                     notes: str = "") -> None:
    d = s.prepare_run_dir(run_id)
    direct = dt_scale_of(dt_printed, dt_scale)
    freq = s.freq_for(direct, s.DT_OUT_G2)
    meta = s.generate_wedge(
        d / "input" / "job.inp", nr, nz, deg, elastic=False, plastic=True,
        v0=v0, t_end=s.T_END_G2, dt_his=s.DT_OUT_G2, direct_dt=direct,
        gap=0.0, freq=freq,
    )
    dim = "3d_wedge_5deg" if abs(deg - 5.0) < 1e-9 else "3d_wedge_2deg"
    meta_run = {
        "run_id": run_id, "track": track, "parity_class": "production",
        "dim_formulation": dim, "mesh": f"{nr}x{nz}x1",
        "element_type": "C3D6+C3D8", "integration_rule": "full",
        "contact_type": "penalty_s2s_fixed_wall",
        "dt_scale": dt_scale, "sector_convention": f"3d_wedge_{deg:g}deg_chord",
        "mass_analytic": meta["mass_analytic"], "t_end_req": s.T_END_G2,
        "notes": notes or (
            f"{run_id} copper 3D wedge; v0={v0}; DIRECT dt={direct:.6e}; freq={freq}"
        ),
    }
    launch_plastic(run_id, meta_run, meta, timeout_s=57600)


def cmd_smoke_b1() -> None:
    tag = "smoke_b1_n2s"
    d = ROOT / tag
    if d.exists():
        import shutil
        shutil.rmtree(d)
    (d / "input").mkdir(parents=True)
    s.generate_wedge(
        d / "input" / "job.inp", 4, 16, 5.0, elastic=True,
        t_end=0.12, contact="n2s_hard", freq=1,
    )
    info = s.run_ccx(d, "job", timeout_s=300)
    stdout = (d / "logs" / "job.stdout").read_text(errors="replace")
    print(json.dumps({
        "info": info,
        "finished": "Job finished" in stdout,
        "error": "*ERROR" in stdout,
        "tail": stdout[-1500:],
    }, indent=2))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_one.py <spec>")
    spec = sys.argv[1]
    if spec == "smoke-b1":
        cmd_smoke_b1()
        return
    if spec == "rescore-elastic":
        run_id = sys.argv[2]
        run_dir = ROOT / run_id
        deck_meta = json.loads((run_dir / "input" / "meta.json").read_text())
        meta_run = json.loads((run_dir / "input" / "meta_run.json").read_text())
        dim = "2d" if meta_run["dim_formulation"] == "2d_axi" else "3d"
        s.build_history_csv(run_dir, deck_meta, dim)
        summary, row = s.score_gate1(run_dir, meta_run)
        print(json.dumps({
            "gate1": summary.get("gate1_pass"),
            "failed": summary.get("failed_checks"),
            "metrics": summary.get("metrics_table_4_3"),
        }, indent=2, default=str))
        return
    if spec == "rescore-plastic":
        run_id = sys.argv[2]
        run_dir = ROOT / run_id
        deck_meta = json.loads((run_dir / "input" / "meta.json").read_text())
        meta_run = json.loads((run_dir / "input" / "meta_run.json").read_text())
        summary, row = s.score_gate2(run_dir, meta_run, deck_meta)
        print(json.dumps({
            "gate2": summary.get("gate2_pass"),
            "items": summary.get("gate2_items"),
            "n_frames": summary.get("n_frames"),
            "clock_missing": summary.get("clock_aligned_frames_missing"),
            "hoop": summary.get("hoop_stress_present"),
            "oop": summary.get("out_of_plane_shear_max"),
            "L": summary.get("final_length_mm"),
            "R": summary.get("face_radius_mm"),
            "peeq": summary.get("max_peeq"),
            "error": summary.get("error"),
        }, indent=2, default=str))
        return

    # Track B production matrix
    jobs = {
        "B1-1": lambda: cmd_wedge_elastic(
            "B1-1_3d5deg_4x16x1_n2s", 4, 16, 5.0, contact="n2s_hard",
            dt_printed=5.539203e-05, track="B1",
            notes="B1-1 kinematic wall unavailable; NODE TO SURFACE + HARD (reduced to LINEAR) stand-in",
        ),
        "B1-2": lambda: cmd_wedge_elastic(
            "B1-2_3d5deg_8x32x1_n2s", 8, 32, 5.0, contact="n2s_hard",
            dt_printed=2.769601e-05, track="B1",
            notes="B1-2 kinematic wall unavailable; NODE TO SURFACE + HARD stand-in",
        ),
        "B1-3": lambda: cmd_wedge_elastic(
            "B1-3_3d2deg_8x32x1_n2s", 8, 32, 2.0, contact="n2s_hard",
            dt_printed=1.109023e-05, track="B1",
            notes="B1-3 2deg confirmation; kinematic wall unavailable; N2S HARD stand-in",
        ),
        "B2-2": lambda: cmd_wedge_elastic(
            "B2-2_3d5deg_8x32x1_pen", 8, 32, 5.0, contact="s2s_linear",
            dt_printed=2.769601e-05, track="B2",
        ),
        "B2-3": lambda: cmd_wedge_elastic(
            "B2-3_3d2deg_8x32x1_pen", 8, 32, 2.0, contact="s2s_linear",
            dt_printed=1.109023e-05, track="B2",
        ),
        "B2-4": lambda: cmd_wedge_elastic(
            "B2-4_3d2deg_4x16x1_pen", 4, 16, 2.0, contact="s2s_linear",
            dt_printed=2.218045e-05, track="B2",
            notes="B2 extra 2deg 4x16x1 penalty; previous CalculiX screening used 2deg wedge",
        ),
        "A1-2": lambda: cmd_cax_elastic(
            "A1-2_2d_8x32_pen", 8, 32, dt_printed=4.990602e-06, track="A1",
            notes="A1-2 mesh ladder 8x32 production CAX4 penalty",
        ),
        "A1-3": lambda: cmd_cax_elastic(
            "A1-3_2d_16x64_pen", 16, 64, dt_printed=2.495301e-06, track="A1",
        ),
        "A1-4": lambda: cmd_cax_elastic(
            "A1-4_2d_32x128_pen", 32, 128, dt_printed=1.247651e-06, track="A1",
            notes="A1-4 mesh ladder 32x128; A1-1..A1-3 post-mean energy error shrank",
        ),
        "B2-5": lambda: cmd_wedge_elastic(
            "B2-5_3d2deg_16x64x1_pen", 16, 64, 2.0, contact="s2s_linear",
            dt_printed=5.545113e-06, track="B2",
            notes="B2 escalate 2deg 16x64x1 because 8x32x1 still missed Table 4.3 COR/IE/checkerboard",
        ),
        "C1": lambda: cmd_cax_copper(
            "C1_copper_12x96", 12, 96, 150.0, dt_printed=8.363876e-07,
            dt_scale=0.5, track="C1",
        ),
        "C2-1": lambda: cmd_cax_copper(
            "C2-1_copper_12x96_dt_half", 12, 96, 150.0, dt_printed=8.363876e-07,
            dt_scale=0.25, track="C2",
            notes="C2-1 time-increment halving from C1 dt_scale 0.5 to 0.25",
        ),
        "C2-2": lambda: cmd_cax_copper(
            "C2-2_copper_24x192", 24, 192, 150.0, dt_printed=4.181938e-07,
            dt_scale=0.5, track="C2",
        ),
        "C1-100": lambda: cmd_cax_copper(
            "C1_copper_12x96_v100", 12, 96, 100.0, dt_printed=8.363876e-07,
            dt_scale=0.5, track="C1",
        ),
        "C1-200": lambda: cmd_cax_copper(
            "C1_copper_12x96_v200", 12, 96, 200.0, dt_printed=8.363876e-07,
            dt_scale=0.5, track="C1",
        ),
        "C3": lambda: cmd_wedge_copper(
            "C3_copper_3d2deg_12x96x1", 12, 96, 2.0, 150.0,
            dt_printed=1.858639e-06, dt_scale=0.5, track="C3",
            notes=(
                "C3 2deg 12x96x1 copper; required because Track A 2D Gate 1 failed "
                "and 2D CAX export has OOP-shear / acceleration / clock gaps"
            ),
        ),
        "C3-2": lambda: cmd_wedge_copper(
            "C3-2_copper_3d2deg_24x192x1", 24, 192, 2.0, 150.0,
            dt_printed=C3_2_DT_PRINTED, dt_scale=0.5, track="C3",
            notes="C3 Level-2 2deg 24x192x1 copper spatial refinement",
        ),
    }
    if spec not in jobs:
        raise SystemExit(f"unknown spec {spec}; known: smoke-b1, rescore-elastic, {sorted(jobs)}")
    jobs[spec]()


if __name__ == "__main__":
    main()
