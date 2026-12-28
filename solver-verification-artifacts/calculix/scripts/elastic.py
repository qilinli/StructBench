#!/usr/bin/env python3
"""Elastic reruns for PR 6 review, on native CalculiX 2.24.

  elastic.py wall  <PR6 run_id>            same deck, wall force printed every increment
  elastic.py tied  <PR6 run_id> <new_id>   C3D8 -> C3D8I, wedge faces tied (suite output + every-increment force)
  elastic.py tied  <PR6 run_id> <new_id> suite   the same without the every-increment run
  elastic.py score <dir>                   redo the analysis of a finished `wall` or `tied` run

CalculiX shortens the increment during contact, so the force is integrated on
the printed times and PR 6 output number m is matched to increment m * FREQUENCY.
The PR 6 momentum change is valid for a `wall` run only when the two force
histories agree at every shared increment.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
CCX = os.environ.get("CCX", "ccx")
import ccx_suite as s  # noqa: E402

ROOT = s.ROOT  # SOLVER_RUNS_DIR
BASE = ROOT  # the PR 6 runs are read from the same folder


def run_native(run_dir: Path, threads: int = 1) -> dict:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), CCX_NPROC_RESULTS=str(threads))
    t0 = time.time()
    with (run_dir / "job.stdout").open("w") as so, (run_dir / "job.stderr").open("w") as se:
        rc = subprocess.run([CCX, "-i", "job"], cwd=run_dir, env=env, stdout=so, stderr=se).returncode
    info = {"returncode": rc, "elapsed_s": time.time() - t0, "threads": threads, "binary": CCX}
    (run_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def wall_only(deck: str) -> str:
    return deck[: deck.index("*EL PRINT")] + (
        "*NODE PRINT, NSET=WALL_NODES, TOTALS=ONLY, FREQUENCY=1\nRF\n*END STEP\n")


def read_wall(dat: Path, axial: int) -> tuple[np.ndarray, np.ndarray]:
    t, f, want = [], [], False
    with dat.open() as fh:
        for line in fh:
            if "total force" in line and "WALL_NODES" in line:
                t.append(float(line.rsplit(None, 1)[1]))
                want = True
            elif want and line.strip():
                f.append(float(line.split()[axial]))
                want = False
    return np.array(t), np.array(f)


def impulse(t: np.ndarray, f: np.ndarray) -> float:
    """The integral of ccx_suite.score_gate1: trapezoid over the contact window."""
    first = np.flatnonzero(np.abs(f) > 0)[0]
    last = np.flatnonzero(np.abs(f) > 1e-3 * np.abs(f).max())[-1]
    w = slice(max(0, first - 1), last + 1)
    return abs(float(np.trapezoid(f[w], t[w])))


def force_study(t: np.ndarray, f: np.ndarray, dt: float, freq: int, dpz: float) -> dict:
    n = len(t)
    inc = np.arange(1, n + 1)
    err = lambda j: 100.0 * abs(j - abs(dpz)) / abs(dpz)
    every = impulse(t, f)
    thin = []
    for off in range(freq):
        k = inc % freq == off
        thin.append(err(impulse(t[k], f[k])))
    thin = np.array(thin)
    active = np.flatnonzero(f != 0)
    win = f[active[0]: active[-1] + 1]
    return {
        "n_increments": n, "dt_selected_ms": dt,
        "dt_mean_in_contact_ms": float((t[active[-1]] - t[active[0]]) / (win.size - 1)), "max_print_gap_over_dt": float(np.diff(t).max() / dt),
        "min_print_gap_over_dt": float(np.diff(t).min() / dt),
        "contact_start_ms": float(t[active[0]]), "contact_end_ms": float(t[active[-1]]),
        "contact_increments": int(win.size), "zero_force_fraction_in_contact": float((win == 0).mean()),
        "force_peak": float(np.abs(f).max()), "force_mean_in_contact": float(np.abs(win).mean()),
        "delta_pz": dpz, "j_every": every, "impulse_err_every_pct": err(every),
        "pr6_interval_increments": freq, "impulse_err_pr6_phase_pct": float(thin[0]),
        "thinned_pct": {"min": float(thin.min()), "median": float(np.median(thin)),
                        "p95": float(np.percentile(thin, 95)), "max": float(thin.max()),
                        "fraction_over_1pct": float((thin > 1).mean())},
    }


def selected_dt(stdout: Path) -> float:
    with stdout.open() as fh:
        for line in fh:
            m = re.search(r"SELECTED time increment \(not considering penalty contact\):([0-9.eE+-]+)", line)
            if m:
                return float(m.group(1))
    raise RuntimeError(f"no selected dt in {stdout}")


def load_base(run_id: str):
    b = BASE / run_id
    deck = (b / "input" / "job.inp").read_text()
    freq = int(re.search(r"FREQUENCY=(\d+)", deck).group(1))
    return b, deck, freq, json.loads((b / "input" / "meta.json").read_text()), json.loads((b / "row.json").read_text())


def cmd_wall(run_id: str) -> None:
    b, deck, freq, meta, row = load_base(run_id)
    d = ROOT / f"{run_id}_every"
    d.mkdir(exist_ok=True)
    (d / "job.inp").write_text(wall_only(deck))
    run_native(d)
    score_wall(d)


def shared(freq: int, n: int, tb: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices (every-increment run, thinned run) of the increments both runs printed."""
    m = np.arange(len(tb))
    k = freq * (m + 1) - 1
    ok = k < n
    return k[ok], m[ok]


def score_wall(d: Path) -> None:
    run_id = d.name.removesuffix("_every")
    b, _, freq, meta, row = load_base(run_id)
    info = json.loads((d / "run_info.json").read_text())
    ax = meta["axial_dof"] - 1
    t, f = read_wall(d / "job.dat", ax)
    dt = selected_dt(d / "job.stdout")
    np.savez_compressed(d / "wall_force.npz", t=t, f=f)
    # trajectory identity: PR 6 printed force against the same increments here
    tb, fb = read_wall(b / "logs" / "job.dat", ax)
    k, m = shared(freq, len(t), tb, t)
    dfm = np.abs(f[k] - fb[m])
    out = {"run_id": run_id, **info, **force_study(t, f, dt, freq, float(row["delta_pz"])),
           "pr6_csv_impulse_err_pct": float(row["impulse_err_pct"]),
           "identity_vs_pr6": {"samples": int(k.size), "max_time_gap_ms": float(np.abs(t[k] - tb[m]).max()),
                               "max_abs_force_diff": float(dfm.max()),
                               "max_diff_over_peak": float(dfm.max() / np.abs(fb).max()),
                               "nonzero_pattern_mismatches": int(((f[k] != 0) != (fb[m] != 0)).sum()),
                               "first_differing_time_ms": float(tb[m][dfm > 1e-5 * np.abs(fb).max()][0]) if (dfm > 1e-5 * np.abs(fb).max()).any() else None}}
    (d / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def tie_faces(deck: str, nr: int, nz: int) -> str:
    """Same radial and axial motion on both wedge faces (axisymmetry)."""
    w, eq = 2 * nr + 1, []
    for j in range(nz + 1):
        for i in range(1, nr + 1):
            a = j * w + 2 * i
            eq += [f"2\n{a}, {dof}, 1.0, {a + 1}, {dof}, -1.0\n" for dof in (1, 3)]
    at = deck.index("*BOUNDARY")
    return deck[:at] + "*EQUATION\n" + "".join(eq) + deck[at:]


def cmd_tied(run_id: str, new_id: str, only: str = "") -> None:
    b, deck, freq, meta, row = load_base(run_id)
    deck = deck.replace("*ELEMENT, TYPE=C3D8, ELSET=ROD", "*ELEMENT, TYPE=C3D8I, ELSET=ROD")
    deck = tie_faces(deck, meta["nr"], meta["nz"])
    d = s.prepare_run_dir(new_id)
    dirs = [d] if only == "suite" else [d, d / "every"]
    for p in dirs:
        p.mkdir(exist_ok=True)
        (p / "job.inp").write_text(deck if p == d else wall_only(deck))
    procs = [subprocess.Popen([sys.executable, __file__, "_run", str(p)]) for p in dirs]
    if any(p.wait() for p in procs):
        raise SystemExit("ccx failed")
    for name in ("job.dat", "job.stdout", "job.stderr"):
        (d / "logs" / name).symlink_to(d / name)
    meta_run = json.loads((b / "input" / "meta_run.json").read_text())
    meta_run.update(run_id=new_id, element_type="C3D6+C3D8I tied",
                    notes=f"{new_id}: {run_id} deck, rod C3D8->C3D8I, wedge faces tied")
    (d / "input" / "meta.json").write_text(json.dumps(meta) + "\n")
    (d / "input" / "meta_run.json").write_text(json.dumps(meta_run, indent=2) + "\n")
    score_tied(d)


def score_tied(d: Path) -> None:
    e = d / "every"
    meta = json.loads((d / "input" / "meta.json").read_text())
    meta_run = json.loads((d / "input" / "meta_run.json").read_text())
    run_id, new_id = re.search(r": (\S+) deck", meta_run["notes"]).group(1), d.name
    _, _, freq, _, row = load_base(run_id)
    s.build_history_csv(d, meta, "3d")
    summary, new = s.score_gate1(d, meta_run)
    out = {"run_id": new_id, "base": run_id, "element": meta_run["element_type"],
           "elapsed_s": [json.loads((p / "run_info.json").read_text())["elapsed_s"] for p in (d, e) if p.exists()],
           "gate1": {c: new[c] for c in ("checkerboard_rms", "checkerboard_max", "rebound", "t_sep_ms", "cor",
                                         "ie_floor_post_pct", "post_mean_err_pct", "post_ripple_pct",
                                         "post_momentum_osc_pct", "impulse_err_pct", "delta_pz")},
           "pr6_c3d8": {c: row[c] for c in ("checkerboard_rms", "checkerboard_max", "rebound", "t_sep_ms", "cor",
                                            "ie_floor_post_pct", "post_mean_err_pct", "impulse_err_pct")},
           "failed_checks": summary["failed_checks"]}
    if e.exists():
        ax = meta["axial_dof"] - 1
        t, f = read_wall(e / "job.dat", ax)
        np.savez_compressed(d / "wall_force.npz", t=t, f=f)
        tb, fb = read_wall(d / "job.dat", ax)
        k, m = shared(freq, len(t), tb, t)
        out |= {"same_trajectory_max_force_diff": float(np.abs(f[k] - fb[m]).max()),
                **force_study(t, f, selected_dt(e / "job.stdout"), freq, float(new["delta_pz"]))}
    (d / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "_run":
        sys.exit(run_native(Path(args[0]))["returncode"])
    if cmd == "score":
        d = ROOT / args[0]
        (score_wall if d.name.endswith("_every") else score_tied)(d)
    else:
        {"wall": cmd_wall, "tied": cmd_tied}[cmd](*args)
