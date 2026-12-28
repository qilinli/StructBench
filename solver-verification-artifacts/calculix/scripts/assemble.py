#!/usr/bin/env python3
"""Collect every run here, and the PR 6 runs they answer, into results_2026-12-28.json and .csv."""
from __future__ import annotations

import csv
import json
import re
import tempfile
from pathlib import Path

from copper import qoi
from elastic import BASE, ROOT, s

NAME = "results_2026-12-28"


def load(path):
    return json.loads(path.read_text())


def at(frames: list[dict], t: float) -> dict:
    return min(frames, key=lambda r: abs(r["t_ms"] - t))


def finished(run: str) -> dict:
    d = ROOT / run
    last = re.findall(r"and time\s+(\S+)", (d / "job.dat").open().read()[-200000:])[-1]
    return {"run": run, "finished": "Job finished" in (d / "job.stdout").read_text(errors="replace"), "last_output_ms": float(last)}


ask3 = []
for p in sorted(ROOT.glob("*_every/result.json")):
    r = load(p)
    pr6 = load(BASE / r["run_id"] / "row.json")
    ask3.append({"run": r["run_id"], "mesh": pr6["mesh"], "contact": pr6["contact_type"], "pr6_csv_pct": r["pr6_csv_impulse_err_pct"],
                 "every_increment_pct": r["impulse_err_every_pct"], "pr6_sampling_reproduced_pct": r["impulse_err_pr6_phase_pct"],
                 "pr6_sampling_all_phases_pct": r["thinned_pct"], **{k: r[k] for k in (
                     "pr6_interval_increments", "n_increments", "contact_increments", "zero_force_fraction_in_contact",
                     "force_peak", "force_mean_in_contact", "delta_pz", "elapsed_s")}, "identity_vs_pr6": r["identity_vs_pr6"]})

ask5 = [load(p) for p in sorted(ROOT.glob("P2_*/result.json"))]

b = BASE / "C3_copper_3d2deg_12x96x1"
meta = load(b / "input" / "meta.json")
fr = qoi(b / "logs" / "job.dat", meta, [0.15, 0.40])
e = s.parse_stdout_energy((b / "logs" / "job.stdout").read_text(errors="replace"))
e0 = 0.5 * meta["mass_analytic"] * 150.0 ** 2
drift = 100 * (e["ke"] + e["ie"] + e["con"] - e0) / e0
copper = [{"run": b.name, "mesh": "12x96x1", "element": "C3D8", "source": "PR 6", "at_0.15ms": fr[0], "at_0.40ms": fr[1],
           "energy_drift_end_pct": float(drift[-1]), "energy_drift_max_abs_pct": float(abs(drift).max())}]
for p in sorted(ROOT.glob("P3_*x1_*/result.json")):
    if p.parent.name.endswith("_energy"):
        continue
    r = load(p)
    # same deck to 0.15 ms with the energy ledger on; its frames must be the frames of the full run
    x = load(p.parent.with_name(p.parent.name + "_energy") / "result.json")
    gap = max(abs(a[k] - c[k]) for a, c in zip(r["frames"], x["frames"][:-1]) for k in ("t_ms", "length_axis_mm", "face_radius_mm"))
    copper.append({"run": r["id"], "mesh": r["mesh"], "element": r["element"], "source": "2026-12-28", "at_0.15ms": at(r["frames"], 0.15),
                   "at_0.40ms": at(r["frames"], 0.40), "energy_until_ms": x["energy_until_ms"],
                   "energy_run_max_frame_gap": gap, "energy_drift_end_pct": x["energy_drift_last_pct"],
                   "energy_drift_max_abs_pct": x["energy_drift_max_abs_pct"], "elapsed_s": r["run_info"]["elapsed_s"],
                   "threads": r["run_info"]["threads"]})

# earlier 3D ladders (native, dt_scale 0.5), all past rebound at 0.13 ms; most were stopped before 0.4 ms
ladder = []
for kind, runs in (("C3D8", ("h4", "h8")), ("C3D8I tied", ("t4", "t8", "t12", "t16"))):
    for n in runs:
        d = Path("/tmp/ccx_rod/runs") / n
        m = load(d / "m.json")
        with tempfile.TemporaryDirectory() as tmp:
            g = s.generate_wedge(Path(tmp) / "x.inp", m["nr"], m["nz"], 2.0, elastic=False, plastic=True, v0=150.0, gap=0.0)
        ladder.append({"element": kind, "mesh": f"{m['nr']}x{m['nz']}x1", "source": str(d), **qoi(d / "job.dat", g, [0.13])[0]})
ladder.append({"element": "C3D8", "mesh": "12x96x1", "source": "PR 6", **qoi(b / "logs" / "job.dat", meta, [0.13])[0]})
for r in ROOT.glob("P3_16x128x1_C3D8/result.json"):
    ladder.append({"element": "C3D8", "mesh": "16x128x1", "source": "2026-12-28", **at(load(r)["frames"], 0.13)})
ladder.sort(key=lambda r: (r["element"], int(r["mesh"].split("x")[0])))

out = {"ask3_impulse": ask3, "ask5_tied_c3d8i_elastic": ask5, "ask2_copper_150": copper,
       "ask2_mesh_ladder_0.13ms": ladder, "ask2_24x192_rate": [json.loads(x) for x in (ROOT / "bench" / "rates.jsonl").read_text().splitlines()],
       "copper_200": [finished("P3_2d_C1_v200_native"), finished("P3_3d_C3_v200_docker")]}
(ROOT / f"{NAME}.json").write_text(json.dumps(out, indent=1) + "\n")

rows = []
for r in ask3:
    for k in ("every_increment_pct", "pr6_sampling_reproduced_pct"):
        rows.append(("ask3", r["run"], f"impulse_err_{k}", r[k], r["pr6_csv_pct"]))
    for k, v in r["pr6_sampling_all_phases_pct"].items():
        rows.append(("ask3", r["run"], f"impulse_err_thinned_{k}", v, r["pr6_csv_pct"]))
    rows.append(("ask3", r["run"], "zero_force_fraction_in_contact", r["zero_force_fraction_in_contact"], ""))
for r in ask5:
    for k, v in r["gate1"].items():
        rows.append(("ask5", r["run_id"], k, v, r["pr6_c3d8"].get(k, "")))
    if "impulse_err_every_pct" in r:
        rows.append(("ask5", r["run_id"], "impulse_err_every_increment_pct", r["impulse_err_every_pct"], ""))
ref = copper[0]
for r in copper[1:]:
    for t in ("at_0.15ms", "at_0.40ms"):
        for k in ("length_all_nodes_mm", "length_axis_mm", "face_radius_mm", "peak_peeq"):
            rows.append(("ask2", r["run"], f"{k}_{t}", r[t][k], ref[t][k]))
    for k in ("energy_drift_end_pct", "energy_drift_max_abs_pct"):
        rows.append(("ask2", r["run"], k, r[k], ref[k]))
with (ROOT / f"{NAME}.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(("ask", "run", "metric", "value", "pr6_value"))
    w.writerows(rows)
print((ROOT / f"{NAME}.csv").read_text())
