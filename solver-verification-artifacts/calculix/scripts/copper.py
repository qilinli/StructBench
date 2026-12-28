#!/usr/bin/env python3
"""Copper Taylor rod runs for PR 6 review, on native CalculiX 2.24 (3D 2 degree wedge).

  copper.py qoi  <job.dat> <meta.json> [t_ms ...]                      length, face radius, peak PEEQ at given times
  copper.py run  <id> <nr> <nz> <v0> <t_end> <threads> [C3D8I]         PR 6 C3 deck at another mesh/speed; C3D8I = tied wedge
  copper.py rate <nr> <nz> <threads> <n1> <n2> [C3D8I]                 ms per increment from two short runs (start-up cancels)
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from elastic import BASE, ROOT, run_native, s, tie_faces

DT_12 = 1.51014419e-06  # PR 6 C3 increment (12x96x1, dt_scale 0.5); scales with 1/nr


def frames(dat: Path, times: list[float] | None):
    """Yield (t, {node: u}, max PEEQ) for each printed frame, or the frames nearest `times`."""
    head = re.compile(r"(displacements|equivalent plastic strain|\S.*?) .*for set (\S+) and time\s+(\S+)")
    keep = None
    if times:
        seen = sorted({float(l.rsplit(None, 1)[1]) for l in dat.open() if l.startswith(" displacements") and "ROD_NODES" in l})
        keep = {min(seen, key=lambda x: abs(x - t)) for t in times}
    out: dict[float, list] = {}
    mode = t = None
    with dat.open() as fh:
        for line in fh:
            if "for set" in line:
                m = head.search(line)
                t = float(m.group(3))
                mode = ("u" if line.startswith(" displacements") and m.group(2) == "ROD_NODES"
                        else "p" if "equivalent plastic strain" in line else None)
                if keep is not None and t not in keep:
                    mode = None
                if mode:
                    out.setdefault(t, [{}, 0.0])
            elif mode and line.strip():
                p = line.split()
                if mode == "u" and len(p) == 4:
                    out[t][0][int(p[0])] = np.array(p[1:], float)
                elif mode == "p" and len(p) == 3:
                    out[t][1] = max(out[t][1], float(p[2]))
    for t in sorted(out):
        yield t, *out[t]


def qoi(dat: Path, meta: dict, times: list[float] | None = None) -> list[dict]:
    xyz = {int(k): np.array(v) for k, v in meta["nodes"].items()}
    ax, rows, peak = meta["axis"], [], 0.0
    for t, u, pe in frames(dat, times):
        if len(u) < len(meta["rod_nodes"]):
            continue  # frame cut off by a stop
        x = {n: xyz[n] + u[n] for n in meta["rod_nodes"]}
        z = [v[2] for v in x.values()]
        peak = max(peak, pe)
        rows.append({"t_ms": t, "length_all_nodes_mm": max(z) - min(z), "length_axis_mm": x[ax[-1]][2] - x[ax[0]][2],
                     "face_radius_mm": max(float(np.hypot(*x[n][:2])) for n in meta["face"]),
                     "peak_peeq": peak, "min_z_mm": min(z)})
    return rows


def deck(d: Path, nr: int, nz: int, v0: float, t_end: float, elem: str) -> tuple[dict, float]:
    dt = DT_12 * 12 / nr
    freq = s.freq_for(dt, s.DT_OUT_G2)
    meta = s.generate_wedge(d / "job.inp", nr, nz, 2.0, elastic=False, plastic=True, v0=v0, t_end=t_end,
                            dt_his=s.DT_OUT_G2, direct_dt=dt, gap=0.0, freq=freq)
    text = (d / "job.inp").read_text()
    if elem == "C3D8I":
        text = tie_faces(text.replace("*ELEMENT, TYPE=C3D8, ELSET=ROD", "*ELEMENT, TYPE=C3D8I, ELSET=ROD"), nr, nz)
    # same physics cards as PR 6; only what the quantities need is printed
    text = text[: text.index("*EL PRINT")] + (
        f"*EL PRINT, ELSET=ROD, FREQUENCY={freq}\nPEEQ\n"
        f"*NODE PRINT, NSET=ROD_NODES, FREQUENCY={freq}\nU\n"
        f"*NODE PRINT, NSET=WALL_NODES, TOTALS=ONLY, FREQUENCY={freq}\nRF\n"
        f"*EL FILE, FREQUENCY={freq}\nENER\n*END STEP\n")  # without ENER the log has no energy ledger
    (d / "job.inp").write_text(text)
    return meta, dt


def summarise(d: Path, times: list[float] | None = None) -> dict:
    meta = json.loads((d / "meta.json").read_text())
    rows = qoi(d / "job.dat", meta, times)
    e = s.parse_stdout_energy((d / "job.stdout").read_text(errors="replace"))
    tot = e["ke"] + e["ie"] + e["con"]
    e0 = 0.5 * meta["mass_analytic"] * meta["v0"] ** 2
    out = {"id": d.name, "mesh": f"{meta['nr']}x{meta['nz']}x1", "v0": meta["v0"], "element": meta["element"],
           "dt_ms": meta["dt"], "e0": e0, "last": rows[-1], "frames": rows}
    if tot.size:
        out |= {"energy_until_ms": float(e["t"][-1]), "energy_drift_last_pct": float(100 * (tot[-1] - e0) / e0),
                "energy_drift_max_abs_pct": float(100 * np.abs(tot - e0).max() / e0),
                "ke_last_over_e0_pct": float(100 * e["ke"][-1] / e0)}
    if (d / "run_info.json").exists():
        out["run_info"] = json.loads((d / "run_info.json").read_text())
    (d / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def cmd_run(name: str, nr: str, nz: str, v0: str, t_end: str, threads: str, elem: str = "C3D8") -> None:
    d = ROOT / name
    d.mkdir(exist_ok=True)
    meta, dt = deck(d, int(nr), int(nz), float(v0), float(t_end), elem)
    (d / "meta.json").write_text(json.dumps({**meta, "dt": dt, "element": elem + (" tied" if elem == "C3D8I" else "")}) + "\n")
    info = run_native(d, int(threads))
    out = summarise(d)
    print(json.dumps({**{k: v for k, v in out.items() if k != "frames"}, "rc": info["returncode"]}, indent=2))


def cmd_rate(nr: str, nz: str, threads: str, n1: str, n2: str, elem: str = "C3D8") -> None:
    el = []
    for n in (int(n1), int(n2)):
        d = ROOT / "bench" / f"rate_{nr}x{nz}_{elem}_omp{threads}_{n}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        dt = DT_12 * 12 / int(nr)
        deck(d, int(nr), int(nz), 150.0, n * dt, elem)
        info = run_native(d, int(threads))
        assert info["returncode"] == 0
        el.append(info["elapsed_s"])
    ms = 1e3 * (el[1] - el[0]) / (int(n2) - int(n1))
    steps = 0.4 / dt
    print(json.dumps({"mesh": f"{nr}x{nz}x1", "elem": elem, "threads": int(threads), "elapsed_s": el, "ms_per_increment": ms,
                      "us_per_wall_min": 6e4 / ms * dt * 1e3, "eta_0.15ms_min": 0.15 / dt * ms / 6e4,
                      "eta_0.40ms_min": steps * ms / 6e4}))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "qoi":
        m = json.loads(Path(args[1]).read_text())
        for r in qoi(Path(args[0]), m, [float(x) for x in args[2:]] or None):
            print(json.dumps(r))
    elif cmd == "score":
        print(json.dumps({k: v for k, v in summarise(ROOT / args[0]).items() if k != "frames"}, indent=2))
    else:
        {"run": cmd_run, "rate": cmd_rate}[cmd](*args)
