#!/usr/bin/env python3
"""Assemble combined runs.csv from per-run row.json files."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import ccx_suite as s

ROOT = s.ROOT

ORDER = [
    "A1-1_2d_4x16_pen",
    "A1-2_2d_8x32_pen",
    "A1-3_2d_16x64_pen",
    "A1-4_2d_32x128_pen",
    "B1-1_3d5deg_4x16x1_n2s",
    "B1-2_3d5deg_8x32x1_n2s",
    "B1-3_3d2deg_8x32x1_n2s",
    "B2-1_3d5deg_4x16x1_pen",
    "B2-2_3d5deg_8x32x1_pen",
    "B2-3_3d2deg_8x32x1_pen",
    "B2-4_3d2deg_4x16x1_pen",
    "B2-5_3d2deg_16x64x1_pen",
    "C1_copper_12x96",
    "C2-1_copper_12x96_dt_half",
    "C2-2_copper_24x192",
    "C3_copper_3d2deg_12x96x1",
    "C3-2_copper_3d2deg_24x192x1",
    "C1_copper_12x96_v100",
    "C1_copper_12x96_v200",
]


def load_row(run_id: str) -> dict | None:
    path = ROOT / run_id / "row.json"
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    return {k: row.get(k, "") for k in s.RUNS_CSV_COLUMNS}


def main() -> None:
    rows = []
    missing = []
    for run_id in ORDER:
        row = load_row(run_id)
        if row is None:
            if (ROOT / run_id).exists():
                missing.append(run_id)
            continue
        rows.append(row)
    extra = []
    for p in sorted(ROOT.glob("*/row.json")):
        if p.parent.name in ORDER or p.parent.name.startswith("aborted"):
            continue
        extra.append(p.parent.name)
        rows.append(load_row(p.parent.name))
    s.write_runs_csv(rows)
    tracks = {"A": [], "B": [], "C": []}
    for r in rows:
        tr = str(r.get("track", ""))
        if tr.startswith("A"):
            tracks["A"].append(r)
        elif tr.startswith("B"):
            tracks["B"].append(r)
        elif tr.startswith("C"):
            tracks["C"].append(r)
    (ROOT / "track_A_rows.json").write_text(json.dumps(tracks["A"], indent=2) + "\n")
    (ROOT / "track_B_rows.json").write_text(json.dumps(tracks["B"], indent=2) + "\n")
    (ROOT / "track_C_rows.json").write_text(json.dumps(tracks["C"], indent=2) + "\n")
    with (ROOT / "runs.csv").open() as f:
        header = next(csv.reader(f))
    assert header == s.RUNS_CSV_COLUMNS, (len(header), header)
    print(json.dumps({
        "n_rows": len(rows),
        "n_cols": len(header),
        "missing_started": missing,
        "extra": extra,
        "run_ids": [r["run_id"] for r in rows],
    }, indent=2))


if __name__ == "__main__":
    main()
