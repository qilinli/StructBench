#!/usr/bin/env python3
"""OpenCourant runs for PR 6 Ask 2: copper wedge speeds, next copper mesh, next elastic mesh.

The deck writers are the 2026-12-22 ones, imported unchanged. This file only sets the mesh,
the impact velocity and (for diagnostics) the Icpre field, each by replacing one exact line.

    python run_matrix.py --check             # decks against the stored 2026-12-22 decks
    python run_matrix.py --nt 4 RUN_ID ...   # run in order, skipping finished runs
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # importing must not create files next to the scripts

import argparse
import difflib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

HERE = Path(
    os.environ.get("SOLVER_RUNS_DIR", Path(__file__).parent)
).resolve()
STORED_RUNS = Path(__file__).resolve().parents[1] / "runs"

import run_c3_wedge as c3  # noqa: E402
import run_track_b as tb  # noqa: E402

BIN = "/opt/OpenCourant/exec"
VELOCITY_CARD = f"{0.0:20.8f}{0.0:20.8f}{{:20.8f}}{4:10d}{0:10d}"
PROPERTY_CARD = "        24         4                   {}                   0                   1          0.00000000"


@dataclass(frozen=True)
class Copper:
    nr: int
    nz: int
    v0: float
    icpre: int = 0  # 0 is the C3 setting
    angle_deg: float = 2.0
    dt_scale: float = 0.5
    t_end: float = 0.40


COPPER = {
    "C3-v100_copper_3d2deg_12x96x1_dt05": Copper(12, 96, 100.0),
    "C3-v200_copper_3d2deg_12x96x1_dt05": Copper(12, 96, 200.0),
    "C3-2_copper_3d2deg_24x192x1_dt05": Copper(24, 192, 150.0),
    "C3-2-v100_copper_3d2deg_24x192x1_dt05": Copper(24, 192, 100.0),
    "C3-2-v200_copper_3d2deg_24x192x1_dt05": Copper(24, 192, 200.0),
    # Repeat of the stored C3 run, to show the runner and thread count change nothing.
    "C3-repeat_copper_3d2deg_12x96x1_dt05": Copper(12, 96, 150.0),
    # Diagnostics only: one property field changed from C3.
    "diag-icpre1_copper_3d2deg_12x96x1_dt05": Copper(12, 96, 150.0, icpre=1),
    "diag-icpre2_copper_3d2deg_12x96x1_dt05": Copper(12, 96, 150.0, icpre=2),
}


def _elastic(base: str, run_id: str) -> tb.RunSpec:
    spec = tb.RUN_SPECS[base]
    return replace(spec, run_id=run_id, nr=32, nz=128, notes=spec.notes.replace("16x64x1", "32x128x1"))


ELASTIC = {
    s.run_id: s
    for s in (
        _elastic("B1-4_3d5deg_16x64x1_kin", "B1-5_3d5deg_32x128x1_kin"),
        _elastic("B2-4_3d5deg_16x64x1_type7", "B2-5_3d5deg_32x128x1_type7"),
    )
}


def _swap(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def copper_decks(spec: Copper) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        starter, engine = Path(tmp) / "s", Path(tmp) / "e"
        c3.write_copper_3d_wedge_starter(starter, nr=spec.nr, nz=spec.nz, angle_deg=spec.angle_deg)
        c3.write_copper_3d_wedge_engine(engine, dt_scale=spec.dt_scale, t_end=spec.t_end)
        text, engine_text = starter.read_text(), engine.read_text()
    text = _swap(text, "impact velocity -150 mm/ms", f"impact velocity -{spec.v0:g} mm/ms")
    text = _swap(text, VELOCITY_CARD.format(-150.0), VELOCITY_CARD.format(-spec.v0))
    text = _swap(text, PROPERTY_CARD.format(0), PROPERTY_CARD.format(spec.icpre))
    return text, engine_text


def check_decks() -> None:
    """Byte-compare generated decks with the stored ones, then show what each new run changes."""
    stored = STORED_RUNS / "C3_copper_3d2deg_12x96x1_dt05" / "input"
    base = copper_decks(Copper(12, 96, 150.0))
    pairs = {"C3 12x96 150 m/s": (base, stored)}
    for rid in ("B1-4_3d5deg_16x64x1_kin", "B2-4_3d5deg_16x64x1_type7"):
        pairs[rid] = (tb.build_decks(tb.RUN_SPECS[rid])[:2], STORED_RUNS / rid / "input")
    for name, (decks, folder) in pairs.items():
        same = [d == (folder / f).read_text() for d, f in zip(decks, ("ROD_0000.rad", "ROD_0001.rad"))]
        print(f"{name}: starter identical={same[0]} engine identical={same[1]}")
        if not all(same):
            raise SystemExit("generated deck differs from the stored deck")

    for rid, spec in COPPER.items():
        decks = copper_decks(spec)
        print(f"\n{rid}: engine identical={decks[1] == base[1]}")
        if (spec.nr, spec.nz) == (12, 96):
            for line in difflib.unified_diff(base[0].splitlines(), decks[0].splitlines(), lineterm="", n=0):
                if line[0] in "+-" and line[:3] not in ("+++", "---"):
                    print("   ", line)
        else:
            cards = {ln for ln in decks[0].splitlines() if not ln.strip()[:1].isdigit()}
            base_cards = {ln for ln in base[0].splitlines() if not ln.strip()[:1].isdigit()}
            print("    keyword/comment lines changed:", sorted(cards ^ base_cards))


def run_copper(rid: str, spec: Copper, nt: int) -> None:
    run_dir = HERE / rid
    log = run_dir / "logs" / "ROD_0001.out"
    if log.exists() and "NORMAL TERMINATION" in log.read_text():
        print(f"[{rid}] already finished, skipped", flush=True)
        return
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists but did not finish; move it aside first")
    dirs = {n: run_dir / n for n in ("input", "logs", "history", "fields", "_work")}
    for d in dirs.values():
        d.mkdir(parents=True)
    starter, engine = copper_decks(spec)
    for folder in (dirs["input"], dirs["_work"]):
        (folder / "ROD_0000.rad").write_text(starter)
        (folder / "ROD_0001.rad").write_text(engine)
    (dirs["input"] / "meta.json").write_text(json.dumps({"run_id": rid, "nthread": nt, **asdict(spec)}, indent=2) + "\n")

    script = (
        f"set -e; export OMP_NUM_THREADS={nt}; "
        f"{BIN}/starter_linuxa64_gf -i ROD_0000.rad -nt {nt} > starter.stdout 2> starter.stderr; "
        f"{BIN}/engine_linuxa64_gf -i ROD_0001.rad -nt {nt} > engine.stdout 2> engine.stderr; "
        f"{BIN}/th_to_csv_linuxa64 RODT01 > th_to_csv.stdout 2> th_to_csv.stderr; "
        f'for f in RODA0??; do {BIN}/anim_to_vtk_linuxa64 "$f" > "$f.vtk"; done'
    )
    t0 = time.monotonic()
    res = subprocess.run(
        ["docker", "run", "--rm", "--name", f"oc28-{rid}", "-v", f"{dirs['_work']}:/work", "-w", "/work",
         c3.DOCKER_IMAGE, "bash", "-c", script],
        capture_output=True, text=True,
    )
    print(f"[{rid}] exit={res.returncode} elapsed={time.monotonic() - t0:.1f}s {res.stderr[:500]}", flush=True)

    for p in sorted(dirs["_work"].iterdir()):
        if p.name.startswith("RODA") or p.suffix == ".h3d":
            p.rename(dirs["fields"] / p.name)
        elif p.name.startswith("RODT01"):
            p.rename(dirs["history"] / p.name)
        elif p.suffix in (".out", ".stdout", ".stderr"):
            p.rename(dirs["logs"] / p.name)
        else:
            p.unlink()  # restart files and deck copies
    dirs["_work"].rmdir()
    if res.returncode != 0:
        raise SystemExit(f"[{rid}] failed, see {dirs['logs']}")


def run_elastic(rid: str, nt: int) -> None:
    if (HERE / rid).exists():
        print(f"[{rid}] already exists, skipped", flush=True)
        return
    tb.BASE_DIR = HERE
    print(tb.run_case(ELASTIC[rid], nthread=nt), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", choices=[*COPPER, *ELASTIC, []])
    ap.add_argument("--nt", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check_decks()
    for rid in args.runs:
        print(f"[{rid}] start {time.strftime('%H:%M:%S')} nt={args.nt}", flush=True)
        if rid in COPPER:
            run_copper(rid, COPPER[rid], args.nt)
        else:
            run_elastic(rid, args.nt)


if __name__ == "__main__":
    main()
